"""Optional server-side audio transcription helper (OpenAI Whisper API or local faster-whisper)."""

from __future__ import annotations

import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4


class VoiceTranscriptionError(RuntimeError):
    """Raised when server-side audio transcription is unavailable or fails."""


def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "recording.webm") -> dict[str, str]:
    """Transcribe uploaded audio via OpenAI Whisper API or local faster-whisper if installed."""
    if not audio_bytes:
        raise VoiceTranscriptionError("Uploaded audio payload is empty.")

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    whisper_url = os.getenv(
        "WHISPER_API_URL",
        f"{os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')}/audio/transcriptions",
    )

    if api_key or os.getenv("WHISPER_API_URL"):
        text = _transcribe_via_http(audio_bytes, filename, whisper_url, api_key)
        return {"transcript": text, "engine": "whisper_api"}

    # Fallback: try optional local faster-whisper if user installed it.
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise VoiceTranscriptionError(
            "Server-side audio transcription requires OPENAI_API_KEY, WHISPER_API_URL, "
            "or `pip install faster-whisper`. You can also use live browser dictation directly "
            "via the Studio microphone button with zero setup."
        ) from exc

    suffix = Path(filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        model = WhisperModel(os.getenv("LOCAL_WHISPER_MODEL", "base"), compute_type="int8")
        segments, _info = model.transcribe(tmp.name)
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
        return {"transcript": transcript, "engine": "faster_whisper"}


def _transcribe_via_http(audio_bytes: bytes, filename: str, url: str, api_key: str) -> str:
    boundary = f"----PromptArchitectBoundary{uuid4().hex}"
    model_name = os.getenv("WHISPER_MODEL", "whisper-1")
    parts = [
        f"--{boundary}\r\n".encode(),
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        f"{model_name}\r\n".encode(),
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
        b"Content-Type: application/octet-stream\r\n\r\n",
        audio_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("text", "").strip()
            if not text:
                raise VoiceTranscriptionError("Whisper API returned an empty transcript.")
            return text
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise VoiceTranscriptionError(f"Whisper HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise VoiceTranscriptionError(f"Could not reach Whisper endpoint: {exc.reason}") from exc
