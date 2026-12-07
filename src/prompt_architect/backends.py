"""Pluggable LLM inference backends using stdlib HTTP (zero mandatory cloud SDKs)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

from .models import BackendProvider


class BackendError(RuntimeError):
    """Raised when an external LLM backend call fails or is misconfigured."""


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 45) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise BackendError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise BackendError(f"Connection failed to {url}: {exc.reason}") from exc


def generate_with_backend(
    *,
    provider: BackendProvider,
    system_prompt: str,
    user_prompt: str,
    model_name: str | None = None,
    temperature: float = 0.25,
) -> str:
    """Invoke an external or local LLM backend to synthesize or refine a prompt."""
    if provider == BackendProvider.LOCAL_HEURISTIC:
        raise BackendError("LOCAL_HEURISTIC is handled directly by PromptCompiler.")

    if provider == BackendProvider.OLLAMA:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = model_name or os.getenv("OLLAMA_MODEL", "prompt-architect")
        data = _post_json(
            f"{base_url}/api/chat",
            {
                "model": model,
                "stream": False,
                "options": {"temperature": temperature},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers={},
            timeout=90,
        )
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            raise BackendError("Ollama returned an empty response.")
        return content

    if provider == BackendProvider.OPENAI:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        if not api_key and "api.openai.com" in base_url:
            raise BackendError("OPENAI_API_KEY is not set.")
        model = model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        data = _post_json(
            f"{base_url}/chat/completions",
            {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            headers=headers,
        )
        choices = data.get("choices", [])
        if not choices:
            raise BackendError("OpenAI-compatible backend returned no choices.")
        return choices[0].get("message", {}).get("content", "").strip()

    if provider == BackendProvider.ANTHROPIC:
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise BackendError("ANTHROPIC_API_KEY is not set.")
        model = model_name or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": model,
                "max_tokens": 2048,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        blocks = data.get("content", [])
        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        out = "\n".join(text_parts).strip()
        if not out:
            raise BackendError("Anthropic returned an empty response.")
        return out

    if provider == BackendProvider.GEMINI:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise BackendError("GEMINI_API_KEY is not set.")
        model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        data = _post_json(
            url,
            {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": temperature},
            },
            headers={},
        )
        candidates = data.get("candidates", [])
        if not candidates:
            raise BackendError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        out = "\n".join(p.get("text", "") for p in parts).strip()
        if not out:
            raise BackendError("Gemini returned an empty response.")
        return out

    raise BackendError(f"Unsupported backend provider: {provider}")


def available_backends_status() -> list[dict[str, Any]]:
    """Report which backends are currently configured in the local environment."""
    return [
        {
            "provider": BackendProvider.LOCAL_HEURISTIC.value,
            "label": "PromptArchitect Local Engine (Zero-Key)",
            "configured": True,
            "default_model": "prompt-architect-heuristic-v1",
        },
        {
            "provider": BackendProvider.OLLAMA.value,
            "label": "Ollama Local Model (prompt-architect)",
            "configured": True,
            "default_model": os.getenv("OLLAMA_MODEL", "prompt-architect"),
            "endpoint": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        },
        {
            "provider": BackendProvider.OPENAI.value,
            "label": "OpenAI / OpenAI-Compatible API",
            "configured": bool(os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_BASE_URL")),
            "default_model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        },
        {
            "provider": BackendProvider.ANTHROPIC.value,
            "label": "Anthropic Claude API",
            "configured": bool(os.getenv("ANTHROPIC_API_KEY")),
            "default_model": os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
        },
        {
            "provider": BackendProvider.GEMINI.value,
            "label": "Google Gemini API",
            "configured": bool(os.getenv("GEMINI_API_KEY")),
            "default_model": os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
        },
    ]
