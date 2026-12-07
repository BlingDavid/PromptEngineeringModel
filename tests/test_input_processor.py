"""Unit tests for speech artifact cleaning, domain classification, and intent extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt_architect.input_processor import InputProcessor
from prompt_architect.models import ContinuationIntent, InputModality


class TestInputProcessor(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = InputProcessor()

    def test_speech_filler_denoising_and_override_detection(self) -> None:
        raw = (
            "Um, basically I want to to build a Python FastAPI web app for students, "
            "you know, actually wait, let's use SQLite instead so it works offline without cloud fees."
        )
        norm = self.processor.process(raw, modality=InputModality.VOICE)

        self.assertGreaterEqual(norm.fillers_removed, 3)
        self.assertNotIn("Um,", norm.cleaned_text)
        self.assertNotIn("to to", norm.cleaned_text)
        self.assertIn("Python", norm.extracted_technologies)
        self.assertIn("FastAPI", norm.extracted_technologies)
        self.assertIn("SQLite", norm.extracted_technologies)
        self.assertTrue(len(norm.detected_corrections) >= 1)
        self.assertEqual(norm.detected_audience, "students")
        self.assertTrue(len(norm.extracted_constraints) >= 1)

    def test_domain_classification(self) -> None:
        ml_norm = self.processor.process(
            "Train a QLoRA fine-tuned LLM with PyTorch, HuggingFace datasets, and an Ollama benchmark."
        )
        self.assertEqual(ml_norm.detected_domain, "ai_ml")

        mobile_norm = self.processor.process(
            "Build an offline-first Flutter mobile app for iOS and Android with photo sync."
        )
        self.assertEqual(mobile_norm.detected_domain, "mobile_app")

    def test_continuation_intent_detection(self) -> None:
        bug = self.processor.process("I hit a bug where login throws a 500 error and crashes.")
        self.assertEqual(bug.continuation_intent, ContinuationIntent.BUG_FIX)

        pivot = self.processor.process("Actually let's pivot and replace Redis with SQLite.")
        self.assertEqual(pivot.continuation_intent, ContinuationIntent.PIVOT)

        feat = self.processor.process("Let's add CSV export and keyboard shortcuts.")
        self.assertEqual(feat.continuation_intent, ContinuationIntent.FEATURE_EXPANSION)

    def test_word_boundary_prevents_substring_false_positives(self) -> None:
        norm = self.processor.process("I want to build a minimal RSS reader in Python and SQLite.")
        self.assertNotEqual(norm.detected_domain, "web_app")
        self.assertEqual(norm.detected_domain, "backend_api")
        self.assertNotEqual(norm.continuation_intent, ContinuationIntent.POLISH_UX)


if __name__ == "__main__":
    unittest.main()
