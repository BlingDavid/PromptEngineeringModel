"""Unit tests for the 8-dimension PromptEvaluator rubric."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt_architect.evaluator import PromptEvaluator
from prompt_architect.models import PromptMode, TargetModel


class TestPromptEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = PromptEvaluator()

    def test_raw_vague_prompt_scores_low(self) -> None:
        raw = "Um make me an app for tracking stuff basically"
        result = self.evaluator.evaluate(raw, mode=PromptMode.KICKOFF, target_model=TargetModel.CLAUDE)
        self.assertLess(result.total_score, 45.0)
        self.assertEqual(len(result.dimensions), 8)
        self.assertTrue(len(result.improvement_suggestions) >= 4)

    def test_structured_claude_xml_prompt_scores_high(self) -> None:
        prompt = """<role>
Act as a Principal Software Architect and Systems Engineer.
</role>

<project_context>
- Project Name: BudgetLocal
- Domain: Web Application
- Tech Stack: Python, FastAPI, SQLite
- Audience: personal use
</project_context>

<objective>
Bootstrap BudgetLocal to track monthly spending offline without cloud dependencies.
</objective>

<requirements>
1. Define MVP scope and data schema.
2. Implement FastAPI CRUD endpoints and SQLite persistence.
3. Deliver runnable quickstart commands.
</requirements>

<constraints>
- Do not fabricate APIs or use placeholder stubs.
- Never require external cloud keys.
- Explicitly state any working assumptions and ask clarifying questions before irreversible choices.
</constraints>

<output_contract>
Deliver:
1. Architecture Summary
2. Step-by-Step Implementation
3. Quickstart & Next Iteration
</output_contract>

<verification>
- Run automated tests verifying CRUD, edge cases, and pass/fail acceptance criteria.
- Perform a final self-audit against all constraints.
</verification>"""
        result = self.evaluator.evaluate(
            prompt, mode=PromptMode.KICKOFF, target_model=TargetModel.CLAUDE
        )
        self.assertGreaterEqual(result.total_score, 90.0)
        self.assertIn(result.grade, ("S", "A"))


if __name__ == "__main__":
    unittest.main()
