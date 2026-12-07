"""Integration tests for two-phase Kickoff -> Stateful Continuation -> Refinement."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prompt_architect.compiler import PromptCompiler
from prompt_architect.models import (
    BackendProvider,
    CompilationRequest,
    InputModality,
    ProjectMemoryPatch,
    PromptMode,
    RefineTurnRequest,
    TargetModel,
)
from prompt_architect.storage import ProjectStore


class TestCompilerAndState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = ProjectStore(db_path=Path(self._tmp.name) / "test.db")
        self.compiler = PromptCompiler(store=self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_kickoff_then_stateful_continuation_and_refine(self) -> None:
        kickoff = self.compiler.compile(
            CompilationRequest(
                raw_input=(
                    "Um I want to build a voice-first markdown note app using Python and SQLite "
                    "that stays completely offline and fast."
                ),
                project_name="VoiceVault",
                target_model=TargetModel.CLAUDE,
                modality=InputModality.VOICE,
            )
        )

        self.assertEqual(kickoff.turn.mode, PromptMode.KICKOFF)
        self.assertEqual(kickoff.project.name, "VoiceVault")
        self.assertGreater(kickoff.score_lift, 40.0)
        self.assertIn("<role>", kickoff.turn.compiled_prompt)
        self.assertIn("<constraints>", kickoff.turn.compiled_prompt)
        self.assertIn("Python", kickoff.project.tech_stack)
        self.assertIn("SQLite", kickoff.project.tech_stack)

        # Continuation auto-detects mode=continue and injects persistent memory
        cont = self.compiler.compile(
            CompilationRequest(
                raw_input="Now I hit a bug where tag search is slow, and I want to add full-text search with SQLite FTS5.",
                project_id=kickoff.project.project_id,
                target_model=TargetModel.CODING_AGENT,
            )
        )
        self.assertEqual(cont.turn.mode, PromptMode.CONTINUE)
        self.assertEqual(cont.turn.turn_number, 2)
        self.assertIn("VoiceVault", cont.turn.compiled_prompt)
        self.assertIn("SQLite", cont.turn.compiled_prompt)
        self.assertIn("Persistent Project Context", cont.turn.compiled_prompt)
        self.assertEqual(len(cont.project.turns), 2)

        # User-guided refinement updates the stored turn
        updated_proj, refined_turn = self.compiler.refine_turn(
            project_id=kickoff.project.project_id,
            turn_id=cont.turn.turn_id,
            request=RefineTurnRequest(
                feedback="Include a benchmark asserting <15ms search latency on 10,000 notes."
            ),
        )
        self.assertIn("<15ms search latency", refined_turn.compiled_prompt)
        self.assertGreaterEqual(refined_turn.refinement_passes, 1)
        self.assertEqual(len(updated_proj.turns), 2)

        # Patching project memory persists cleanly
        patched = self.store.patch_memory(
            kickoff.project.project_id,
            ProjectMemoryPatch(locked_decisions=["Use SQLite FTS5 for all full-text indexing."]),
        )
        assert patched is not None
        reloaded = self.store.get(kickoff.project.project_id)
        assert reloaded is not None
        self.assertEqual(reloaded.locked_decisions, ["Use SQLite FTS5 for all full-text indexing."])

    def test_graceful_fallback_when_unconfigured_external_backend_requested(self) -> None:
        res = self.compiler.compile(
            CompilationRequest(
                raw_input="Build a CLI tool to lint JSON schemas.",
                backend=BackendProvider.ANTHROPIC,
                target_model=TargetModel.GPT,
            )
        )
        self.assertEqual(res.turn.backend_used, BackendProvider.LOCAL_HEURISTIC)
        self.assertIn("backend_fallback_reason", res.metadata)
        self.assertGreaterEqual(res.turn.evaluation.total_score, 85.0)


if __name__ == "__main__":
    unittest.main()
