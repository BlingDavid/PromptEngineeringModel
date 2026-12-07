"""Automated benchmark suite measuring PromptArchitect quality lift over raw user inputs."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from prompt_architect.compiler import PromptCompiler
from prompt_architect.models import (
    BackendProvider,
    CompilationRequest,
    InputModality,
    PromptMode,
)
from prompt_architect.storage import ProjectStore
from training.generate_dataset import SCENARIOS


def run_benchmark(output_path: Path | None = None) -> dict:
    cases: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        store = ProjectStore(db_path=Path(tmpdir) / "bench.db")
        compiler = PromptCompiler(store=store)

        for scenario in SCENARIOS:
            target = scenario["target_model"]
            k_res = compiler.compile(
                CompilationRequest(
                    raw_input=scenario["kickoff"],
                    mode=PromptMode.KICKOFF,
                    project_name=scenario["name"],
                    target_model=target,
                    backend=BackendProvider.LOCAL_HEURISTIC,
                    modality=InputModality.VOICE,
                )
            )
            cases.append(
                {
                    "scenario": scenario["name"],
                    "mode": "kickoff",
                    "target_model": target.value,
                    "raw_score": k_res.raw_input_evaluation.total_score,
                    "compiled_score": k_res.turn.evaluation.total_score,
                    "lift": k_res.score_lift,
                    "grade": k_res.turn.evaluation.grade,
                    "fillers_cleaned": k_res.normalized_input.fillers_removed,
                }
            )

            for idx, cont_text in enumerate(scenario["continuations"], start=1):
                c_res = compiler.compile(
                    CompilationRequest(
                        raw_input=cont_text,
                        mode=PromptMode.CONTINUE,
                        project_id=k_res.project.project_id,
                        target_model=target,
                        backend=BackendProvider.LOCAL_HEURISTIC,
                        modality=InputModality.VOICE,
                    )
                )
                cases.append(
                    {
                        "scenario": f"{scenario['name']} (Iter {idx})",
                        "mode": "continue",
                        "target_model": target.value,
                        "raw_score": c_res.raw_input_evaluation.total_score,
                        "compiled_score": c_res.turn.evaluation.total_score,
                        "lift": c_res.score_lift,
                        "grade": c_res.turn.evaluation.grade,
                        "fillers_cleaned": c_res.normalized_input.fillers_removed,
                    }
                )

    avg_raw = round(sum(c["raw_score"] for c in cases) / len(cases), 2)
    avg_compiled = round(sum(c["compiled_score"] for c in cases) / len(cases), 2)
    avg_lift = round(sum(c["lift"] for c in cases) / len(cases), 2)

    report = {
        "total_cases": len(cases),
        "average_raw_score": avg_raw,
        "average_compiled_score": avg_compiled,
        "average_score_lift": avg_lift,
        "cases": cases,
    }
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PromptArchitect 8-dimension benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "training" / "data" / "benchmark_report.json",
    )
    args = parser.parse_args()
    report = run_benchmark(args.output)
    print(f"Benchmark complete ({report['total_cases']} cases):")
    print(f"  Avg Raw Score      : {report['average_raw_score']}/100")
    print(f"  Avg Compiled Score : {report['average_compiled_score']}/100")
    print(f"  Avg Score Lift     : +{report['average_score_lift']} pts")


if __name__ == "__main__":
    main()
