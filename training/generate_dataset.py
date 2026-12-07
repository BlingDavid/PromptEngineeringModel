"""Generate SFT and DPO training datasets for fine-tuning PromptArchitect specialist models."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prompt_architect.compiler import PromptCompiler
from prompt_architect.models import (
    BackendProvider,
    CompilationRequest,
    InputModality,
    PromptMode,
    TargetModel,
)
from prompt_architect.storage import ProjectStore
from prompt_architect.techniques import build_meta_system_prompt

SCENARIOS: list[dict] = [
    {
        "name": "Local Habit & Study Tracker",
        "target_model": TargetModel.CLAUDE,
        "kickoff": (
            "Um, I'd like to build a personal habit and study tracker web app for students using "
            "Python and FastAPI, actually wait, let's keep it completely offline with SQLite so "
            "there are zero cloud costs, and let them export streaks to CSV."
        ),
        "continuations": [
            (
                "Okay so I got the basic CRUD working, now I'm stuck because streak calculations "
                "break across timezone changes, and I also want to add a weekly summary view."
            ),
            (
                "Actually let's refactor the database layer into a clean repository module and add "
                "automated pytest tests before we deploy."
            ),
        ],
    },
    {
        "name": "Legal Contract Clause Analyzer",
        "target_model": TargetModel.GPT,
        "kickoff": (
            "I want to create an AI tool for small businesses that reads PDF contracts and flags "
            "risky indemnification or auto-renewal clauses without hallucinating legal citations."
        ),
        "continuations": [
            (
                "Now I want to add side-by-side clause comparison so users can compare a vendor "
                "contract against their standard playbook and export a redline checklist."
            ),
        ],
    },
    {
        "name": "Realtime Drone Telemetry CLI",
        "target_model": TargetModel.CODING_AGENT,
        "kickoff": (
            "Uh basically I need a lightweight Rust CLI tool for robotics engineers that streams "
            "MAVLink telemetry logs, detects battery anomalies, and saves clean Parquet snapshots."
        ),
        "continuations": [
            (
                "We are hitting a bug where malformed packets crash the stream reader—fix that "
                "gracefully and add a benchmark verifying we sustain 10k packets per second."
            ),
        ],
    },
    {
        "name": "Multimodal Field Notes Mobile App",
        "target_model": TargetModel.GEMINI,
        "kickoff": (
            "Build an offline-first Flutter mobile app for field researchers to record voice notes, "
            "snap photos with GPS tags, and sync automatically when Wi-Fi returns."
        ),
        "continuations": [
            (
                "Users said the audio playback UI feels cramped on smaller phones—polish the layout "
                "and add a search filter by date and tag without breaking offline sync."
            ),
        ],
    },
    {
        "name": "Prompt Engineering Research Model",
        "target_model": TargetModel.UNIVERSAL,
        "kickoff": (
            "I'd like to create a prompt engineering model on GitHub where I can speak or type "
            "my idea to get the best kickoff prompt, and then explain my thoughts later to keep "
            "building out the project with persistent memory."
        ),
        "continuations": [
            (
                "Now let's add a QLoRA fine-tuning pipeline, synthetic DPO pairs, and a benchmark "
                "script proving quantitative score lift over raw prompts."
            ),
        ],
    },
    {
        "name": "Automated Support Triage Pipeline",
        "target_model": TargetModel.CLAUDE,
        "kickoff": (
            "I need an automation workflow that reads incoming customer support emails, classifies "
            "urgency, drafts responses using our docs, and never sends an email without human approval."
        ),
        "continuations": [
            (
                "Actually scratch Slack notifications, instead let's push high-priority tickets "
                "straight into Linear via webhook and log every classification decision to PostgreSQL."
            ),
        ],
    },
    {
        "name": "SaaS Pricing Strategy Whitepaper",
        "target_model": TargetModel.GPT,
        "kickoff": (
            "Help me research and write an executive strategy report comparing usage-based vs. "
            "seat-based pricing for B2B developer tools, grounded in real unit economics."
        ),
        "continuations": [
            (
                "Add a concrete financial sensitivity table and tighten the executive summary so "
                "founders can read the recommendations in under three minutes."
            ),
        ],
    },
    {
        "name": "Warehouse Revenue ETL Pipeline",
        "target_model": TargetModel.CODING_AGENT,
        "kickoff": (
            "Create a reproducible Python and Polars ETL pipeline that ingests Stripe and Shopify "
            "exports, reconciles refunds and taxes, and writes clean daily revenue tables."
        ),
        "continuations": [
            (
                "Add schema validation tests and an idempotent backfill command so re-running any "
                "date range never creates duplicate rows."
            ),
        ],
    },
]


def _make_rejected_prompt(raw_input: str, mode: PromptMode) -> str:
    """Synthesize a realistic low-quality baseline prompt (for DPO negative pairs)."""
    if mode == PromptMode.KICKOFF:
        return (
            "You are a helpful AI expert. Please help me build this project: "
            f"{raw_input.strip()} Make it really good, clean, and modern. Thanks!"
        )
    return (
        "Hey, continue working on my project and do this next: "
        f"{raw_input.strip()} Just write the code for me."
    )


def generate_datasets(output_dir: Path) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_records: list[dict] = []
    dpo_records: list[dict] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        store = ProjectStore(db_path=Path(tmpdir) / "seed_gen.db")
        compiler = PromptCompiler(store=store)

        for scenario in SCENARIOS:
            target = scenario["target_model"]
            # 1. Kickoff example
            kickoff_res = compiler.compile(
                CompilationRequest(
                    raw_input=scenario["kickoff"],
                    mode=PromptMode.KICKOFF,
                    project_name=scenario["name"],
                    target_model=target,
                    backend=BackendProvider.LOCAL_HEURISTIC,
                    modality=InputModality.VOICE,
                )
            )
            system_k = build_meta_system_prompt(PromptMode.KICKOFF, target)
            user_k = (
                f"MODE: kickoff\nTARGET_MODEL: {target.value}\n"
                f"PROJECT_NAME: {scenario['name']}\n"
                f"RAW_USER_INPUT (voice): {scenario['kickoff']}"
            )
            sft_records.append(
                {
                    "messages": [
                        {"role": "system", "content": system_k},
                        {"role": "user", "content": user_k},
                        {"role": "assistant", "content": kickoff_res.turn.compiled_prompt},
                    ],
                    "metadata": {
                        "mode": "kickoff",
                        "target_model": target.value,
                        "score": kickoff_res.turn.evaluation.total_score,
                        "score_lift": kickoff_res.score_lift,
                    },
                }
            )
            dpo_records.append(
                {
                    "prompt": f"{system_k}\n\n{user_k}",
                    "chosen": kickoff_res.turn.compiled_prompt,
                    "rejected": _make_rejected_prompt(scenario["kickoff"], PromptMode.KICKOFF),
                    "metadata": {
                        "mode": "kickoff",
                        "chosen_score": kickoff_res.turn.evaluation.total_score,
                    },
                }
            )

            # 2. Multi-turn continuation examples
            project_id = kickoff_res.project.project_id
            for thought in scenario["continuations"]:
                prior_state = store.get(project_id)
                assert prior_state is not None
                state_snapshot = {
                    "name": prior_state.name,
                    "genesis_goal": prior_state.genesis_goal,
                    "tech_stack": prior_state.tech_stack,
                    "locked_decisions": prior_state.locked_decisions,
                    "completed_milestones": prior_state.completed_milestones,
                }
                cont_res = compiler.compile(
                    CompilationRequest(
                        raw_input=thought,
                        mode=PromptMode.CONTINUE,
                        project_id=project_id,
                        target_model=target,
                        backend=BackendProvider.LOCAL_HEURISTIC,
                        modality=InputModality.VOICE,
                    )
                )
                system_c = build_meta_system_prompt(PromptMode.CONTINUE, target)
                user_c = (
                    f"MODE: continue\nTARGET_MODEL: {target.value}\n"
                    f"PROJECT_MEMORY: {json.dumps(state_snapshot)}\n"
                    f"RAW_USER_THOUGHT (voice): {thought}"
                )
                sft_records.append(
                    {
                        "messages": [
                            {"role": "system", "content": system_c},
                            {"role": "user", "content": user_c},
                            {"role": "assistant", "content": cont_res.turn.compiled_prompt},
                        ],
                        "metadata": {
                            "mode": "continue",
                            "target_model": target.value,
                            "score": cont_res.turn.evaluation.total_score,
                            "score_lift": cont_res.score_lift,
                        },
                    }
                )
                dpo_records.append(
                    {
                        "prompt": f"{system_c}\n\n{user_c}",
                        "chosen": cont_res.turn.compiled_prompt,
                        "rejected": _make_rejected_prompt(thought, PromptMode.CONTINUE),
                        "metadata": {
                            "mode": "continue",
                            "chosen_score": cont_res.turn.evaluation.total_score,
                        },
                    }
                )

    sft_path = output_dir / "sft_dataset.jsonl"
    dpo_path = output_dir / "dpo_dataset.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as f:
        for rec in dpo_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"sft_examples": len(sft_records), "dpo_pairs": len(dpo_records)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PromptArchitect SFT & DPO datasets.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "training" / "data",
        help="Directory to write sft_dataset.jsonl and dpo_dataset.jsonl.",
    )
    args = parser.parse_args()
    counts = generate_datasets(args.output_dir)
    print(f"Generated datasets in {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
