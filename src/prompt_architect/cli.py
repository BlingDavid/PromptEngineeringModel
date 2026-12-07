"""Click CLI for PromptArchitect (kickoff, continue, inspect, evaluate, serve)."""

from __future__ import annotations

import json
from pathlib import Path

import click
import uvicorn

from .api import create_app
from .compiler import PromptCompiler
from .evaluator import PromptEvaluator
from .models import (
    BackendProvider,
    CompilationRequest,
    InputModality,
    PromptMode,
    TargetModel,
)
from .storage import ProjectStore


@click.group()
@click.option("--db", "db_path", default=None, help="Path to SQLite project memory database.")
@click.pass_context
def cli(ctx: click.Context, db_path: str | None) -> None:
    """PromptArchitect — Stateful Prompt Engineering Model & Studio."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path


@cli.command()
@click.argument("idea")
@click.option("--name", "project_name", default=None, help="Optional project name.")
@click.option(
    "--target",
    type=click.Choice([m.value for m in TargetModel]),
    default=TargetModel.UNIVERSAL.value,
    show_default=True,
    help="Target AI model format.",
)
@click.option(
    "--backend",
    type=click.Choice([b.value for b in BackendProvider]),
    default=BackendProvider.LOCAL_HEURISTIC.value,
    show_default=True,
    help="Prompt synthesis backend.",
)
@click.option("--model", "model_name", default=None, help="Override backend model name.")
@click.option("--voice-transcript", is_flag=True, help="Mark input as spoken transcript.")
@click.option("--json-out", is_flag=True, help="Output structured JSON.")
@click.pass_context
def kickoff(
    ctx: click.Context,
    idea: str,
    project_name: str | None,
    target: str,
    backend: str,
    model_name: str | None,
    voice_transcript: bool,
    json_out: bool,
) -> None:
    """Compile a rough project idea into an optimal Kickoff prompt and initialize project memory."""
    compiler = PromptCompiler(store=ProjectStore(db_path=ctx.obj["db_path"]))
    result = compiler.compile(
        CompilationRequest(
            raw_input=idea,
            mode=PromptMode.KICKOFF,
            project_name=project_name,
            target_model=TargetModel(target),
            backend=BackendProvider(backend),
            model_name=model_name,
            modality=InputModality.VOICE if voice_transcript else InputModality.TEXT,
        )
    )
    if json_out:
        click.echo(result.model_dump_json(indent=2))
        return

    click.echo(f"Project ID : {result.project.project_id}")
    click.echo(f"Project    : {result.project.name} ({result.project.domain_label})")
    click.echo(
        f"Quality    : {result.turn.evaluation.total_score}/100 ({result.turn.evaluation.grade}) "
        f"[+{result.score_lift} lift over raw input]"
    )
    click.echo("-" * 72)
    click.echo(result.turn.compiled_prompt)


@cli.command(name="continue")
@click.argument("project_id")
@click.argument("thoughts")
@click.option(
    "--target",
    type=click.Choice([m.value for m in TargetModel]),
    default=None,
    help="Optional target AI model override.",
)
@click.option(
    "--backend",
    type=click.Choice([b.value for b in BackendProvider]),
    default=BackendProvider.LOCAL_HEURISTIC.value,
    show_default=True,
)
@click.option("--model", "model_name", default=None, help="Override backend model name.")
@click.option("--extra-context", default=None, help="Optional workspace or code snippet context.")
@click.option("--json-out", is_flag=True, help="Output structured JSON.")
@click.pass_context
def continue_project(
    ctx: click.Context,
    project_id: str,
    thoughts: str,
    target: str | None,
    backend: str,
    model_name: str | None,
    extra_context: str | None,
    json_out: bool,
) -> None:
    """Compile mid-project thoughts into a stateful Continuation prompt."""
    store = ProjectStore(db_path=ctx.obj["db_path"])
    existing = store.get(project_id)
    if not existing:
        raise click.ClickException(f"Project '{project_id}' not found.")

    compiler = PromptCompiler(store=store)
    result = compiler.compile(
        CompilationRequest(
            raw_input=thoughts,
            mode=PromptMode.CONTINUE,
            project_id=project_id,
            target_model=TargetModel(target) if target else existing.target_model,
            backend=BackendProvider(backend),
            model_name=model_name,
            extra_context=extra_context,
        )
    )
    if json_out:
        click.echo(result.model_dump_json(indent=2))
        return

    click.echo(f"Project    : {result.project.name} (Turn #{result.turn.turn_number})")
    click.echo(f"Intent     : {result.normalized_input.continuation_intent.value}")
    click.echo(
        f"Quality    : {result.turn.evaluation.total_score}/100 ({result.turn.evaluation.grade}) "
        f"[+{result.score_lift} lift]"
    )
    click.echo("-" * 72)
    click.echo(result.turn.compiled_prompt)


@cli.command(name="list")
@click.pass_context
def list_projects(ctx: click.Context) -> None:
    """List all saved projects in memory."""
    store = ProjectStore(db_path=ctx.obj["db_path"])
    projects = store.list_projects()
    if not projects:
        click.echo("No projects stored yet. Run `prompt-architect kickoff \"...\"` to start one.")
        return
    for p in projects:
        click.echo(
            f"{p.project_id}  |  {p.name}  |  {p.domain_label}  |  turns={len(p.turns)}  |  target={p.target_model.value}"
        )


@cli.command()
@click.argument("project_id")
@click.pass_context
def inspect(ctx: click.Context, project_id: str) -> None:
    """Inspect persistent Project Memory for a project."""
    store = ProjectStore(db_path=ctx.obj["db_path"])
    project = store.get(project_id)
    if not project:
        raise click.ClickException(f"Project '{project_id}' not found.")
    click.echo(project.model_dump_json(indent=2))


@cli.command()
@click.argument("prompt_or_file")
@click.option(
    "--mode",
    type=click.Choice([m.value for m in PromptMode]),
    default=PromptMode.KICKOFF.value,
)
@click.option(
    "--target",
    type=click.Choice([m.value for m in TargetModel]),
    default=TargetModel.UNIVERSAL.value,
)
def evaluate(prompt_or_file: str, mode: str, target: str) -> None:
    """Score any prompt string or markdown/text file on the 8-dimension rubric."""
    path = Path(prompt_or_file)
    text = path.read_text(encoding="utf-8") if path.exists() and path.is_file() else prompt_or_file
    evaluator = PromptEvaluator()
    score = evaluator.evaluate(text, mode=PromptMode(mode), target_model=TargetModel(target))
    click.echo(json.dumps(score.model_dump(), indent=2))


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
@click.pass_context
def serve(ctx: click.Context, host: str, port: int) -> None:
    """Launch the PromptArchitect Voice + Text Studio web interface."""
    app = create_app(db_path=ctx.obj["db_path"])
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    cli()
