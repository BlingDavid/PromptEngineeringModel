"""FastAPI application serving the PromptArchitect REST API and Voice+Text Studio UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .backends import available_backends_status
from .compiler import PromptCompiler
from .evaluator import PromptEvaluator
from .models import (
    CompilationRequest,
    CompilationResult,
    ProjectMemoryPatch,
    ProjectState,
    PromptEvaluation,
    PromptMode,
    RefineTurnRequest,
    TargetModel,
    TurnRecord,
)
from .storage import ProjectStore
from .voice import VoiceTranscriptionError, transcribe_audio_bytes

WEB_DIR = Path(__file__).parent / "web"


class EvaluatePromptRequest(BaseModel):
    prompt: str = Field(min_length=3)
    mode: PromptMode = PromptMode.KICKOFF
    target_model: TargetModel = TargetModel.UNIVERSAL


def create_app(db_path: str | Path | None = None) -> FastAPI:
    app = FastAPI(
        title="PromptArchitect Studio API",
        description="Stateful Voice & Text Prompt Engineering Model for Project Kickoff and Iterative Continuation.",
        version="0.1.0",
    )
    store = ProjectStore(db_path=db_path)
    evaluator = PromptEvaluator()
    compiler = PromptCompiler(store=store, evaluator=evaluator)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "db_path": str(store.db_path),
            "project_count": len(store.list_projects()),
        }

    @app.get("/api/backends")
    def list_backends() -> dict[str, Any]:
        return {"backends": available_backends_status()}

    @app.get("/api/projects", response_model=list[ProjectState])
    def list_projects() -> list[ProjectState]:
        return store.list_projects()

    @app.get("/api/projects/{project_id}", response_model=ProjectState)
    def get_project(project_id: str) -> ProjectState:
        project = store.get(project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found.")
        return project

    @app.patch("/api/projects/{project_id}", response_model=ProjectState)
    def patch_project_memory(project_id: str, patch: ProjectMemoryPatch) -> ProjectState:
        updated = store.patch_memory(project_id, patch)
        if not updated:
            raise HTTPException(status_code=404, detail="Project not found.")
        return updated

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, Any]:
        deleted = store.delete(project_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Project not found.")
        return {"deleted": True, "project_id": project_id}

    @app.post("/api/compile", response_model=CompilationResult)
    def compile_prompt(request: CompilationRequest) -> CompilationResult:
        return compiler.compile(request)

    @app.post("/api/projects/{project_id}/turns/{turn_id}/refine")
    def refine_turn(
        project_id: str,
        turn_id: str,
        request: RefineTurnRequest,
    ) -> dict[str, Any]:
        try:
            project, turn = compiler.refine_turn(project_id, turn_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"project": project, "turn": turn}

    @app.post("/api/evaluate", response_model=PromptEvaluation)
    def evaluate_prompt(request: EvaluatePromptRequest) -> PromptEvaluation:
        return evaluator.evaluate(
            request.prompt,
            mode=request.mode,
            target_model=request.target_model,
        )

    @app.post("/api/transcribe")
    async def transcribe_audio(file: UploadFile = File(...)) -> dict[str, str]:
        data = await file.read()
        try:
            return transcribe_audio_bytes(data, filename=file.filename or "recording.webm")
        except VoiceTranscriptionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
