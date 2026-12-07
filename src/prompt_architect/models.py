"""Core Pydantic schemas for PromptArchitect state, compilation, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PromptMode(str, Enum):
    KICKOFF = "kickoff"
    CONTINUE = "continue"


class TargetModel(str, Enum):
    UNIVERSAL = "universal"
    CLAUDE = "claude"
    GPT = "gpt"
    GEMINI = "gemini"
    CODING_AGENT = "coding_agent"


class BackendProvider(str, Enum):
    LOCAL_HEURISTIC = "local_heuristic"
    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class InputModality(str, Enum):
    TEXT = "text"
    VOICE = "voice"


class ContinuationIntent(str, Enum):
    FEATURE_EXPANSION = "feature_expansion"
    BUG_FIX = "bug_fix"
    REFACTOR = "refactor"
    PIVOT = "pivot"
    POLISH_UX = "polish_ux"
    TESTING_VERIFICATION = "testing_verification"
    DEPLOYMENT = "deployment"
    NEXT_STEP = "next_step"


class NormalizedInput(BaseModel):
    raw_text: str
    cleaned_text: str
    modality: InputModality = InputModality.TEXT
    fillers_removed: int = 0
    detected_domain: str = "software_engineering"
    domain_label: str = "Software Engineering"
    continuation_intent: ContinuationIntent = ContinuationIntent.NEXT_STEP
    extracted_technologies: list[str] = Field(default_factory=list)
    extracted_constraints: list[str] = Field(default_factory=list)
    detected_corrections: list[str] = Field(default_factory=list)
    detected_goals: list[str] = Field(default_factory=list)
    detected_audience: str | None = None
    ambiguities: list[str] = Field(default_factory=list)


class RubricDimensionScore(BaseModel):
    key: str
    name: str
    score: float = Field(ge=0.0, le=12.5)
    max_score: float = 12.5
    passed: bool
    feedback: str


class PromptEvaluation(BaseModel):
    total_score: float = Field(ge=0.0, le=100.0)
    grade: str
    dimensions: list[RubricDimensionScore]
    strengths: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)


class StateDelta(BaseModel):
    new_decisions: list[str] = Field(default_factory=list)
    new_milestones: list[str] = Field(default_factory=list)
    new_constraints: list[str] = Field(default_factory=list)
    new_open_questions: list[str] = Field(default_factory=list)
    active_focus: str | None = None
    stack_additions: list[str] = Field(default_factory=list)


class TurnRecord(BaseModel):
    turn_id: str = Field(default_factory=lambda: uuid4().hex[:10])
    turn_number: int
    mode: PromptMode
    modality: InputModality = InputModality.TEXT
    target_model: TargetModel = TargetModel.UNIVERSAL
    backend_used: BackendProvider = BackendProvider.LOCAL_HEURISTIC
    raw_input: str
    cleaned_input: str
    compiled_prompt: str
    clarifying_questions: list[str] = Field(default_factory=list)
    applied_techniques: list[str] = Field(default_factory=list)
    state_delta: StateDelta = Field(default_factory=StateDelta)
    evaluation: PromptEvaluation
    refinement_passes: int = 0
    created_at: datetime = Field(default_factory=utc_now)


class ProjectState(BaseModel):
    project_id: str = Field(default_factory=lambda: f"proj_{uuid4().hex[:8]}")
    name: str
    domain: str = "software_engineering"
    domain_label: str = "Software Engineering"
    target_model: TargetModel = TargetModel.UNIVERSAL
    phase: str = "kickoff"
    genesis_goal: str = ""
    architecture_summary: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    locked_decisions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    completed_milestones: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    active_focus: str = ""
    turns: list[TurnRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class CompilationRequest(BaseModel):
    raw_input: str = Field(min_length=3, description="Spoken transcript or typed project idea/thought.")
    mode: PromptMode | None = None
    project_id: str | None = None
    project_name: str | None = None
    target_model: TargetModel = TargetModel.UNIVERSAL
    backend: BackendProvider = BackendProvider.LOCAL_HEURISTIC
    model_name: str | None = None
    modality: InputModality = InputModality.TEXT
    auto_refine: bool = True
    refine_threshold: float = Field(default=86.0, ge=50.0, le=99.0)
    extra_context: str | None = None


class CompilationResult(BaseModel):
    project: ProjectState
    turn: TurnRecord
    normalized_input: NormalizedInput
    raw_input_evaluation: PromptEvaluation
    score_lift: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProjectMemoryPatch(BaseModel):
    name: str | None = None
    genesis_goal: str | None = None
    architecture_summary: str | None = None
    target_model: TargetModel | None = None
    tech_stack: list[str] | None = None
    locked_decisions: list[str] | None = None
    constraints: list[str] | None = None
    completed_milestones: list[str] | None = None
    open_questions: list[str] | None = None
    active_focus: str | None = None


class RefineTurnRequest(BaseModel):
    feedback: str = Field(min_length=2, description="User instruction for tightening or adjusting the prompt.")
    target_model: TargetModel | None = None
    backend: BackendProvider = BackendProvider.LOCAL_HEURISTIC
    model_name: str | None = None
