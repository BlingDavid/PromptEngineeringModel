"""Stateful two-phase PromptCompiler with Generate -> Critique -> Refine loop."""

from __future__ import annotations

import re
from typing import Any

from .backends import BackendError, generate_with_backend
from .evaluator import PromptEvaluator
from .input_processor import InputProcessor
from .models import (
    BackendProvider,
    CompilationRequest,
    CompilationResult,
    NormalizedInput,
    ProjectState,
    PromptEvaluation,
    PromptMode,
    RefineTurnRequest,
    StateDelta,
    TargetModel,
    TurnRecord,
)
from .storage import ProjectStore
from .techniques import (
    INTENT_DIRECTIVES,
    build_continuation_sections,
    build_kickoff_sections,
    build_meta_system_prompt,
    render_structured_prompt,
)


class PromptCompiler:
    """Compiles spoken/typed user ideas into optimal Kickoff and Continuation prompts."""

    def __init__(
        self,
        store: ProjectStore | None = None,
        processor: InputProcessor | None = None,
        evaluator: PromptEvaluator | None = None,
    ) -> None:
        self.store = store or ProjectStore()
        self.processor = processor or InputProcessor()
        self.evaluator = evaluator or PromptEvaluator()

    def compile(self, request: CompilationRequest) -> CompilationResult:
        normalized = self.processor.process(request.raw_input, modality=request.modality)
        project = self._resolve_or_create_project(request, normalized)
        mode = self._resolve_mode(request, project)
        target_model = request.target_model or project.target_model
        domain_spec = self.processor.get_domain_spec(project.domain)

        raw_eval = self.evaluator.evaluate(
            request.raw_input,
            mode=mode,
            target_model=target_model,
        )

        # Build baseline structured draft (used directly for local engine, or as grounded scaffold for LLMs).
        if mode == PromptMode.KICKOFF:
            sections, techniques = build_kickoff_sections(
                project_name=project.name,
                normalized=normalized,
                domain=domain_spec,
                target_model=target_model,
                extra_context=request.extra_context,
            )
        else:
            sections, techniques = build_continuation_sections(
                project=project,
                normalized=normalized,
                domain=domain_spec,
                target_model=target_model,
                extra_context=request.extra_context,
            )

        compiled_prompt = render_structured_prompt(target_model=target_model, sections=sections)
        backend_used = request.backend
        metadata: dict[str, Any] = {}

        if request.backend != BackendProvider.LOCAL_HEURISTIC:
            system_prompt = build_meta_system_prompt(mode, target_model)
            user_payload = self._build_backend_user_message(
                mode=mode,
                project=project,
                normalized=normalized,
                extra_context=request.extra_context,
                scaffold=compiled_prompt,
            )
            try:
                compiled_prompt = generate_with_backend(
                    provider=request.backend,
                    system_prompt=system_prompt,
                    user_prompt=user_payload,
                    model_name=request.model_name,
                )
                techniques.append(f"Neural Synthesis ({request.backend.value})")
            except BackendError as exc:
                # Fall back safely to local deterministic compiler and surface the warning in metadata.
                backend_used = BackendProvider.LOCAL_HEURISTIC
                metadata["backend_fallback_reason"] = str(exc)
                techniques.append("Graceful Fallback to Local Engine")

        evaluation = self.evaluator.evaluate(
            compiled_prompt,
            mode=mode,
            target_model=target_model,
        )

        refinement_passes = 0
        if request.auto_refine and evaluation.total_score < request.refine_threshold:
            compiled_prompt, evaluation = self._auto_refine(
                prompt=compiled_prompt,
                evaluation=evaluation,
                mode=mode,
                target_model=target_model,
                backend=backend_used,
                model_name=request.model_name,
            )
            refinement_passes += 1
            techniques.append("Self-Refine Quality Loop (Critique -> Patch)")

        delta = self._extract_state_delta(mode=mode, normalized=normalized)
        turn = TurnRecord(
            turn_number=len(project.turns) + 1,
            mode=mode,
            modality=request.modality,
            target_model=target_model,
            backend_used=backend_used,
            raw_input=request.raw_input.strip(),
            cleaned_input=normalized.cleaned_text,
            compiled_prompt=compiled_prompt,
            clarifying_questions=normalized.ambiguities if mode == PromptMode.KICKOFF else [],
            applied_techniques=techniques,
            state_delta=delta,
            evaluation=evaluation,
            refinement_passes=refinement_passes,
        )

        self._apply_state_delta(project=project, turn=turn, normalized=normalized, mode=mode)
        self.store.save(project)

        score_lift = round(evaluation.total_score - raw_eval.total_score, 1)
        return CompilationResult(
            project=project,
            turn=turn,
            normalized_input=normalized,
            raw_input_evaluation=raw_eval,
            score_lift=score_lift,
            metadata=metadata,
        )

    def refine_turn(
        self,
        project_id: str,
        turn_id: str,
        request: RefineTurnRequest,
    ) -> tuple[ProjectState, TurnRecord]:
        project = self.store.get(project_id)
        if not project:
            raise KeyError(f"Project '{project_id}' not found.")

        target_turn = next((t for t in project.turns if t.turn_id == turn_id), None)
        if not target_turn:
            raise KeyError(f"Turn '{turn_id}' not found in project '{project_id}'.")

        target_model = request.target_model or target_turn.target_model
        feedback = request.feedback.strip()

        if request.backend != BackendProvider.LOCAL_HEURISTIC:
            system_prompt = build_meta_system_prompt(target_turn.mode, target_model)
            user_prompt = (
                "Refine the following compiled prompt according to the user's explicit feedback.\n"
                "Preserve all valid constraints, context, and verification criteria unless the feedback asks to change them.\n\n"
                f"USER FEEDBACK:\n{feedback}\n\n"
                f"CURRENT PROMPT:\n{target_turn.compiled_prompt}"
            )
            try:
                refined = generate_with_backend(
                    provider=request.backend,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model_name=request.model_name,
                )
            except BackendError:
                refined = self._apply_local_feedback_patch(
                    target_turn.compiled_prompt,
                    feedback,
                    target_model,
                )
        else:
            refined = self._apply_local_feedback_patch(
                target_turn.compiled_prompt,
                feedback,
                target_model,
            )

        evaluation = self.evaluator.evaluate(
            refined,
            mode=target_turn.mode,
            target_model=target_model,
        )
        target_turn.compiled_prompt = refined
        target_turn.target_model = target_model
        target_turn.evaluation = evaluation
        target_turn.refinement_passes += 1
        if "User-Guided Refinement" not in target_turn.applied_techniques:
            target_turn.applied_techniques.append("User-Guided Refinement")

        self.store.save(project)
        return project, target_turn

    def _resolve_or_create_project(
        self,
        request: CompilationRequest,
        normalized: NormalizedInput,
    ) -> ProjectState:
        if request.project_id:
            existing = self.store.get(request.project_id)
            if existing:
                return existing

        name = (request.project_name or "").strip() or self._infer_project_name(normalized.cleaned_text)
        return ProjectState(
            name=name,
            domain=normalized.detected_domain,
            domain_label=normalized.domain_label,
            target_model=request.target_model,
            phase="kickoff",
            genesis_goal=normalized.cleaned_text,
            tech_stack=list(normalized.extracted_technologies),
            constraints=list(normalized.extracted_constraints),
            open_questions=list(normalized.ambiguities),
            active_focus="Initial Project Kickoff",
        )

    def _resolve_mode(self, request: CompilationRequest, project: ProjectState) -> PromptMode:
        if request.mode is not None:
            return request.mode
        return PromptMode.CONTINUE if len(project.turns) > 0 else PromptMode.KICKOFF

    def _infer_project_name(self, cleaned_text: str) -> str:
        # Strip leading conversational openers to synthesize a crisp title.
        stripped = re.sub(
            r"^(?:i(?:'d| would)?\s+(?:like|want)\s+to\s+(?:create|build|make|develop|design|start)\s+(?:a|an|the)?\s*|"
            r"let's\s+(?:build|create|make)\s+(?:a|an|the)?\s*|"
            r"help me\s+(?:build|create|make)\s+(?:a|an|the)?\s*)",
            "",
            cleaned_text,
            flags=re.IGNORECASE,
        ).strip()
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+-]*", stripped)
        if not words:
            return "Untitled Project"
        title_words = words[:5]
        return " ".join(w.capitalize() if w.islower() else w for w in title_words)

    def _build_backend_user_message(
        self,
        *,
        mode: PromptMode,
        project: ProjectState,
        normalized: NormalizedInput,
        extra_context: str | None,
        scaffold: str,
    ) -> str:
        state_summary = {
            "project_name": project.name,
            "domain": project.domain_label,
            "genesis_goal": project.genesis_goal,
            "tech_stack": project.tech_stack,
            "locked_decisions": project.locked_decisions[-8:],
            "constraints": project.constraints[-6:],
            "completed_milestones": project.completed_milestones[-6:],
            "active_focus": project.active_focus,
            "turn_count": len(project.turns),
        }
        parts = [
            f"MODE: {mode.value}",
            f"PROJECT_STATE: {state_summary}",
            f"RAW_USER_THOUGHT ({normalized.modality.value}): {normalized.raw_text}",
            f"CLEANED_INTENT: {normalized.cleaned_text}",
        ]
        if normalized.detected_corrections:
            parts.append(f"USER_OVERRIDES: {normalized.detected_corrections}")
        if extra_context:
            parts.append(f"EXTRA_CONTEXT: {extra_context}")
        parts.append(
            "GROUNDED_STRUCTURAL_REFERENCE (improve depth, clarity, and specificity while keeping all real user intent):\n"
            f"{scaffold}"
        )
        return "\n\n".join(parts)

    def _auto_refine(
        self,
        *,
        prompt: str,
        evaluation: PromptEvaluation,
        mode: PromptMode,
        target_model: TargetModel,
        backend: BackendProvider,
        model_name: str | None,
    ) -> tuple[str, PromptEvaluation]:
        missing_notes = "\n".join(f"- {s}" for s in evaluation.improvement_suggestions)
        if not missing_notes:
            return prompt, evaluation

        if backend != BackendProvider.LOCAL_HEURISTIC:
            system_prompt = build_meta_system_prompt(mode, target_model)
            user_prompt = (
                "The draft prompt scored below the quality threshold. "
                "Patch ONLY the identified weaknesses while keeping the prompt crisp and faithful to user intent.\n\n"
                f"WEAKNESSES TO FIX:\n{missing_notes}\n\n"
                f"DRAFT PROMPT:\n{prompt}"
            )
            try:
                candidate = generate_with_backend(
                    provider=backend,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model_name=model_name,
                )
                new_eval = self.evaluator.evaluate(candidate, mode=mode, target_model=target_model)
                if new_eval.total_score >= evaluation.total_score:
                    return candidate, new_eval
            except BackendError:
                pass

        # Deterministic rubric patcher guarantees improvement on missing dimensions.
        patched = prompt
        failing_keys = {d.key for d in evaluation.dimensions if not d.passed}
        additions: list[tuple[str, str, str]] = []
        if "constraints" in failing_keys:
            additions.append(
                (
                    "constraints",
                    "Constraints & Guardrails",
                    "- Preserve existing working behavior; do not invent unrequested scope.\n"
                    "- Avoid placeholder stubs or fabricated APIs.",
                )
            )
        if "anti_hallucination" in failing_keys:
            additions.append(
                (
                    "guardrails",
                    "Assumption & Anti-Hallucination Protocol",
                    "- Explicitly state any working assumptions and ask clarifying questions before making irreversible choices.\n"
                    "- Never fabricate facts, test outcomes, or citations; label unknowns clearly.",
                )
            )
        if "output_contract" in failing_keys:
            additions.append(
                (
                    "output_contract",
                    "Output Contract & Deliverables",
                    "1. Brief plan summary.\n2. Concrete step-by-step implementation.\n3. Verification checklist and next step.",
                )
            )
        if "verification" in failing_keys:
            additions.append(
                (
                    "verification",
                    "Verification & Acceptance Criteria",
                    "- Provide objective pass/fail acceptance checks and automated tests covering edge cases.\n"
                    "- Perform a final self-audit against all stated constraints.",
                )
            )

        if additions:
            extra_block = render_structured_prompt(target_model=target_model, sections=additions)
            patched = f"{patched}\n\n{extra_block}"
        new_eval = self.evaluator.evaluate(patched, mode=mode, target_model=target_model)
        return patched, new_eval

    def _apply_local_feedback_patch(
        self,
        existing_prompt: str,
        feedback: str,
        target_model: TargetModel,
    ) -> str:
        block = render_structured_prompt(
            target_model=target_model,
            sections=[
                (
                    "refinement_directive",
                    "Refinement Directive (User Steering)",
                    f"- Apply this explicit adjustment with high priority: {feedback}\n"
                    "- Re-verify all deliverables and constraints against this refinement.",
                )
            ],
        )
        return f"{existing_prompt.strip()}\n\n{block}"

    def _extract_state_delta(self, mode: PromptMode, normalized: NormalizedInput) -> StateDelta:
        intent_title, _ = INTENT_DIRECTIVES[normalized.continuation_intent]
        new_decisions: list[str] = []
        if normalized.detected_corrections:
            for corr in normalized.detected_corrections:
                new_decisions.append(f"Override: {corr}")
        elif mode == PromptMode.KICKOFF and normalized.extracted_technologies:
            new_decisions.append(f"Initial stack includes: {', '.join(normalized.extracted_technologies)}")

        short_summary = normalized.cleaned_text[:110].rstrip(" ,.;")
        if len(normalized.cleaned_text) > 110:
            short_summary += "..."

        new_milestones = (
            [f"Kickoff specification drafted: {short_summary}"]
            if mode == PromptMode.KICKOFF
            else [f"{intent_title}: {short_summary}"]
        )

        return StateDelta(
            new_decisions=new_decisions,
            new_milestones=new_milestones,
            new_constraints=list(normalized.extracted_constraints),
            new_open_questions=list(normalized.ambiguities) if mode == PromptMode.KICKOFF else [],
            active_focus=f"{intent_title} — {short_summary}" if mode == PromptMode.CONTINUE else "Project Kickoff & Architecture",
            stack_additions=list(normalized.extracted_technologies),
        )

    def _apply_state_delta(
        self,
        *,
        project: ProjectState,
        turn: TurnRecord,
        normalized: NormalizedInput,
        mode: PromptMode,
    ) -> None:
        delta = turn.state_delta
        if mode == PromptMode.KICKOFF:
            project.genesis_goal = normalized.cleaned_text
            project.domain = normalized.detected_domain
            project.domain_label = normalized.domain_label
            project.phase = "iteration"
        else:
            project.phase = f"iteration_{len(project.turns) + 1}"

        project.target_model = turn.target_model

        for item in delta.stack_additions:
            if item not in project.tech_stack:
                project.tech_stack.append(item)
        for dec in delta.new_decisions:
            if dec not in project.locked_decisions:
                project.locked_decisions.append(dec)
        for con in delta.new_constraints:
            if con not in project.constraints:
                project.constraints.append(con)
        for ms in delta.new_milestones:
            if ms not in project.completed_milestones:
                project.completed_milestones.append(ms)
        if delta.new_open_questions:
            for q in delta.new_open_questions:
                if q not in project.open_questions:
                    project.open_questions.append(q)
        if delta.active_focus:
            project.active_focus = delta.active_focus

        project.turns.append(turn)
