"""8-Dimension Research-Grade Prompt Quality Evaluator."""

from __future__ import annotations

import re

from .models import PromptEvaluation, PromptMode, RubricDimensionScore, TargetModel


class PromptEvaluator:
    """Evaluates raw or compiled prompts across 8 orthogonal prompt-engineering dimensions."""

    def evaluate(
        self,
        prompt: str,
        *,
        mode: PromptMode = PromptMode.KICKOFF,
        target_model: TargetModel = TargetModel.UNIVERSAL,
    ) -> PromptEvaluation:
        text = prompt.strip()
        lowered = text.lower()
        words = text.split()
        word_count = len(words)

        dims = [
            self._score_goal_clarity(text, lowered, word_count),
            self._score_context_grounding(lowered, mode),
            self._score_constraints(lowered),
            self._score_structural_hygiene(text, target_model),
            self._score_output_contract(lowered),
            self._score_verification(lowered),
            self._score_anti_hallucination(lowered),
            self._score_target_alignment(text, lowered, target_model),
        ]

        total = round(sum(d.score for d in dims), 1)
        grade = self._grade(total)
        strengths = [f"{d.name} ({d.score:.1f}/{d.max_score:.1f})" for d in dims if d.score >= 10.0]
        suggestions = [f"{d.name}: {d.feedback}" for d in dims if not d.passed]

        return PromptEvaluation(
            total_score=total,
            grade=grade,
            dimensions=dims,
            strengths=strengths,
            improvement_suggestions=suggestions,
        )

    def _score_goal_clarity(self, text: str, lowered: str, word_count: int) -> RubricDimensionScore:
        score = 0.0
        has_action = bool(
            re.search(
                r"\b(build|design|implement|create|bootstrap|execute|refactor|fix|diagnose|deliver|generate|architect|develop|evaluate|integrate)\b",
                lowered,
            )
        )
        has_goal_section = bool(re.search(r"(objective|goal|mission|task|iteration objective)", lowered))
        has_filler = bool(re.search(r"\b(um+|uh+|basically|sort of|kind of|you know)\b", lowered))

        if has_action:
            score += 4.5
        if has_goal_section:
            score += 4.5
        if word_count >= 25:
            score += 2.0
        if not has_filler and word_count >= 12:
            score += 1.5
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Primary objective is concrete, actionable, and free of conversational noise."
            if passed
            else "State one crisp primary objective using concrete action verbs and remove vague fillers."
        )
        return RubricDimensionScore(
            key="goal_clarity",
            name="Goal Clarity & Specificity",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_context_grounding(self, lowered: str, mode: PromptMode) -> RubricDimensionScore:
        score = 0.0
        if re.search(r"\b(role|act as|domain|audience|user|context|project)\b", lowered):
            score += 5.0
        if re.search(r"\b(stack|architecture|environment|technologies|milestone|iteration)\b", lowered):
            score += 4.5
        if mode == PromptMode.CONTINUE:
            if re.search(r"\b(locked|decision|previous|completed|persistent|carry|existing|invariant)\b", lowered):
                score += 3.0
        else:
            if re.search(r"\b(project name|domain|audience|scope|mvp|kickoff)\b", lowered):
                score += 3.0
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Prompt anchors the model in explicit role, domain, and project context."
            if passed
            else "Inject explicit project context, target domain, and (for continuations) locked prior decisions."
        )
        return RubricDimensionScore(
            key="context_grounding",
            name="Context & State Grounding",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_constraints(self, lowered: str) -> RubricDimensionScore:
        score = 0.0
        if re.search(r"\b(constraints?|guardrails?|invariants?|boundaries|boundary|non-goals?|scope discipline)\b", lowered):
            score += 5.5
        negative_guards = len(
            re.findall(r"\b(do not|don't|never|avoid|without|must not|preserve|no placeholder)\b", lowered)
        )
        score += min(7.0, negative_guards * 2.5)
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Clear constraints and boundaries prevent scope drift and regressions."
            if passed
            else "Add explicit constraints, non-goals, and regression invariants (what must NOT change)."
        )
        return RubricDimensionScore(
            key="constraints",
            name="Constraint & Boundary Precision",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_structural_hygiene(self, text: str, target_model: TargetModel) -> RubricDimensionScore:
        headings = len(re.findall(r"^#{1,3}\s+.+$", text, re.MULTILINE))
        xml_tags = len(re.findall(r"<([a-z_]+)>.+?</\1>", text, re.DOTALL))
        bullets = len(re.findall(r"^\s*(?:[-*]|\d+\.)\s+", text, re.MULTILINE))

        score = 0.0
        if target_model == TargetModel.CLAUDE:
            if xml_tags >= 4:
                score += 8.5
            elif headings >= 3:
                score += 5.5
        else:
            if headings >= 4 or xml_tags >= 4:
                score += 8.5
            elif headings >= 2 or xml_tags >= 2:
                score += 5.0

        if bullets >= 4:
            score += 4.0
        elif bullets >= 2:
            score += 2.0

        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Instructions and data are cleanly delimited into scannable sections."
            if passed
            else "Separate role, context, requirements, constraints, and output format into clear sections."
        )
        return RubricDimensionScore(
            key="structural_hygiene",
            name="Structural Hygiene & Scannability",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_output_contract(self, lowered: str) -> RubricDimensionScore:
        score = 0.0
        if re.search(
            r"\b(output[\s_]contract|deliverables?|structure your response|deliver your response|output format|deliver:)\b",
            lowered,
        ):
            score += 6.5
        if re.search(
            r"\b(step-by-step|summary|quickstart|implementation|next iteration|next step|change summary)\b",
            lowered,
        ):
            score += 6.0
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Explicit deliverable ordering and output contract reduce response ambiguity."
            if passed
            else "Specify an exact output contract listing the ordered deliverables expected from the model."
        )
        return RubricDimensionScore(
            key="output_contract",
            name="Output Contract & Deliverables",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_verification(self, lowered: str) -> RubricDimensionScore:
        score = 0.0
        if re.search(
            r"\b(verification|acceptance criteria|tests?|verify|benchmark|regression checks?|pass/fail)\b",
            lowered,
        ):
            score += 7.0
        if re.search(r"\b(edge cases?|self-audit|reproduc|error handling|automated tests?|confirm)\b", lowered):
            score += 5.5
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Concrete verification and acceptance criteria define an objective 'done' bar."
            if passed
            else "Add concrete verification steps, tests, or pass/fail acceptance criteria."
        )
        return RubricDimensionScore(
            key="verification",
            name="Verification & Acceptance Criteria",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_anti_hallucination(self, lowered: str) -> RubricDimensionScore:
        score = 0.0
        if re.search(
            r"\b(assumptions?|clarifying[\s_]questions?|ask before|never fabricate|do not fabricate|unknowns?|anti-hallucination|unclear)\b",
            lowered,
        ):
            score += 8.0
        if re.search(r"\b(state your|explicitly|verify|confirm|gaps?|trade-offs?|risks?)\b", lowered):
            score += 4.5
        score = min(12.5, score)
        passed = score >= 9.0
        feedback = (
            "Includes explicit guardrails for handling unknowns and surfacing assumptions."
            if passed
            else "Add anti-hallucination rules instructing the model to state assumptions and ask when blocked."
        )
        return RubricDimensionScore(
            key="anti_hallucination",
            name="Ambiguity & Anti-Hallucination Guardrails",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    def _score_target_alignment(
        self, text: str, lowered: str, target_model: TargetModel
    ) -> RubricDimensionScore:
        score = 5.0
        if target_model == TargetModel.CLAUDE:
            xml_count = len(re.findall(r"<[a-z_]+>", text))
            score = 12.5 if xml_count >= 5 else (8.0 if xml_count >= 2 else 4.0)
        elif target_model == TargetModel.GEMINI:
            ctx_pos = lowered.find("context")
            obj_pos = lowered.find("objective")
            if ctx_pos != -1 and (obj_pos == -1 or ctx_pos < obj_pos):
                score = 12.5
            else:
                score = 7.5
        elif target_model == TargetModel.CODING_AGENT:
            hits = sum(
                1
                for kw in ("codebase", "workspace", "diff", "file", "test", "command", "regression")
                if kw in lowered
            )
            score = min(12.5, 4.5 + hits * 2.0)
        elif target_model == TargetModel.GPT:
            has_md = bool(re.search(r"^##\s+", text, re.MULTILINE))
            has_num = bool(re.search(r"^\d+\.\s+", text, re.MULTILINE))
            score = 12.5 if (has_md and has_num) else (8.5 if has_md else 5.0)
        else:
            has_md = bool(re.search(r"^##\s+", text, re.MULTILINE))
            has_list = bool(re.search(r"^\s*(?:[-*]|\d+\.)\s+", text, re.MULTILINE))
            score = 12.5 if (has_md and has_list) else 6.0

        passed = score >= 9.5
        feedback = (
            f"Formatting and directives are tailored for {target_model.value}."
            if passed
            else f"Adapt structure specifically to {target_model.value} conventions."
        )
        return RubricDimensionScore(
            key="target_alignment",
            name="Target-Model Alignment",
            score=round(score, 1),
            passed=passed,
            feedback=feedback,
        )

    @staticmethod
    def _grade(total: float) -> str:
        if total >= 93:
            return "S"
        if total >= 85:
            return "A"
        if total >= 75:
            return "B"
        if total >= 60:
            return "C"
        return "D"
