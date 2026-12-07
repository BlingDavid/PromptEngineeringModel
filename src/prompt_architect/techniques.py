"""Research-backed prompt formatting adapters and meta-system prompts."""

from __future__ import annotations

from .input_processor import DomainSpec
from .models import ContinuationIntent, NormalizedInput, ProjectState, PromptMode, TargetModel

INTENT_DIRECTIVES: dict[ContinuationIntent, tuple[str, str]] = {
    ContinuationIntent.FEATURE_EXPANSION: (
        "Incremental Feature Expansion",
        "Integrate the requested capability cleanly into the existing architecture without duplicating logic or breaking existing flows.",
    ),
    ContinuationIntent.BUG_FIX: (
        "Root-Cause Debugging & Regression-Safe Fix",
        "Diagnose the root cause first, explain why it happens, apply the minimal targeted fix, and add a regression test preventing recurrence.",
    ),
    ContinuationIntent.REFACTOR: (
        "Behavior-Preserving Refactoring",
        "Improve modularity, clarity, or performance while keeping all external contracts and verified behaviors strictly intact.",
    ),
    ContinuationIntent.PIVOT: (
        "Controlled Architectural Pivot",
        "Explicitly supersede outdated decisions, list every affected module/interface, migrate cleanly, and update state documentation.",
    ),
    ContinuationIntent.POLISH_UX: (
        "Interface & Experience Refinement",
        "Elevate usability, visual hierarchy, responsiveness, and edge-case feedback without introducing unnecessary visual clutter.",
    ),
    ContinuationIntent.TESTING_VERIFICATION: (
        "Verification, Evaluation & Hardening",
        "Design comprehensive automated tests and measurable quality checks covering normal flows, edge cases, and failure recovery.",
    ),
    ContinuationIntent.DEPLOYMENT: (
        "Packaging, Release & Production Readiness",
        "Prepare reproducible configuration, environment guards, documentation, and verification checks for reliable shipping.",
    ),
    ContinuationIntent.NEXT_STEP: (
        "Next Milestone Execution",
        "Advance the project logically from the last completed milestone to the next highest-leverage deliverable.",
    ),
}


def build_meta_system_prompt(mode: PromptMode, target_model: TargetModel) -> str:
    """Canonical researcher-grade system prompt used by LLM backends and SFT/DPO training."""
    target_guidance = {
        TargetModel.CLAUDE: (
            "Format the compiled prompt using clean semantic XML tags "
            "(<role>, <project_context>, <objective>, <requirements>, <constraints>, "
            "<output_contract>, <verification>, <clarifying_questions>) because Claude parses XML boundaries with high fidelity."
        ),
        TargetModel.GPT: (
            "Format the compiled prompt with crisp Markdown headings, explicit numbered execution steps, "
            "a strict Deliverables / Output Contract section, and concrete acceptance criteria."
        ),
        TargetModel.GEMINI: (
            "Order the compiled prompt context-first, anchor all instructions in explicit grounding rules, "
            "and close with a concrete Verification & Self-Check protocol."
        ),
        TargetModel.CODING_AGENT: (
            "Format the compiled prompt for an autonomous coding agent (e.g., Cursor, Claude Code, Antigravity): "
            "include repository scope, architectural invariants, incremental file-level plan, concrete verification commands, "
            "and strict minimal-diff / no-regression discipline."
        ),
        TargetModel.UNIVERSAL: (
            "Format the compiled prompt using clean, universally portable Markdown sections that perform strongly "
            "across Claude, GPT, Gemini, and open-weight models."
        ),
    }[target_model]

    mode_guidance = (
        "MODE: PROJECT KICKOFF (GENESIS).\n"
        "Transform the user's raw spoken or typed project idea into the highest-leverage kickoff prompt possible. "
        "Include calibrated domain expertise, crisp north-star objective, inferred architecture/milestones, "
        "constraint-first guardrails, anti-hallucination instructions (ask before assuming), exact first-step deliverables, "
        "and verifiable acceptance criteria."
        if mode == PromptMode.KICKOFF
        else "MODE: ITERATIVE CONTINUATION (EVOLUTION).\n"
        "Transform the user's raw mid-project thoughts into a delta-aware continuation prompt grounded in the provided "
        "Project Memory (genesis goal, locked decisions, completed milestones, constraints). Explicitly preserve invariants, "
        "resolve any user self-corrections or pivots, scope the next delta tightly, and specify exact verification steps."
    )

    return (
        "You are PromptArchitect, a Principal AI Researcher and Prompt Engineering Specialist.\n"
        "Your sole task is to compile raw, potentially messy spoken or typed human thoughts into an optimal, "
        "ready-to-paste prompt for a downstream AI model.\n\n"
        f"{mode_guidance}\n\n"
        f"TARGET MODEL ADAPTATION ({target_model.value}):\n{target_guidance}\n\n"
        "STRICT OUTPUT RULES:\n"
        "- Return ONLY the compiled prompt itself—no preamble like 'Here is your prompt:'.\n"
        "- Preserve every real requirement and override from the user; never invent unrequested bloat.\n"
        "- Include explicit anti-hallucination guardrails (state assumptions explicitly; ask clarifying questions when blocked).\n"
        "- Include concrete, testable verification / acceptance criteria.\n"
    )


def render_structured_prompt(
    *,
    target_model: TargetModel,
    sections: list[tuple[str, str, str]],
) -> str:
    """Render `(xml_tag, markdown_heading, body)` tuples into the target model's native structure."""
    blocks: list[str] = []
    if target_model == TargetModel.CLAUDE:
        for xml_tag, _heading, body in sections:
            clean_body = body.strip()
            if clean_body:
                blocks.append(f"<{xml_tag}>\n{clean_body}\n</{xml_tag}>")
        return "\n\n".join(blocks)

    if target_model == TargetModel.GEMINI:
        # Gemini performs best when context precedes task instructions.
        context_tags = {"project_context", "role"}
        ordered = [s for s in sections if s[0] in context_tags] + [
            s for s in sections if s[0] not in context_tags
        ]
        for _xml_tag, heading, body in ordered:
            clean_body = body.strip()
            if clean_body:
                blocks.append(f"## {heading}\n{clean_body}")
        return "\n\n".join(blocks)

    # UNIVERSAL, GPT, CODING_AGENT -> crisp Markdown hierarchy
    for _xml_tag, heading, body in sections:
        clean_body = body.strip()
        if clean_body:
            blocks.append(f"## {heading}\n{clean_body}")
    return "\n\n".join(blocks)


def build_kickoff_sections(
    *,
    project_name: str,
    normalized: NormalizedInput,
    domain: DomainSpec,
    target_model: TargetModel,
    extra_context: str | None = None,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Construct research-grade kickoff prompt sections and return (sections, techniques_applied)."""
    techniques = [
        "Calibrated Domain Role Framing",
        "Constraint-First Specification",
        "Anti-Hallucination & Assumption Protocol",
        "Phased Deliverable Contract",
        "Verifiable Acceptance Criteria",
        f"Target-Model Alignment ({target_model.value})",
    ]
    if normalized.fillers_removed > 0:
        techniques.insert(0, f"Spoken-Input Denoising ({normalized.fillers_removed} artifacts cleaned)")
    if normalized.detected_corrections:
        techniques.append("Mid-Thought Override Resolution")

    role_body = (
        f"Act as a {domain.expert_role}. "
        "Prioritize architectural clarity, practical simplicity, and verifiable execution over generic boilerplate."
    )
    if target_model == TargetModel.CODING_AGENT:
        role_body += (
            " Operate as an autonomous engineering partner: inspect workspace files before modifying, "
            "make modular changes, and run real verification commands after implementation."
        )

    context_lines = [
        f"- **Project Name:** {project_name}",
        f"- **Domain:** {domain.label}",
        f"- **Primary User / Audience:** {normalized.detected_audience or 'Not yet specified (propose sensible defaults and confirm)'}",
    ]
    if normalized.extracted_technologies:
        context_lines.append(
            f"- **Mentioned Technologies / Tools:** {', '.join(normalized.extracted_technologies)}"
        )
    else:
        context_lines.append(
            "- **Tech Stack:** Open—recommend the leanest, well-supported stack aligned with the objective."
        )
    if extra_context:
        context_lines.append(f"- **Additional Context:** {extra_context.strip()}")

    objective_lines = [
        f"Bootstrap **{project_name}** based on the following core intent:",
        f"> {normalized.cleaned_text}",
    ]
    if normalized.detected_corrections:
        objective_lines.append("\n**Explicit User Overrides (honor these over earlier remarks):**")
        for corr in normalized.detected_corrections:
            objective_lines.append(f"- {corr}")

    req_lines = [
        "1. **Clarify & Lock the v1 Scope:** Translate the core intent into a crisp, minimal-but-complete MVP specification before writing heavy implementation code.",
        "2. **Design the Core Architecture:** Define components, data models, interfaces, and directory layout with clear separation of concerns.",
        "3. **Implement the Vertical Slice First:** Deliver a working, runnable end-to-end foundation rather than disconnected stubs.",
    ]
    if len(normalized.detected_goals) > 1:
        req_lines.append("4. **Address Every Explicit Goal Identified:**")
        for g in normalized.detected_goals:
            req_lines.append(f"   - {g}")

    constraint_lines = [
        "- **No Silent Assumptions:** If a critical requirement is ambiguous, state your working assumption explicitly and flag it for confirmation.",
        "- **Anti-Hallucination Guardrail:** Never fabricate APIs, library versions, benchmarks, or test outcomes; mark unknowns clearly.",
        "- **Scope Discipline:** Avoid premature over-engineering; every dependency and module must justify its existence.",
    ]
    for c in normalized.extracted_constraints:
        constraint_lines.append(f"- **User Constraint:** {c}")
    if target_model == TargetModel.CODING_AGENT:
        constraint_lines.append(
            "- **Workspace Hygiene:** Keep diffs focused, preserve existing documentation, and leave the repository in a passing state."
        )

    deliverables_lines = [
        "Deliver your response in the following structured order:",
        "1. **Architecture & Plan Summary** (key design decisions, data flow, and file structure).",
        "2. **Step-by-Step Implementation** (clean, runnable code or structured artifacts—no placeholder TODOs).",
        "3. **Quickstart & Usage Instructions** (exact commands to run and inspect the kickoff build).",
        "4. **Recommended Next Iteration** (the single highest-leverage milestone to tackle right after kickoff).",
    ]

    verification_lines = [
        f"- **Primary Check:** {domain.default_verification}",
        "- **Acceptance Criteria:** Every requirement in the MVP scope has a concrete, observable pass/fail check.",
        "- **Self-Audit:** Before finalizing, review your output against all stated constraints and list any remaining gaps or trade-offs.",
    ]

    sections: list[tuple[str, str, str]] = [
        ("role", "Role & Expertise", role_body),
        ("project_context", "Project Context", "\n".join(context_lines)),
        ("objective", "Kickoff Objective", "\n".join(objective_lines)),
        ("requirements", "Execution Requirements", "\n".join(req_lines)),
        ("constraints", "Constraints & Guardrails", "\n".join(constraint_lines)),
        ("output_contract", "Output Contract & Deliverables", "\n".join(deliverables_lines)),
        ("verification", "Verification & Acceptance Criteria", "\n".join(verification_lines)),
    ]

    if normalized.ambiguities:
        q_lines = [
            "Before locking irreversible architectural choices, ask me up to these high-leverage clarifying questions (or proceed with clearly labeled defaults if I ask you to build immediately):"
        ]
        for idx, q in enumerate(normalized.ambiguities, start=1):
            q_lines.append(f"{idx}. {q}")
        sections.append(("clarifying_questions", "High-Leverage Clarifying Questions", "\n".join(q_lines)))

    return sections, techniques


def build_continuation_sections(
    *,
    project: ProjectState,
    normalized: NormalizedInput,
    domain: DomainSpec,
    target_model: TargetModel,
    extra_context: str | None = None,
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Construct delta-aware continuation prompt grounded in persistent ProjectState."""
    intent_title, intent_guidance = INTENT_DIRECTIVES[normalized.continuation_intent]
    techniques = [
        "Episodic Project-State Compression",
        f"Delta-Aware Intent Routing ({intent_title})",
        "Regression Invariant Preservation",
        "Scoped Execution & Verification Contract",
        f"Target-Model Alignment ({target_model.value})",
    ]
    if normalized.fillers_removed > 0:
        techniques.insert(0, f"Spoken-Input Denoising ({normalized.fillers_removed} artifacts cleaned)")
    if normalized.detected_corrections:
        techniques.append("Mid-Project Pivot / Override Handling")

    role_body = (
        f"Continue acting as the {domain.expert_role} leading **{project.name}**. "
        f"Focus mode: **{intent_title}** — {intent_guidance}"
    )

    # Compact episodic memory carryover (avoids context bloat / lost-in-the-middle).
    context_lines = [
        f"- **Project:** {project.name} (Iteration #{len(project.turns) + 1} | Domain: {domain.label})",
        f"- **North-Star Goal:** {project.genesis_goal or 'Carry forward the established project direction.'}",
    ]
    if project.tech_stack:
        context_lines.append(f"- **Active Stack:** {', '.join(project.tech_stack)}")
    if project.architecture_summary:
        context_lines.append(f"- **Current Architecture:** {project.architecture_summary}")
    if project.completed_milestones:
        recent_milestones = project.completed_milestones[-4:]
        context_lines.append("- **Established / Completed Work:**")
        for m in recent_milestones:
            context_lines.append(f"  - {m}")
    if project.active_focus:
        context_lines.append(f"- **Previous Focus:** {project.active_focus}")
    if extra_context:
        context_lines.append(f"- **Latest Workspace / User Context:** {extra_context.strip()}")

    objective_lines = [
        f"Execute the next project iteration (**{intent_title}**) based on my latest thoughts:",
        f"> {normalized.cleaned_text}",
    ]
    if normalized.detected_corrections:
        objective_lines.append("\n**Explicit Pivots / Overrides (supersede conflicting prior choices):**")
        for corr in normalized.detected_corrections:
            objective_lines.append(f"- {corr}")

    invariant_lines = [
        "- **Preserve Working Functionality:** Do not break or silently remove existing capabilities unless explicitly overridden above.",
        "- **Anti-Hallucination & Grounding:** Base all edits on verified current state; if any file, schema, or behavior is unclear, state assumptions or ask before guessing.",
    ]
    if project.locked_decisions:
        invariant_lines.append("- **Locked Project Decisions (maintain consistency unless explicitly pivoted):**")
        for dec in project.locked_decisions[-6:]:
            invariant_lines.append(f"  - {dec}")
    for c in (project.constraints + normalized.extracted_constraints)[-5:]:
        invariant_lines.append(f"- **Constraint:** {c}")

    plan_lines = [
        f"1. **Delta Analysis ({intent_title}):** Identify exactly what changes vs. what stays untouched.",
        "2. **Targeted Implementation:** Apply clean, modular updates strictly scoped to this iteration.",
        "3. **State Update Summary:** List any new architectural decisions, changed interfaces, or newly completed milestones.",
    ]
    if target_model == TargetModel.CODING_AGENT:
        plan_lines.insert(
            0,
            "0. **Inspect Current Codebase First:** Read the relevant files and git status before editing so changes integrate seamlessly.",
        )

    output_lines = [
        "Structure your response cleanly as:",
        "1. **Change Summary & Impacted Components** (what changes and why).",
        "2. **Implementation / Exact Edits** (complete, copy-ready changes without hand-waving).",
        "3. **Verification Results & Next Step** (checks to run now + the best logical follow-up step).",
    ]

    verification_lines = [
        f"- **Iteration Verification:** {domain.default_verification}",
        "- **Regression Check:** Confirm previously completed milestones still pass after this change.",
        "- **Open Risks:** Explicitly call out any edge cases, breaking changes, or follow-up questions.",
    ]

    sections: list[tuple[str, str, str]] = [
        ("role", "Role & Iteration Mode", role_body),
        ("project_context", "Persistent Project Context", "\n".join(context_lines)),
        ("objective", "Current Iteration Objective (Delta)", "\n".join(objective_lines)),
        ("invariants", "Invariants, Locked Decisions & Guardrails", "\n".join(invariant_lines)),
        ("execution_plan", "Execution Plan", "\n".join(plan_lines)),
        ("output_contract", "Output Contract", "\n".join(output_lines)),
        ("verification", "Verification & Regression Checks", "\n".join(verification_lines)),
    ]
    return sections, techniques
