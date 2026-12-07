# Research Methodology — PromptArchitect

**PromptArchitect** treats prompt engineering not as ad-hoc phrasing, but as a **stateful compilation problem**: mapping high-entropy, underspecified human intent (especially spoken stream-of-consciousness) into low-entropy, verifiable, target-model-aligned execution specifications.

---

## 1. Core Principles from Prompt Engineering Literature

1. **Constraint-First Specification:** LLMs fail most frequently from *under-constrained degrees of freedom*, not lack of capability. Explicit non-goals, boundaries, and invariants dramatically reduce drift and hallucination.
2. **Context Compression & Anti-Decay (Mitigating "Lost in the Middle"):** Naively pasting full chat transcripts degrades attention on instructions. PromptArchitect maintains a structured **Episodic Project State** (genesis goal, locked decisions, completed milestones, active focus) and injects only high-signal, bounded state carryover into continuation prompts.
3. **Target-Model Structural Alignment:**
   - **Claude (`claude`):** Excels with semantic XML tags (`<role>`, `<project_context>`, `<objective>`, `<requirements>`, `<constraints>`, `<output_contract>`, `<verification>`), which cleanly separate instructions from data.
   - **GPT (`gpt`):** Excels with crisp Markdown hierarchy, numbered execution contracts, and explicit deliverable checklists.
   - **Gemini (`gemini`):** Excels with context-first ordering, explicit grounding directives, and direct step-by-step verification protocols.
   - **Coding Agents (`coding_agent`):** Require repository/file-scope framing, regression invariants, concrete test/build commands, and minimal-diff discipline.
4. **Spoken-Thought Denoising & Self-Correction Resolution:** Spoken input has fundamentally different structure from written prose—fillers (*"um", "like", "you know"*), false starts, and late overrides (*"actually scratch that, let's use SQLite instead"*). Cleaning noise while preserving emphatic priorities and explicit overrides prevents downstream models from executing superseded ideas.
5. **Generate -> Critique -> Refine (Self-Refinement):** Inspired by *Self-Refine* (Madaan et al., 2023) and constitutional rubric evaluation, every synthesized prompt is scored across 8 orthogonal dimensions. If any dimension falls below threshold, a targeted refinement pass patches the exact deficit.

---

## 2. The 8-Dimension Prompt Quality Rubric

Every prompt is evaluated on a weighted 0–100 scale across 8 dimensions (each scored 0–12.5):

1. **Goal Clarity & Specificity:** Is there an unambiguous, actionable primary objective?
2. **Context & State Grounding:** Does the prompt anchor the model in the domain, audience, or prior project state?
3. **Constraint & Boundary Precision:** Are explicit guardrails, scope boundaries, and invariants specified?
4. **Structural Hygiene & Scannability:** Are sections cleanly delimited (XML tags or Markdown headings) so instructions and data never bleed together?
5. **Output Contract & Deliverables:** Are exact expected artifacts, formats, or next-step outputs defined?
6. **Verification & Acceptance Criteria:** Does the prompt define how success will be verified (tests, rubric, definition of done)?
7. **Ambiguity & Anti-Hallucination Guardrails:** Does the prompt instruct the model how to handle missing facts (e.g., ask clarifying questions or state assumptions explicitly)?
8. **Target-Model Alignment:** Does the formatting match the target model's inductive biases (XML for Claude, Markdown contract for GPT, context-first for Gemini, repo/test framing for Coding Agents)?

---

## 3. Fine-Tuning Pipeline (SFT + DPO)

To train a dedicated specialist model (e.g., `PromptArchitect-8B` based on Llama-3.1-8B-Instruct or Qwen2.5-7B-Instruct):

- **Stage 1 — Supervised Fine-Tuning (SFT):** Train on `(mode, target_model, project_state, raw_user_input) -> (structured_prompt + state_delta + clarifying_questions)` examples generated in `training/generate_dataset.py`.
- **Stage 2 — Direct Preference Optimization (DPO):** Train on preference pairs `(chosen, rejected)` where `chosen` prompts score >= 90 on the 8-dimension rubric (concise, stateful, delta-aware, constraint-rich) and `rejected` prompts exhibit common failure modes (bloated generic roleplay, ignored project state, missing acceptance criteria, hallucinated requirements).
- **Stage 3 — Local Serving:** Export LoRA-merged GGUF weights or deploy directly with `training/Modelfile` in Ollama, then select `ollama` as the backend in PromptArchitect Studio or CLI.
