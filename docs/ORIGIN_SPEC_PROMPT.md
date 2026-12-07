# Origin Prompt Revision — Prompt Engineering Critique & Upgrade

Before building **PromptArchitect**, we applied our own research-grade prompt engineering methodology to the original spoken request that initiated this repository.

---

## 1. Original User Request (Raw Spoken Input)

> "I'd like to create a model and put it onto GitHub where it's a prompt engineering model where I can speak or type in what I would like to do into the model and it will produce the best prompt possible to get started on the project. And then after it gets started on the project, I want to be able to use the model to explain my thoughts and then it gives me the best prompt possible so that I can continue building out this project, whatever it may be depending on what I'm asking for. If you think this prompt where I'm speaking to you now needs revision, update this and then start building out the model. Act like you are a top-tier AI researcher who's an expert at prompt engineering when building this model."

### Diagnostic Critique (Why Revision Improves Outcomes)

| Dimension | Issue in Raw Input | Engineering Fix |
|---|---|---|
| **Scope Ambiguity ("create a model")** | Could mean only weights/LoRA, only a system prompt, or a full runnable system. | Specify a **two-layer deliverable**: (1) an immediately runnable stateful prompt-compilation engine + Voice/Text Studio + CLI, and (2) a reproducible SFT/DPO LoRA fine-tuning & Ollama recipe. |
| **Statefulness Definition** | "Continue building out this project" implies memory across sessions, but does not define *what* must persist or how contradictions are handled. | Define an explicit **Project Memory Schema** (genesis spec, locked decisions, completed milestones, turn history) with delta-aware continuation synthesis and invariant preservation. |
| **Voice Input Handling** | Spoken brain-dumps contain fillers, false starts, and mid-sentence pivots ("actually wait..."). | Specify a dedicated **Speech Artifact Normalizer** + browser-native Web Speech API capture + optional Whisper audio transcription endpoint. |
| **Quality Measurability ("best prompt possible")** | Subjective without an evaluation rubric. | Define an **8-dimension quantitative rubric** (0–100) with an automated Generate -> Critique -> Refine loop and benchmark harness. |
| **Target Model Adaptation** | Optimal prompts differ across Claude (XML structure), GPT (Markdown + explicit contracts), Gemini (context-first + grounding), and Coding Agents (file/test-driven contracts). | Require explicit **target-model adapters** rather than one-size-fits-all templates. |
| **Offline & Testability Guardrails** | Pure API wrappers break when keys are absent and cannot be deterministically tested in CI. | Require a **deterministic local compiler backend** alongside pluggable OpenAI, Anthropic, Gemini, and Ollama providers. |

---

## 2. Revised Research-Grade Specification Prompt

```xml
<role>
You are a Principal AI Researcher and Systems Architect specializing in prompt optimization,
controllable LLM interfaces, and developer tooling.
</role>

<objective>
Design, implement, verify, and publish to GitHub (`BlingDavid/PromptEngineeringModel`) an
end-to-end stateful Prompt Engineering Model and Studio called **PromptArchitect**.

The system must support two core lifecycle phases from either spoken or typed natural-language input:
1. **Project Kickoff (Genesis Mode):** Transform rough ideas into an optimal, target-model-adapted
   bootstrap prompt and initialize persistent project memory.
2. **Iterative Continuation (Evolution Mode):** Transform mid-project brain-dumps, bugs, pivots,
   or feature ideas into a delta-aware continuation prompt grounded in locked architectural
   decisions, completed milestones, and regression invariants—while automatically updating project memory.
</objective>

<architecture_requirements>
1. **Speech & Input Normalization Layer:** Clean spoken fillers, detect self-corrections/overrides,
   classify domain and continuation intent, and preserve implicit constraints.
2. **Stateful Prompt Compilation Engine:**
   - Support target-model adapters: `universal`, `claude`, `gpt`, `gemini`, and `coding_agent`.
   - Implement an 8-dimension quantitative prompt quality evaluator (0-100) and a Generate -> Critique -> Refine loop.
   - Support pluggable inference backends: deterministic local compiler (zero-key offline baseline),
     Ollama (local LLMs), OpenAI-compatible APIs, Anthropic Messages API, and Google Gemini API.
3. **Persistent Project Memory:** SQLite-backed store tracking project metadata, genesis specs,
   locked decisions, open questions, milestones, and full versioned prompt history.
4. **Voice + Text Studio UI & CLI:**
   - Clean, editorial, high-craft web studio with Web Speech API live dictation, optional Whisper
     audio upload, live Project Memory inspector/editor, compiled prompt canvas, diff/cleanup view,
     and 8-dimension scorecard.
   - Developer CLI (`kickoff`, `continue`, `inspect`, `evaluate`, `serve`).
5. **Custom Model Training & Evaluation Suite:**
   - Synthetic SFT + DPO dataset generator covering Kickoff and Multi-Turn Continuation (including noisy speech).
   - QLoRA/LoRA fine-tuning recipe (TRL + PEFT) with YAML config and Ollama `Modelfile`.
   - Automated benchmark evaluating raw user inputs vs. compiled prompts across all 8 rubric dimensions.
</architecture_requirements>

<constraints>
- Core runtime (API, CLI, Web UI, Local Engine, Evaluator, SQLite memory) must run cleanly with
  minimal standard dependencies and zero mandatory cloud API keys.
- All code must be modular, type-checked with Pydantic models, and covered by automated unit and API tests.
- Follow GitHub best practices: commit cleanly to a feature branch and open a reviewable Pull Request.
</constraints>

<verification_criteria>
- Automated test suite passes 100% (input processing, kickoff/continuation state transitions,
  rubric scoring, REST API endpoints, and dataset/benchmark pipeline).
- Benchmark demonstrates measurable, consistent quality score lift from raw spoken/typed inputs
  to compiled kickoff and continuation prompts across domains.
- Studio UI starts cleanly via FastAPI/Uvicorn and handles live Kickoff -> Continue -> Refine flows.
</verification_criteria>
```
