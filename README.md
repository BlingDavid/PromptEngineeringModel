# PromptArchitect (`PromptEngineeringModel`)

**PromptArchitect** is a stateful, voice-and-text **Prompt Engineering Model, Studio, and Fine-Tuning Suite** designed around prompt engineering research principles.

Speak or type what you want to build—even as a messy stream of consciousness—and PromptArchitect compiles the highest-leverage **Kickoff Prompt** to start your project cleanly. As you build, return to speak or type your raw thoughts, bugs, pivots, or new ideas: PromptArchitect maintains **persistent Project Memory** (north-star goal, stack, locked decisions, completed milestones) and synthesizes a **delta-aware Continuation Prompt** that moves your project forward without losing context or breaking invariants.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Voice / Text Input<br/>(Web Speech API, Whisper, CLI)"] --> B["Speech & Signal Normalizer<br/>(Filler Cleanup, Overrides, Domain, Intent)"]
    B --> C["Stateful Prompt Compiler<br/>(Kickoff vs. Continuation)"]
    D["SQLite Project Memory<br/>(Goal, Stack, Locked Decisions, Turns)"] <--> C
    C --> E["Target-Model Adapters<br/>(Claude XML, GPT, Gemini, Coding Agent, Universal)"]
    E --> F["8-Dimension Rubric Evaluator<br/>& Self-Refine Loop"]
    F --> G["Optimal Compiled Prompt<br/>+ Memory Update + Clarifying Questions"]
```

### Core Capabilities
- **Two-Phase Stateful Lifecycle:**
  1. **Kickoff (Genesis Mode):** Transforms a rough spoken/typed idea into a production-ready kickoff specification with calibrated domain role, architecture plan, constraints, anti-hallucination guardrails, deliverables, acceptance criteria, and high-leverage clarifying questions.
  2. **Continuation (Evolution Mode):** Compresses persistent Project Memory into a compact context block, classifies your intent (`feature_expansion`, `bug_fix`, `refactor`, `pivot`, `polish_ux`, `testing_verification`, `deployment`, `next_step`), honors explicit mid-thought overrides (*"actually wait..."*), and generates a regression-safe continuation prompt.
- **Voice-First + Text Studio UI:** Browser-native live dictation (Web Speech API), optional audio upload (`POST /api/transcribe` via Whisper API or `faster-whisper`), editable Project Memory rail, interactive steering/refinement bar, and live 8-dimension quality scorecard.
- **Target-Model Alignment:** Automatically adapts prompt syntax and structure for `claude` (semantic XML tags), `gpt` (Markdown execution contracts), `gemini` (context-first grounding), `coding_agent` (repo/file-scope & test commands), and `universal` Markdown.
- **Pluggable Inference Engines:** Works out-of-the-box with **zero API keys** via the deterministic Local Engine (`local_heuristic`), or connects natively to **Ollama**, **OpenAI / OpenAI-compatible servers (vLLM, LM Studio, OpenRouter)**, **Anthropic**, or **Google Gemini**.
- **Custom Model Training & Evaluation Suite:** Includes synthetic **SFT + DPO dataset generation**, a **QLoRA / LoRA fine-tuning recipe** (`peft` + `trl`), a ready-to-run **Ollama `Modelfile`**, and an **automated 8-dimension benchmark**.

---

## Quickstart

### 1. Install
```bash
git clone https://github.com/BlingDavid/PromptEngineeringModel.git
cd PromptEngineeringModel
pip install -e .
```
*(No cloud API keys are required to run the Studio, CLI, Local Engine, or tests.)*

### 2. Launch the Voice + Text Studio
```bash
prompt-architect serve --port 8000
```
Open `http://127.0.0.1:8000` in your browser to speak or type your ideas, inspect/edit persistent Project Memory, and copy compiled prompts.

### 3. Use the CLI
```bash
# Phase 1: Start a new project from a rough spoken/typed idea
prompt-architect kickoff "Um I want to build an offline personal finance tracker in Python and SQLite" --target claude

# Phase 2: Continue building using the returned Project ID
prompt-architect continue proj_xxxxxxxx "Now I'm hitting a bug with recurring expenses and want to add CSV export" --target coding_agent

# Inspect persistent Project Memory
prompt-architect inspect proj_xxxxxxxx

# Evaluate any prompt against the 8-dimension rubric
prompt-architect evaluate "Write me an app"
```

---

## Running as a Local Specialist LLM (Ollama)

Build and run a local `prompt-architect` specialist model in Ollama immediately:
```bash
ollama create prompt-architect -f training/Modelfile
```
Then select **Ollama (`prompt-architect`)** in the Studio UI or pass `--backend ollama` in the CLI.

### Optional Cloud LLM Providers
Set any environment variable to enable neural synthesis with external APIs (zero extra SDKs needed):
- **OpenAI / OpenAI-compatible:** `OPENAI_API_KEY` (and optional `OPENAI_BASE_URL`, `OPENAI_MODEL`)
- **Anthropic:** `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`)
- **Google Gemini:** `GEMINI_API_KEY` (optional `GEMINI_MODEL`)
- **Whisper Audio Upload:** `OPENAI_API_KEY` or `WHISPER_API_URL`, or install `faster-whisper` locally.

---

## Fine-Tuning Your Own Specialist Model (QLoRA SFT + DPO)

```bash
# 1. Generate SFT & DPO preference datasets (Kickoff + Multi-Turn Continuation)
python3 training/generate_dataset.py

# 2. Verify config and dataset formatting (works on CPU)
python3 training/train_lora.py --stage sft --dry-run
python3 training/train_lora.py --stage dpo --dry-run

# 3. Run QLoRA fine-tuning on a GPU machine
pip install -e ".[train]"
python3 training/train_lora.py --config training/configs/qlora_8b.yaml --stage sft
python3 training/train_lora.py --config training/configs/qlora_8b.yaml --stage dpo
```

---

## Benchmark Results (8-Dimension Prompt Quality Rubric)

Evaluated across 17 realistic spoken-input Kickoff and Multi-Turn Continuation scenarios across 8 domains (`python3 training/evaluate.py`):

| Metric | Raw Spoken / Typed Input | PromptArchitect Compiled | Delta |
|---|---:|---:|---:|
| **Average Rubric Score (0–100)** | 13.09 | **100.00** | **+86.91 pts** |

Full per-case benchmark outputs are saved in [`training/data/benchmark_report.json`](training/data/benchmark_report.json).

---

## Research Documentation & Tests

- [`docs/ORIGIN_SPEC_PROMPT.md`](docs/ORIGIN_SPEC_PROMPT.md) — Diagnostic critique and research-grade revision of the original prompt that created this project.
- [`docs/RESEARCH_METHODOLOGY.md`](docs/RESEARCH_METHODOLOGY.md) — Prompt engineering principles, episodic state compression, and the 8-dimension evaluation rubric.

Run the full automated test suite:
```bash
python3 -m unittest discover -s tests -v
```