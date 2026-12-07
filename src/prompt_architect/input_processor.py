"""Speech-artifact denoising, domain detection, constraint extraction, and intent analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .models import ContinuationIntent, InputModality, NormalizedInput


@dataclass(frozen=True)
class DomainSpec:
    key: str
    label: str
    keywords: tuple[str, ...]
    expert_role: str
    default_verification: str


DOMAIN_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec(
        key="ai_ml",
        label="AI / Machine Learning",
        keywords=(
            "model", "llm", "fine-tune", "finetune", "lora", "qlora", "dataset",
            "embedding", "rag", "agent", "prompt", "transformer", "pytorch",
            "tensorflow", "whisper", "neural", "classifier", "eval", "benchmark",
            "inference", "ollama", "huggingface", "openai", "anthropic", "gemini",
        ),
        expert_role="Principal AI Research Engineer and ML Systems Architect",
        default_verification=(
            "Define quantitative evaluation metrics, benchmark against a baseline, "
            "and verify reproducibility with deterministic test cases."
        ),
    ),
    DomainSpec(
        key="web_app",
        label="Web Application",
        keywords=(
            "website", "web app", "webapp", "frontend", "react", "next.js", "nextjs",
            "vue", "svelte", "html", "css", "dashboard", "landing page", "saas",
            "browser", "ui", "ux", "responsive", "fastapi", "flask", "django", "express",
        ),
        expert_role="Staff Full-Stack Engineer and Product Interface Designer",
        default_verification=(
            "Verify responsive rendering across desktop and mobile viewports, "
            "end-to-end user flows, API error states, and zero console errors."
        ),
    ),
    DomainSpec(
        key="mobile_app",
        label="Mobile Application",
        keywords=(
            "ios", "android", "mobile app", "swift", "swiftui", "kotlin", "flutter",
            "react native", "expo", "app store", "play store", "offline sync",
        ),
        expert_role="Principal Mobile Systems Architect (iOS & Android)",
        default_verification=(
            "Verify navigation flows, offline/network transitions, state persistence, "
            "and device performance on target mobile runtimes."
        ),
    ),
    DomainSpec(
        key="backend_api",
        label="Backend & Distributed Systems",
        keywords=(
            "api", "microservice", "database", "postgres", "postgresql", "sqlite",
            "redis", "kafka", "queue", "webhook", "auth", "oauth", "jwt", "graphql",
            "rest", "grpc", "server", "docker", "kubernetes", "scalable",
        ),
        expert_role="Principal Backend & Distributed Systems Engineer",
        default_verification=(
            "Run automated integration and unit tests covering happy paths, malformed inputs, "
            "auth boundaries, idempotency, and persistence durability."
        ),
    ),
    DomainSpec(
        key="cli_devtool",
        label="CLI & Developer Tooling",
        keywords=(
            "cli", "command line", "terminal", "sdk", "library", "package", "plugin",
            "linter", "compiler", "parser", "git", "github action", "ci/cd", "script",
        ),
        expert_role="Staff Developer Tools & Systems Engineer",
        default_verification=(
            "Verify CLI flags, exit codes, stdout/stderr formatting, edge-case inputs, "
            "and clean installation in an isolated environment."
        ),
    ),
    DomainSpec(
        key="data_analytics",
        label="Data Engineering & Analytics",
        keywords=(
            "pipeline", "etl", "analytics", "sql", "warehouse", "spark", "dbt",
            "pandas", "polars", "visualization", "chart", "metrics", "csv", "parquet",
        ),
        expert_role="Principal Data Systems & Analytics Engineer",
        default_verification=(
            "Validate schema invariants, row-count reconciliation, null/duplicate handling, "
            "and reproducible transformation outputs."
        ),
    ),
    DomainSpec(
        key="research_writing",
        label="Research, Strategy & Writing",
        keywords=(
            "paper", "essay", "article", "book", "blog", "research", "whitepaper",
            "report", "proposal", "pitch", "curriculum", "course", "documentation",
            "copywriting", "marketing", "strategy", "business plan",
        ),
        expert_role="Senior Research Strategist and Editorial Lead",
        default_verification=(
            "Verify logical coherence, factual grounding (clearly separating verified facts from "
            "assumptions), audience alignment, and scannable structure."
        ),
    ),
    DomainSpec(
        key="automation",
        label="Automation & Productivity",
        keywords=(
            "automate", "automation", "workflow", "bot", "cron", "schedule", "scrape",
            "email", "slack", "notion", "calendar", "zapier", "trigger", "sync",
        ),
        expert_role="Principal Automation & Workflow Systems Engineer",
        default_verification=(
            "Verify dry-run mode, failure retry/idempotency behavior, rate limits, "
            "and structured execution logs."
        ),
    ),
)

DEFAULT_DOMAIN = DomainSpec(
    key="software_engineering",
    label="Software Engineering",
    keywords=(),
    expert_role="Principal Software Architect and Systems Engineer",
    default_verification=(
        "Verify core behavior with automated tests covering primary use cases, "
        "boundary conditions, and clean error handling."
    ),
)

# Common spoken filler phrases (only stripped when standalone / conversational noise).
_FILLER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:um+|uh+|uhh+|erm+|hmm+|ah+)\b[,.\s]*", re.IGNORECASE),
    re.compile(r"\b(?:you know|i mean|sort of|kind of|basically|literally|honestly)\b,?\s*", re.IGNORECASE),
    re.compile(r"(?:^|(?<=[.!?]\s))(?:so+|okay|alright|well|like),?\s+", re.IGNORECASE),
    re.compile(r",\s*like,\s*", re.IGNORECASE),
)

# Phrases indicating the speaker corrected or changed direction mid-thought.
_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:actually|wait|scratch that|never\s*mind|instead|on second thought|let's change that to|make that)\b[^.!?\n]*",
        re.IGNORECASE,
    ),
)

_TECH_CATALOG: dict[str, tuple[str, ...]] = {
    "Python": ("python", "fastapi", "flask", "django", "pydantic", "pytest"),
    "TypeScript": ("typescript", "ts"),
    "JavaScript": ("javascript", "node", "nodejs", "node.js", "express"),
    "React": ("react", "next.js", "nextjs"),
    "FastAPI": ("fastapi",),
    "SQLite": ("sqlite",),
    "PostgreSQL": ("postgres", "postgresql"),
    "Redis": ("redis",),
    "Docker": ("docker", "container"),
    "PyTorch": ("pytorch", "torch"),
    "HuggingFace": ("huggingface", "transformers", "peft", "trl", "lora", "qlora"),
    "Ollama": ("ollama",),
    "Whisper": ("whisper", "speech-to-text", "voice"),
    "Web Speech API": ("web speech", "browser voice", "speak"),
    "GitHub": ("github", "git", "pull request", "actions"),
    "Swift/iOS": ("swift", "swiftui", "ios"),
    "Flutter": ("flutter",),
    "Go": ("golang", " go "),
    "Rust": ("rust", "cargo"),
    "TailwindCSS": ("tailwind", "tailwindcss"),
}

_CONSTRAINT_MARKERS = re.compile(
    r"\b(must|should not|shouldn't|don't|do not|never|avoid|without|only|no\s+\w+|"
    r"offline|local|privacy|private|fast|lightweight|simple|minimal|budget|free|"
    r"production[- ]ready|accessible|responsive|open[- ]source|secure)\b",
    re.IGNORECASE,
)

_INTENT_SIGNALS: tuple[tuple[ContinuationIntent, tuple[str, ...]], ...] = (
    (
        ContinuationIntent.BUG_FIX,
        ("bug", "fix", "error", "broken", "crash", "failing", "doesn't work", "not working", "exception", "issue", "stuck"),
    ),
    (
        ContinuationIntent.PIVOT,
        ("pivot", "scratch that", "change direction", "instead of", "replace", "switch from", "rethink", "actually let's"),
    ),
    (
        ContinuationIntent.REFACTOR,
        ("refactor", "clean up", "cleanup", "restructure", "modular", "simplify", "optimize", "performance", "speed up"),
    ),
    (
        ContinuationIntent.POLISH_UX,
        ("ui", "ux", "design", "style", "layout", "look better", "polish", "animation", "mobile", "responsive", "theme", "visual"),
    ),
    (
        ContinuationIntent.TESTING_VERIFICATION,
        ("test", "tests", "eval", "evaluate", "benchmark", "verify", "coverage", "qa", "edge case"),
    ),
    (
        ContinuationIntent.DEPLOYMENT,
        ("deploy", "publish", "ship", "release", "github", "docker", "ci/cd", "production", "host", "domain"),
    ),
    (
        ContinuationIntent.FEATURE_EXPANSION,
        ("add", "also want", "new feature", "support", "integrate", "build out", "expand", "include", "ability to", "let users"),
    ),
)


class InputProcessor:
    """Transforms messy spoken or typed thoughts into structured signal for prompt compilation."""

    def process(self, raw_text: str, modality: InputModality = InputModality.TEXT) -> NormalizedInput:
        text = raw_text.strip()
        cleaned, fillers_removed = self._clean_speech_artifacts(text)
        domain = self.detect_domain(cleaned)
        intent = self.detect_continuation_intent(cleaned)
        technologies = self._extract_technologies(cleaned)
        constraints = self._extract_constraints(cleaned)
        corrections = self._extract_corrections(text)
        goals = self._extract_goals(cleaned)
        audience = self._extract_audience(cleaned)
        ambiguities = self._identify_ambiguities(cleaned, technologies, constraints, audience)

        return NormalizedInput(
            raw_text=text,
            cleaned_text=cleaned,
            modality=modality,
            fillers_removed=fillers_removed,
            detected_domain=domain.key,
            domain_label=domain.label,
            continuation_intent=intent,
            extracted_technologies=technologies,
            extracted_constraints=constraints,
            detected_corrections=corrections,
            detected_goals=goals,
            detected_audience=audience,
            ambiguities=ambiguities,
        )

    def get_domain_spec(self, domain_key: str) -> DomainSpec:
        for spec in DOMAIN_SPECS:
            if spec.key == domain_key:
                return spec
        return DEFAULT_DOMAIN

    def _clean_speech_artifacts(self, text: str) -> tuple[str, int]:
        cleaned = re.sub(r"\s+", " ", text).strip()
        removed = 0
        for pattern in _FILLER_PATTERNS:
            cleaned, count = pattern.subn(" ", cleaned)
            removed += count

        # Collapse accidental repeated words common in speech ("I want to to build")
        dedup_pattern = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE)
        cleaned, dup_count = dedup_pattern.subn(r"\1", cleaned)
        removed += dup_count

        cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        if cleaned:
            cleaned = cleaned[0].upper() + cleaned[1:]
        return cleaned or text, removed

    def detect_domain(self, text: str) -> DomainSpec:
        lowered = text.lower()
        best_spec = DEFAULT_DOMAIN
        best_score = 0
        for spec in DOMAIN_SPECS:
            score = sum(
                1
                for kw in spec.keywords
                if re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", lowered)
            )
            if score > best_score:
                best_score = score
                best_spec = spec
        return best_spec

    def detect_continuation_intent(self, text: str) -> ContinuationIntent:
        lowered = text.lower()
        for intent, signals in _INTENT_SIGNALS:
            if any(
                re.search(rf"(?<![a-z0-9]){re.escape(sig)}(?![a-z0-9])", lowered)
                for sig in signals
            ):
                return intent
        return ContinuationIntent.NEXT_STEP

    def _extract_technologies(self, text: str) -> list[str]:
        lowered = f" {text.lower()} "
        found: list[str] = []
        for label, aliases in _TECH_CATALOG.items():
            if any(
                (f" {alias} " in lowered if alias.strip() != alias else re.search(rf"\b{re.escape(alias)}\b", lowered))
                for alias in aliases
            ):
                found.append(label)
        return found

    def _extract_constraints(self, text: str) -> list[str]:
        clauses = re.split(r"(?<=[.!?])\s+|;\s*", text)
        constraints: list[str] = []
        for clause in clauses:
            c = clause.strip()
            if len(c) < 8:
                continue
            if _CONSTRAINT_MARKERS.search(c):
                constraints.append(c)
        return constraints[:6]

    def _extract_corrections(self, text: str) -> list[str]:
        corrections: list[str] = []
        for pattern in _CORRECTION_PATTERNS:
            for match in pattern.finditer(text):
                snippet = match.group(0).strip(" ,.")
                if len(snippet) > 6 and snippet not in corrections:
                    corrections.append(snippet)
        return corrections[:4]

    def _extract_goals(self, text: str) -> list[str]:
        clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\band then\b", text, flags=re.IGNORECASE) if c.strip()]
        goals: list[str] = []
        for clause in clauses:
            if len(clause) >= 10:
                goals.append(clause)
        return goals[:5] if goals else [text]

    def _extract_audience(self, text: str) -> str | None:
        match = re.search(
            r"\bfor\s+(developers|engineers|students|founders|teams|beginners|designers|researchers|customers|myself|personal use|small businesses|creators|users)\b",
            text,
            re.IGNORECASE,
        )
        return match.group(1).lower() if match else None

    def _identify_ambiguities(
        self,
        text: str,
        technologies: list[str],
        constraints: list[str],
        audience: str | None,
    ) -> list[str]:
        questions: list[str] = []
        word_count = len(text.split())
        if not technologies and word_count < 45:
            questions.append(
                "Do you have a preferred tech stack, language, or runtime environment, or should I recommend the simplest production-ready stack?"
            )
        if not audience:
            questions.append(
                "Who is the primary user of this project (just yourself, a technical team, or end customers)?"
            )
        if not constraints:
            questions.append(
                "Are there any hard constraints around deployment (local vs. cloud), cost/API keys, latency, or privacy?"
            )
        if not re.search(r"\b(mvp|prototype|production|v1|milestone|first step)\b", text, re.IGNORECASE):
            questions.append(
                "What does a successful Version 1 milestone look like so we keep scope sharp?"
            )
        return questions[:3]
