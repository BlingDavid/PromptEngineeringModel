/* PromptArchitect Studio Frontend — Stateful Voice + Text Client */

const state = {
  projects: [],
  activeProject: null,
  activeTurn: null,
  lastCompilation: null,
  mode: "kickoff",
  modality: "text",
  recognition: null,
  isRecording: false,
};

const EXAMPLES = {
  kickoff:
    "Um, I'd like to build a personal habit and study tracker web app for students using Python and FastAPI, actually wait, let's keep it completely local with SQLite so there are no cloud fees, and it should have a clean calendar streak view and export to CSV.",
  ml:
    "I want to train a lightweight specialized prompt engineering model using QLoRA on Llama 3.1 8B that turns messy spoken thoughts into structured prompts, with an automated benchmark rubric and an Ollama Modelfile so I can run it locally.",
  continue:
    "So I got the core project started, now I'm running into an issue where saving updated project memory sometimes duplicates constraints, and I also want to add a one-click markdown export plus a dark-free warm editorial print stylesheet.",
};

const els = {
  projectList: document.getElementById("project-list"),
  projectCountLabel: document.getElementById("project-count-label"),
  newProjectBtn: document.getElementById("new-project-btn"),
  memoryPanel: document.getElementById("memory-panel"),
  memoryGoal: document.getElementById("memory-goal"),
  memoryStack: document.getElementById("memory-stack"),
  memoryDecisions: document.getElementById("memory-decisions"),
  memoryMilestones: document.getElementById("memory-milestones"),
  saveMemoryBtn: document.getElementById("save-memory-btn"),
  deleteProjectBtn: document.getElementById("delete-project-btn"),

  modeKickoffBtn: document.getElementById("mode-kickoff-btn"),
  modeContinueBtn: document.getElementById("mode-continue-btn"),
  targetModelSelect: document.getElementById("target-model-select"),
  backendSelect: document.getElementById("backend-select"),

  composerHeading: document.getElementById("composer-heading"),
  composerSubtitle: document.getElementById("composer-subtitle"),
  activeProjectIndicator: document.getElementById("active-project-indicator"),
  kickoffNameRow: document.getElementById("kickoff-name-row"),
  projectNameInput: document.getElementById("project-name-input"),
  thoughtInput: document.getElementById("thought-input"),
  interimTranscript: document.getElementById("interim-transcript"),
  voiceBtn: document.getElementById("voice-btn"),
  voiceBtnLabel: document.getElementById("voice-btn-label"),
  audioUploadInput: document.getElementById("audio-upload-input"),
  toggleExtraContextBtn: document.getElementById("toggle-extra-context-btn"),
  extraContextWrap: document.getElementById("extra-context-wrap"),
  extraContextInput: document.getElementById("extra-context-input"),
  compileBtn: document.getElementById("compile-btn"),

  outputSheet: document.getElementById("output-sheet"),
  outputTurnBadge: document.getElementById("output-turn-badge"),
  outputLiftBadge: document.getElementById("output-lift-badge"),
  outputMetaLine: document.getElementById("output-meta-line"),
  copyPromptBtn: document.getElementById("copy-prompt-btn"),
  downloadPromptBtn: document.getElementById("download-prompt-btn"),
  techniquesRow: document.getElementById("techniques-row"),
  compiledPromptOutput: document.getElementById("compiled-prompt-output"),
  clarifyingBox: document.getElementById("clarifying-box"),
  clarifyingList: document.getElementById("clarifying-list"),
  refineInput: document.getElementById("refine-input"),
  refineBtn: document.getElementById("refine-btn"),

  signalRaw: document.getElementById("signal-raw"),
  signalCleaned: document.getElementById("signal-cleaned"),
  signalMetadata: document.getElementById("signal-metadata"),
  historyList: document.getElementById("history-list"),

  rubricEmpty: document.getElementById("rubric-empty"),
  rubricContent: document.getElementById("rubric-content"),
  scoreTotal: document.getElementById("score-total"),
  scoreGrade: document.getElementById("score-grade"),
  rawScoreVal: document.getElementById("raw-score-val"),
  compiledScoreVal: document.getElementById("compiled-score-val"),
  rubricDimensions: document.getElementById("rubric-dimensions"),
  toast: document.getElementById("toast"),
};

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => els.toast.classList.add("hidden"), 2800);
}

async function apiFetch(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-json error
    }
    throw new Error(detail);
  }
  return res.json();
}

function setMode(mode) {
  state.mode = mode;
  const isKickoff = mode === "kickoff";
  els.modeKickoffBtn.classList.toggle("active", isKickoff);
  els.modeKickoffBtn.setAttribute("aria-selected", String(isKickoff));
  els.modeContinueBtn.classList.toggle("active", !isKickoff);
  els.modeContinueBtn.setAttribute("aria-selected", String(!isKickoff));

  els.kickoffNameRow.classList.toggle("hidden", !isKickoff);

  if (isKickoff) {
    els.composerHeading.textContent = "Speak or Type Your Project Idea";
    els.composerSubtitle.textContent =
      "Talk naturally—even with rough thoughts or mid-sentence changes. PromptArchitect cleans speech artifacts and compiles an optimal kickoff specification.";
    els.compileBtn.textContent = "Compile Kickoff Prompt";
    els.activeProjectIndicator.classList.add("hidden");
  } else {
    els.composerHeading.textContent = "Explain Your Next Thoughts to Continue Building";
    els.composerSubtitle.textContent =
      "Share bugs, new features, UX polish, or pivots. PromptArchitect injects locked project memory and synthesizes a delta-aware continuation prompt.";
    els.compileBtn.textContent = "Compile Continuation Prompt";
    if (state.activeProject) {
      els.activeProjectIndicator.textContent = `Continuing: ${state.activeProject.name}`;
      els.activeProjectIndicator.classList.remove("hidden");
    }
  }
}

async function loadProjects() {
  state.projects = await apiFetch("/api/projects");
  renderProjectList();
}

function renderProjectList() {
  els.projectCountLabel.textContent = String(state.projects.length);
  if (!state.projects.length) {
    els.projectList.innerHTML =
      '<p class="empty-hint">No projects yet. Speak or type a project idea to begin.</p>';
    return;
  }

  els.projectList.innerHTML = "";
  for (const proj of state.projects) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "project-item";
    if (state.activeProject && state.activeProject.project_id === proj.project_id) {
      btn.classList.add("active");
    }
    btn.innerHTML = `
      <span class="project-item-name"></span>
      <span class="project-item-meta"></span>
    `;
    btn.querySelector(".project-item-name").textContent = proj.name;
    btn.querySelector(".project-item-meta").textContent =
      `${proj.domain_label} · ${proj.turns.length} turn${proj.turns.length === 1 ? "" : "s"}`;
    btn.addEventListener("click", () => selectProject(proj));
    els.projectList.appendChild(btn);
  }
}

function selectProject(project) {
  state.activeProject = project;
  els.targetModelSelect.value = project.target_model || "universal";
  renderProjectList();
  renderMemoryPanel(project);
  setMode("continue");

  if (project.turns && project.turns.length > 0) {
    const latestTurn = project.turns[project.turns.length - 1];
    state.activeTurn = latestTurn;
    renderTurnOutput(project, latestTurn, null);
  }
}

function renderMemoryPanel(project) {
  if (!project) {
    els.memoryPanel.classList.add("hidden");
    return;
  }
  els.memoryPanel.classList.remove("hidden");
  els.memoryGoal.value = project.genesis_goal || "";
  els.memoryStack.value = (project.tech_stack || []).join(", ");
  els.memoryDecisions.value = (project.locked_decisions || []).join("\n");
  els.memoryMilestones.value = (project.completed_milestones || []).join("\n");
}

function renderTurnOutput(project, turn, compilationResult) {
  els.outputSheet.classList.remove("hidden");
  els.outputTurnBadge.textContent =
    turn.mode === "kickoff" ? "Kickoff · Turn #1" : `Iteration · Turn #${turn.turn_number}`;

  if (compilationResult && typeof compilationResult.score_lift === "number") {
    const sign = compilationResult.score_lift >= 0 ? "+" : "";
    els.outputLiftBadge.textContent = `${sign}${compilationResult.score_lift.toFixed(1)} lift`;
    els.outputLiftBadge.classList.remove("hidden");
  } else {
    els.outputLiftBadge.classList.add("hidden");
  }

  els.outputMetaLine.textContent = `${project.name} · Target: ${turn.target_model} · Engine: ${turn.backend_used}`;
  els.compiledPromptOutput.textContent = turn.compiled_prompt;

  els.techniquesRow.innerHTML = "";
  for (const tech of turn.applied_techniques || []) {
    const pill = document.createElement("span");
    pill.className = "tech-pill";
    pill.textContent = tech;
    els.techniquesRow.appendChild(pill);
  }

  if (turn.clarifying_questions && turn.clarifying_questions.length > 0) {
    els.clarifyingBox.classList.remove("hidden");
    els.clarifyingList.innerHTML = "";
    for (const q of turn.clarifying_questions) {
      const li = document.createElement("li");
      li.textContent = q;
      els.clarifyingList.appendChild(li);
    }
  } else {
    els.clarifyingBox.classList.add("hidden");
  }

  // Signals view
  els.signalRaw.textContent = turn.raw_input;
  els.signalCleaned.textContent = turn.cleaned_input;
  els.signalMetadata.innerHTML = "";
  if (compilationResult && compilationResult.normalized_input) {
    const norm = compilationResult.normalized_input;
    const rows = [
      `Detected Domain: ${norm.domain_label}`,
      `Continuation Intent: ${norm.continuation_intent}`,
      `Speech Artifacts Cleaned: ${norm.fillers_removed}`,
      `Detected Technologies: ${(norm.extracted_technologies || []).join(", ") || "Open / Recommended"}`,
      `Detected Overrides: ${(norm.detected_corrections || []).join(" | ") || "None"}`,
    ];
    for (const line of rows) {
      const div = document.createElement("div");
      div.textContent = line;
      els.signalMetadata.appendChild(div);
    }
  }

  // History view
  els.historyList.innerHTML = "";
  const reversed = [...(project.turns || [])].reverse();
  for (const item of reversed) {
    const card = document.createElement("div");
    card.className = "history-card";
    card.innerHTML = `
      <div class="history-card-top">
        <span>Turn #${item.turn_number} · ${item.mode.toUpperCase()} (${item.target_model})</span>
        <span>${item.evaluation.total_score.toFixed(1)}/100 (${item.evaluation.grade})</span>
      </div>
      <p class="history-card-snippet"></p>
    `;
    card.querySelector(".history-card-snippet").textContent = item.cleaned_input;
    card.addEventListener("click", () => {
      state.activeTurn = item;
      renderTurnOutput(project, item, null);
      switchOutputView("compiled");
    });
    els.historyList.appendChild(card);
  }

  // Rubric inspector
  renderRubric(turn.evaluation, compilationResult ? compilationResult.raw_input_evaluation : null);
}

function renderRubric(evaluation, rawEvaluation) {
  els.rubricEmpty.classList.add("hidden");
  els.rubricContent.classList.remove("hidden");

  els.scoreTotal.textContent = evaluation.total_score.toFixed(1);
  els.scoreGrade.textContent = evaluation.grade;
  els.compiledScoreVal.textContent = evaluation.total_score.toFixed(1);
  els.rawScoreVal.textContent = rawEvaluation ? rawEvaluation.total_score.toFixed(1) : "—";

  els.rubricDimensions.innerHTML = "";
  for (const dim of evaluation.dimensions || []) {
    const pct = Math.min(100, Math.round((dim.score / dim.max_score) * 100));
    const row = document.createElement("div");
    row.className = "dim-row";
    row.innerHTML = `
      <div class="dim-head">
        <span></span>
        <span class="dim-score"></span>
      </div>
      <div class="dim-bar-track">
        <div class="dim-bar-fill ${dim.passed ? "" : "warn"}" style="width: ${pct}%"></div>
      </div>
      <p class="dim-feedback"></p>
    `;
    row.querySelector(".dim-head span:first-child").textContent = dim.name;
    row.querySelector(".dim-score").textContent = `${dim.score.toFixed(1)}/${dim.max_score}`;
    row.querySelector(".dim-feedback").textContent = dim.feedback;
    els.rubricDimensions.appendChild(row);
  }
}

function switchOutputView(viewName) {
  document.querySelectorAll(".output-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.view === viewName);
  });
  document.getElementById("view-compiled").classList.toggle("hidden", viewName !== "compiled");
  document.getElementById("view-signals").classList.toggle("hidden", viewName !== "signals");
  document.getElementById("view-history").classList.toggle("hidden", viewName !== "history");
}

async function compilePrompt() {
  const rawInput = els.thoughtInput.value.trim();
  if (rawInput.length < 3) {
    showToast("Speak or type your project thoughts first.");
    return;
  }

  if (state.mode === "continue" && !state.activeProject) {
    showToast("Select a project first, or switch to '1. Start Project'.");
    return;
  }

  els.compileBtn.disabled = true;
  const originalLabel = els.compileBtn.textContent;
  els.compileBtn.textContent = "Compiling...";

  try {
    const payload = {
      raw_input: rawInput,
      mode: state.mode,
      project_id: state.mode === "continue" && state.activeProject ? state.activeProject.project_id : null,
      project_name: state.mode === "kickoff" ? els.projectNameInput.value.trim() || null : null,
      target_model: els.targetModelSelect.value,
      backend: els.backendSelect.value,
      modality: state.modality,
      extra_context: els.extraContextInput.value.trim() || null,
    };

    const result = await apiFetch("/api/compile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    state.lastCompilation = result;
    state.activeProject = result.project;
    state.activeTurn = result.turn;
    state.modality = "text";

    await loadProjects();
    renderMemoryPanel(result.project);
    renderTurnOutput(result.project, result.turn, result);
    switchOutputView("compiled");

    // Smoothly transition into Continuation Mode once a project has kicked off!
    if (result.turn.mode === "kickoff") {
      setMode("continue");
      els.thoughtInput.value = "";
      els.projectNameInput.value = "";
      showToast("Kickoff prompt ready! Project memory initialized for continuation.");
    } else {
      els.thoughtInput.value = "";
      showToast(`Iteration #${result.turn.turn_number} prompt compiled and memory updated.`);
    }

    if (result.metadata && result.metadata.backend_fallback_reason) {
      showToast(`External backend unavailable; used Local Engine instead.`);
    }
  } catch (err) {
    showToast(err.message);
  } finally {
    els.compileBtn.disabled = false;
    els.compileBtn.textContent =
      state.mode === "kickoff" ? "Compile Kickoff Prompt" : "Compile Continuation Prompt";
  }
}

async function refineActiveTurn() {
  const feedback = els.refineInput.value.trim();
  if (!feedback || !state.activeProject || !state.activeTurn) {
    return;
  }
  els.refineBtn.disabled = true;
  try {
    const data = await apiFetch(
      `/api/projects/${state.activeProject.project_id}/turns/${state.activeTurn.turn_id}/refine`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          feedback,
          target_model: els.targetModelSelect.value,
          backend: els.backendSelect.value,
        }),
      }
    );
    state.activeProject = data.project;
    state.activeTurn = data.turn;
    els.refineInput.value = "";
    renderTurnOutput(data.project, data.turn, null);
    showToast("Prompt refined and rescored.");
  } catch (err) {
    showToast(err.message);
  } finally {
    els.refineBtn.disabled = false;
  }
}

async function saveMemoryEdits() {
  if (!state.activeProject) return;
  const splitLines = (txt) =>
    txt
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
  const splitCsv = (txt) =>
    txt
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

  try {
    const updated = await apiFetch(`/api/projects/${state.activeProject.project_id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        genesis_goal: els.memoryGoal.value.trim(),
        tech_stack: splitCsv(els.memoryStack.value),
        locked_decisions: splitLines(els.memoryDecisions.value),
        completed_milestones: splitLines(els.memoryMilestones.value),
      }),
    });
    state.activeProject = updated;
    await loadProjects();
    showToast("Project memory saved.");
  } catch (err) {
    showToast(err.message);
  }
}

async function deleteActiveProject() {
  if (!state.activeProject) return;
  try {
    await apiFetch(`/api/projects/${state.activeProject.project_id}`, { method: "DELETE" });
    state.activeProject = null;
    state.activeTurn = null;
    els.memoryPanel.classList.add("hidden");
    els.outputSheet.classList.add("hidden");
    els.rubricContent.classList.add("hidden");
    els.rubricEmpty.classList.remove("hidden");
    setMode("kickoff");
    await loadProjects();
    showToast("Project deleted.");
  } catch (err) {
    showToast(err.message);
  }
}

function toggleVoiceRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    showToast("Browser speech recognition unavailable here. Use 'Upload Audio' or type directly.");
    return;
  }

  if (state.isRecording && state.recognition) {
    state.recognition.stop();
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.lang = "en-US";
  recognition.continuous = true;
  recognition.interimResults = true;

  recognition.onstart = () => {
    state.isRecording = true;
    state.modality = "voice";
    els.voiceBtn.classList.add("recording");
    els.voiceBtn.setAttribute("aria-pressed", "true");
    els.voiceBtnLabel.textContent = "Listening... (Stop)";
  };

  recognition.onresult = (event) => {
    let interim = "";
    let finalChunk = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const piece = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        finalChunk += piece;
      } else {
        interim += piece;
      }
    }
    if (finalChunk) {
      const existing = els.thoughtInput.value.trim();
      els.thoughtInput.value = existing ? `${existing} ${finalChunk.trim()}` : finalChunk.trim();
    }
    if (interim) {
      els.interimTranscript.textContent = `Live: ${interim}`;
      els.interimTranscript.classList.remove("hidden");
    } else {
      els.interimTranscript.classList.add("hidden");
    }
  };

  recognition.onerror = (event) => {
    showToast(`Voice capture error: ${event.error}`);
  };

  recognition.onend = () => {
    state.isRecording = false;
    els.voiceBtn.classList.remove("recording");
    els.voiceBtn.setAttribute("aria-pressed", "false");
    els.voiceBtnLabel.textContent = "Speak";
    els.interimTranscript.classList.add("hidden");
  };

  state.recognition = recognition;
  recognition.start();
}

async function handleAudioUpload(event) {
  const file = event.target.files?.[0];
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  showToast("Transcribing audio...");
  try {
    const data = await apiFetch("/api/transcribe", { method: "POST", body: formData });
    const existing = els.thoughtInput.value.trim();
    els.thoughtInput.value = existing ? `${existing} ${data.transcript}` : data.transcript;
    state.modality = "voice";
    showToast(`Audio transcribed via ${data.engine}.`);
  } catch (err) {
    showToast(err.message);
  } finally {
    els.audioUploadInput.value = "";
  }
}

function bindEvents() {
  els.newProjectBtn.addEventListener("click", () => {
    state.activeProject = null;
    state.activeTurn = null;
    renderProjectList();
    renderMemoryPanel(null);
    setMode("kickoff");
    els.thoughtInput.focus();
  });

  els.modeKickoffBtn.addEventListener("click", () => setMode("kickoff"));
  els.modeContinueBtn.addEventListener("click", () => {
    if (!state.activeProject && state.projects.length > 0) {
      selectProject(state.projects[0]);
    } else {
      setMode("continue");
    }
  });

  els.compileBtn.addEventListener("click", compilePrompt);
  els.thoughtInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      compilePrompt();
    }
  });

  els.voiceBtn.addEventListener("click", toggleVoiceRecognition);
  els.audioUploadInput.addEventListener("change", handleAudioUpload);
  els.toggleExtraContextBtn.addEventListener("click", () => {
    els.extraContextWrap.classList.toggle("hidden");
  });

  els.saveMemoryBtn.addEventListener("click", saveMemoryEdits);
  els.deleteProjectBtn.addEventListener("click", deleteActiveProject);
  els.refineBtn.addEventListener("click", refineActiveTurn);

  els.copyPromptBtn.addEventListener("click", async () => {
    if (!state.activeTurn) return;
    await navigator.clipboard.writeText(state.activeTurn.compiled_prompt);
    showToast("Compiled prompt copied to clipboard.");
  });

  els.downloadPromptBtn.addEventListener("click", () => {
    if (!state.activeTurn || !state.activeProject) return;
    const blob = new Blob([state.activeTurn.compiled_prompt], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.activeProject.project_id}-turn-${state.activeTurn.turn_number}.md`;
    a.click();
    URL.revokeObjectURL(url);
  });

  document.querySelectorAll(".output-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchOutputView(tab.dataset.view));
  });

  document.querySelectorAll(".example-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const key = chip.dataset.example;
      if (key === "continue" && !state.activeProject) {
        showToast("Start a project first, then try the continuation example!");
        setMode("kickoff");
        els.thoughtInput.value = EXAMPLES.kickoff;
        return;
      }
      if (key === "continue") {
        setMode("continue");
      } else {
        setMode("kickoff");
      }
      els.thoughtInput.value = EXAMPLES[key];
      els.thoughtInput.focus();
    });
  });
}

async function init() {
  bindEvents();
  setMode("kickoff");
  await loadProjects();
}

init();
