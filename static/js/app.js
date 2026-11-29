// Entry point for index.html. Wires DOM events to the API client, history store, and UI renderers.

import { analyzeFile, checkHealth } from "./api.js";
import { clearHistory, loadHistory, saveHistory } from "./store.js";
import {
  $, refreshIcons, toast, showPage, setApiState, resetWorkspace, setMode,
  showPreview, showProcessing, showInsufficient, showFailure, showResult,
  renderHistory, printReport,
} from "./ui.js";

const MAX_BYTES = 50 * 1024 * 1024;
const VIDEO_EXT = [".mp4", ".mov", ".avi", ".mkv", ".webm"];
const AUDIO_EXT = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"];

const state = {
  mode: "video",
  result: null,
  history: loadHistory(),
};

function validateFile(file) {
  if (!file) return false;
  if (file.size > MAX_BYTES) {
    toast("File too large", "The maximum upload size is 50 MB.");
    return false;
  }
  const name = file.name.toLowerCase();
  const allowedExt = state.mode === "audio" ? AUDIO_EXT : VIDEO_EXT;
  const allowedMime = state.mode === "audio" ? "audio/" : "video/";
  if (!file.type.startsWith(allowedMime) && !allowedExt.some((ext) => name.endsWith(ext))) {
    toast("Unsupported format", "Choose a supported media file.");
    return false;
  }
  return true;
}

function verdictLabel(verdict) {
  if (verdict === "high-risk") return "High risk";
  if (verdict === "suspicious") return "Suspicious";
  return "Low risk";
}

async function handleFile(file) {
  if (!validateFile(file)) return;
  const url = URL.createObjectURL(file);
  showPreview(state.mode, url);
  showProcessing(file);

  try {
    const data = await analyzeFile(file);
    const probability = typeof data.fake_probability === "number" ? data.fake_probability : null;
    if (probability === null) {
      showInsufficient(data.errors);
      toast("Analysis incomplete", "No usable model probability was returned.");
      return;
    }

    const pct = Math.round(probability * 100);
    const confidence = data.confidence?.score ?? null;
    const confidenceLabel = data.confidence?.label ?? null;
    const verdict = verdictLabel(data.verdict);
    showResult(data, pct, verdict, confidence, confidenceLabel);

    state.result = {
      filename: file.name,
      probability: pct,
      verdict,
      confidence: typeof confidence === "number" ? confidence : null,
      confidenceLabel,
      frames: data.video?.frames_analyzed || null,
      duration: data.video?.duration || null,
      isVideo: Boolean(data.video),
      created: new Date().toISOString(),
    };
    state.history = saveHistory([state.result, ...state.history]);
    renderHistory(state.history);
    toast("Analysis complete", `${verdict} · ${pct}% manipulation estimate`);
  } catch (error) {
    showFailure(error);
    toast("Request failed", error.message);
  } finally {
    URL.revokeObjectURL(url);
  }
}

function bindEvents() {
  document.querySelectorAll("[data-page]").forEach((button) =>
    button.addEventListener("click", () => {
      showPage(button.dataset.page);
      if (button.dataset.page === "history") renderHistory(state.history);
    }));

  document.querySelectorAll("[data-mode]").forEach((button) =>
    button.addEventListener("click", () => {
      if (button.dataset.mode === "live") return;
      state.mode = button.dataset.mode;
      setMode(state.mode);
      resetWorkspace();
    }));

  $("newAnalysis").addEventListener("click", resetWorkspace);
  $("clearHistory").addEventListener("click", () => {
    state.history = [];
    clearHistory();
    renderHistory(state.history);
    toast("History cleared", "Local reports were removed.");
  });
  $("downloadReport").addEventListener("click", () => {
    if (state.result) printReport(state.result);
  });

  const fileInput = $("fileInput");
  const dropZone = $("dropZone");
  fileInput.addEventListener("change", (event) => handleFile(event.target.files[0]));
  ["dragenter", "dragover"].forEach((type) =>
    dropZone.addEventListener(type, (event) => {
      event.preventDefault();
      dropZone.classList.add("dragover");
    }));
  ["dragleave", "drop"].forEach((type) =>
    dropZone.addEventListener(type, (event) => {
      event.preventDefault();
      dropZone.classList.remove("dragover");
    }));
  dropZone.addEventListener("drop", (event) => handleFile(event.dataTransfer.files[0]));
}

async function init() {
  bindEvents();
  setMode(state.mode);
  renderHistory(state.history);
  refreshIcons();
  try {
    await checkHealth();
    setApiState("System online", true);
  } catch {
    setApiState("API offline", false);
  }
}

init();
