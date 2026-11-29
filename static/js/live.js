// Live capture client. Records rolling WebM windows and sends them over the /live WebSocket.
// The next window starts only after the server answers, so requests do not pile up.

const API_URL = localStorage.getItem("UNMASKD_API_URL") || location.origin;
const WS_URL = `${API_URL.replace(/^http/, "ws")}/live`;
const WINDOW_MS = 3000;
const MIME_TYPE = ["video/webm;codecs=vp8,opus", "video/webm"]
  .find((type) => window.MediaRecorder && MediaRecorder.isTypeSupported(type)) || "";

const $ = (id) => document.getElementById(id);
const preview = $("preview");
const statusEl = $("status");
const verdictEl = $("verdict");
const scoreText = $("scoreText");
const bar = $("scoreBar");

let stream = null;
let recorder = null;
let timer = null;
let socket = null;
let busy = false;

function setStatus(text) {
  statusEl.textContent = text;
}

function recordLoop() {
  if (!stream || !socket || socket.readyState !== WebSocket.OPEN || busy) return;
  const chunks = [];
  try {
    recorder = MIME_TYPE ? new MediaRecorder(stream, { mimeType: MIME_TYPE }) : new MediaRecorder(stream);
  } catch (error) {
    setStatus(`Recording is not supported in this browser: ${error.message}`);
    return;
  }
  busy = true;
  recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
  recorder.onstop = () => {
    const blob = new Blob(chunks, { type: MIME_TYPE || "video/webm" });
    if (!blob.size || !stream || !socket || socket.readyState !== WebSocket.OPEN) {
      busy = false;
      if (stream) setTimeout(recordLoop, 0);
      return;
    }
    setStatus("Analyzing the latest 3-second window");
    blob.arrayBuffer()
      .then((buffer) => { if (socket && socket.readyState === WebSocket.OPEN) socket.send(buffer); })
      .catch(() => { busy = false; });
  };
  recorder.start();
  timer = setTimeout(() => {
    if (recorder && recorder.state === "recording") recorder.stop();
  }, WINDOW_MS);
}

function updateResult(data) {
  if (typeof data.fake_probability !== "number") {
    verdictEl.textContent = "Insufficient evidence";
    scoreText.textContent = "Waiting for stable rolling evidence";
    bar.style.width = "0%";
    setStatus("Collecting evidence");
    return;
  }
  const pct = Math.round(data.fake_probability * 100);
  const verdicts = { "high-risk": "High risk", suspicious: "Suspicious", "low-risk": "Low risk" };
  verdictEl.textContent = verdicts[data.verdict] || "Insufficient evidence";
  const confidence = typeof data.confidence === "number" ? `; model consistency confidence: ${data.confidence}%` : "";
  scoreText.textContent = `Rolling manipulation estimate: ${pct}%, ${data.rolling_windows} windows${confidence}`;
  bar.style.width = `${pct}%`;
  setStatus(`Window ${data.window} analyzed`);
}

function handleMessage(event) {
  const message = JSON.parse(event.data);
  if (message.type === "ready") setStatus("Live capture active");
  if (message.type === "error") {
    busy = false;
    setStatus(`Analysis error: ${message.message}`);
    if (stream) setTimeout(recordLoop, 0);
  }
  if (message.type === "result") {
    busy = false;
    updateResult(message);
    if (stream) setTimeout(recordLoop, 0);
  }
}

function stop() {
  if (timer) clearTimeout(timer);
  timer = null;
  if (recorder && recorder.state === "recording") recorder.stop();
  recorder = null;
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
  if (socket) socket.close();
  socket = null;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  preview.srcObject = null;
  busy = false;
  setStatus("Stopped");
}

async function start(kind) {
  stop();
  try {
    stream = kind === "screen"
      ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true })
      : await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    preview.srcObject = stream;
    stream.getTracks().forEach((track) => track.addEventListener("ended", stop));
    socket = new WebSocket(WS_URL);
    socket.onopen = () => {
      socket.send(JSON.stringify({ type: "start", window_seconds: WINDOW_MS / 1000 }));
      recordLoop();
    };
    socket.onmessage = handleMessage;
    socket.onclose = () => { if (stream) setStatus("Live connection closed"); };
    socket.onerror = () => setStatus("Cannot connect to the analysis API");
  } catch (error) {
    setStatus(`Permission or capture error: ${error.message}`);
  }
}

$("camera").onclick = () => start("camera");
$("screen").onclick = () => start("screen");
$("stop").onclick = stop;
if (window.lucide) lucide.createIcons({ attrs: { "stroke-width": 1.7 } });
