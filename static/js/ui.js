// Pure rendering helpers. Each function takes data and updates the DOM; none perform I/O.

export const $ = (id) => document.getElementById(id);

export function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
  }[char]));
}

export function refreshIcons() {
  if (window.lucide) lucide.createIcons({ attrs: { "stroke-width": 1.7 } });
}

export function toast(title, message) {
  $("toastTitle").textContent = title;
  $("toastMessage").textContent = message;
  $("toast").classList.add("show");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => $("toast").classList.remove("show"), 4200);
}

export function showPage(name) {
  document.querySelectorAll(".page").forEach((page) => page.classList.toggle("active", page.id === name));
  document.querySelectorAll("[data-page]").forEach((button) => button.classList.toggle("active", button.dataset.page === name));
  window.scrollTo(0, 0);
  refreshIcons();
}

export function setApiState(text, online) {
  const el = $("apiStatus");
  el.textContent = text;
  el.dataset.state = online ? "online" : "offline";
}

export function resetWorkspace() {
  $("previewEmpty").hidden = false;
  $("videoPreview").hidden = true;
  $("audioPreview").hidden = true;
  $("videoPreview").removeAttribute("src");
  $("audioPreview").removeAttribute("src");
  $("scoreRing").style.setProperty("--score", "0%");
  $("scoreValue").textContent = "--";
  $("resultTag").textContent = "Awaiting analysis";
  $("resultTitle").textContent = "No result yet";
  $("resultMessage").textContent = "Upload a media file to begin model inference.";
  $("frameValue").textContent = "--";
  $("durationValue").textContent = "--";
  $("confidenceValue").textContent = "--";
  $("downloadReport").disabled = true;
  $("progress").classList.remove("active");
  refreshIcons();
}

export function setMode(mode) {
  document.querySelectorAll("[data-mode]").forEach((button) => button.classList.toggle("active", button.dataset.mode === mode));
  const audio = mode === "audio";
  $("modeTitle").textContent = audio ? "Audio deepfake detection" : "Video deepfake detection";
  $("modeSubtitle").textContent = audio
    ? "Upload audio for configured model inference."
    : "Upload media for trained model inference.";
  $("dropTitle").textContent = audio ? "Drop an audio file here" : "Drop a video here";
  $("dropHint").textContent = audio
    ? "MP3, WAV, FLAC, OGG, M4A or AAC"
    : "MP4, MOV, AVI, MKV or WebM, up to 50 MB";
  $("fileInput").accept = audio ? "audio/*" : "video/*";
}

export function showPreview(mode, url) {
  $("previewEmpty").hidden = true;
  if (mode === "video") {
    $("videoPreview").hidden = false;
    $("videoPreview").src = url;
  } else {
    $("audioPreview").hidden = false;
    $("audioPreview").src = url;
  }
}

export function showProcessing(file) {
  $("dropTitle").textContent = file.name;
  $("dropHint").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
  $("progress").classList.add("active");
  $("resultTag").textContent = "Processing";
  $("resultTitle").textContent = "Analyzing media";
  $("resultMessage").textContent = "The model is processing the file through the UNMASKD API.";
}

export function showInsufficient(errors) {
  $("progress").classList.remove("active");
  $("scoreValue").textContent = "--";
  $("scoreRing").style.setProperty("--score", "0%");
  $("resultTag").textContent = "Insufficient evidence";
  $("resultTitle").textContent = "No usable model result";
  $("resultMessage").textContent = (errors || []).join(" ") || "The configured model did not return compatible labels.";
}

export function showFailure(error) {
  $("progress").classList.remove("active");
  $("resultTag").textContent = "Analysis error";
  $("resultTitle").textContent = "Unable to analyze media";
  $("resultMessage").textContent = error.message;
}

export function showResult(data, pct, verdict, confidence, confidenceLabel) {
  $("progress").classList.remove("active");
  $("scoreRing").style.setProperty("--score", `${pct}%`);
  $("scoreValue").textContent = `${pct}%`;
  $("resultTag").textContent = verdict;
  $("resultTitle").textContent = pct >= 50 ? "Manipulation indicators detected" : "Manipulation indicators limited";
  const consistency = typeof confidence === "number"
    ? ` Model consistency: ${confidence}% (${confidenceLabel || "unclassified"}). This measures agreement across analyzed samples, not calibrated accuracy.`
    : "";
  $("resultMessage").textContent = (data.note || "Model estimate returned by the configured UNMASKD backend.") + consistency;
  $("frameValue").textContent = data.video?.frames_analyzed ?? "--";
  $("durationValue").textContent = data.video?.duration ? `${data.video.duration} s` : "--";
  $("confidenceValue").textContent = typeof confidence === "number"
    ? `${confidence}%${confidenceLabel ? ` · ${confidenceLabel}` : ""}`
    : "--";
  $("downloadReport").disabled = false;
}

export function renderHistory(items) {
  const container = $("historyContainer");
  if (!items.length) {
    container.innerHTML = '<div class="empty-state"><p>No detection reports yet.</p></div>';
    return;
  }
  const rows = items.map((item) => `
    <tr>
      <td>${escapeHtml(item.filename)}</td>
      <td>${item.isVideo ? "Video" : "Media"}</td>
      <td>${escapeHtml(item.verdict)}</td>
      <td>${Number(item.probability)}%</td>
      <td>${new Date(item.created).toLocaleString()}</td>
    </tr>`).join("");
  container.innerHTML = `<table class="history-table">
    <thead><tr><th>File</th><th>Type</th><th>Result</th><th>Estimate</th><th>Date</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

export function printReport(result) {
  const win = window.open("", "_blank", "width=850,height=1000");
  if (!win) {
    toast("Popup blocked", "Allow popups to open the report.");
    return;
  }
  const r = result;
  const confidence = r.confidence === null ? "Not available" : `${r.confidence}%${r.confidenceLabel ? ` · ${r.confidenceLabel}` : ""}`;
  const analysis = `${r.frames || "Not available"} frames, ${r.duration ? `${r.duration} seconds` : "duration not available"}`;
  win.document.write(`<!DOCTYPE html><html><head><title>UNMASKD Detection Report</title>
    <style>
      body{font-family:Arial,sans-serif;color:#171923;margin:40px}
      .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
      .card{border:1px solid #dfe3ef;border-radius:8px;padding:16px}
      .notice{margin-top:24px;border-left:4px solid #4f7cff;padding:12px;background:#f4f6fb}
      @media print{button{display:none}}
    </style></head><body>
    <h1>UNMASKD Detection Report</h1>
    <div class="grid">
      <div class="card"><strong>File</strong><p>${escapeHtml(r.filename)}</p></div>
      <div class="card"><strong>Generated</strong><p>${new Date(r.created).toLocaleString()}</p></div>
      <div class="card"><strong>Result</strong><p>${escapeHtml(r.verdict)}</p></div>
      <div class="card"><strong>Manipulation estimate</strong><p><strong>${Number(r.probability)}%</strong></p></div>
      <div class="card"><strong>Model consistency confidence</strong><p>${escapeHtml(confidence)}</p></div>
      <div class="card"><strong>Analysis</strong><p>${escapeHtml(analysis)}</p></div>
    </div>
    <div class="notice"><strong>Research limitation</strong><p>Confidence reflects frame/chunk agreement and probability margin. It is not calibrated accuracy or proof of authenticity. Results require independent verification.</p></div>
    <button onclick="window.print()">Print or save as PDF</button>
  </body></html>`);
  win.document.close();
}
