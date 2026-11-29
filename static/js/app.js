/**
 * UNMASKD Main Application Module
 * Premium cybersecurity dashboard for deepfake detection
 */

import { API_BASE, analyzeFile, checkHealth, ApiError } from './api.js';
import { loadHistory, saveHistory, clearHistory } from './store.js';

// Chart.js is optional: charts degrade gracefully when the CDN is unreachable.
let ChartClass = null;
async function getChart() {
  if (ChartClass) return ChartClass;
  try {
    const mod = await import('https://cdn.jsdelivr.net/npm/chart.js@4.4.1/+esm');
    ChartClass = mod.Chart;
  } catch (error) {
    console.warn('Chart.js unavailable, charts disabled', error);
    ChartClass = false;
  }
  return ChartClass;
}

// ============================================
// State Management
// ============================================
const state = {
  currentPage: 'dashboard',
  history: loadHistory(),
  liveSession: null,
  videoStream: null,
  audioStream: null,
  screenStream: null,
  ws: null,
  wsReconnectAttempts: 0,
  sessionStartTime: null,
  sessionTimer: null,
  charts: {},
};

// ============================================
// DOM Utilities
// ============================================
const $ = (id) => document.getElementById(id);
const $$ = (selector) => document.querySelectorAll(selector);
const $1 = (selector) => document.querySelector(selector);

// Page initialisers bind DOM listeners; guard so repeat visits do not double-bind.
const initialized = new Set();

/**
 * Keep full results in memory for the session, persist only summaries.
 * localStorage has a small quota, so per-frame payloads are never stored.
 */
function commitHistory(items) {
  state.history = items.slice(0, 20);
  saveHistory(state.history);
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, c => ({'&':'&','<':'<','>':'>','"':'"',"'":'''}[c]));
}

function formatNumber(num, decimals = 1) {
  if (num === null || num === undefined || isNaN(num)) return '--';
  return Number(num).toFixed(decimals);
}

function formatPercent(num, decimals = 1) {
  if (num === null || num === undefined || isNaN(num)) return '--';
  return (Number(num) * 100).toFixed(decimals) + '%';
}

function formatDuration(seconds) {
  if (!seconds && seconds !== 0) return '--';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function getVerdictClass(verdict) {
  const map = {
    'low-risk': 'verdict-low',
    'suspicious': 'verdict-medium',
    'high-risk': 'verdict-high',
    'inconclusive': 'verdict-inconclusive',
    'insufficient-signal': 'verdict-inconclusive',
    'insufficient-model-labels': 'verdict-inconclusive',
  };
  return map[verdict] || 'verdict-inconclusive';
}

function getVerdictLabel(verdict) {
  const map = {
    'low-risk': 'Low Risk',
    'suspicious': 'Suspicious',
    'high-risk': 'High Risk',
    'inconclusive': 'Inconclusive',
    'insufficient-signal': 'Insufficient Signal',
    'insufficient-model-labels': 'Insufficient Model Labels',
  };
  return map[verdict] || verdict;
}

// ============================================
// Toast Notifications
// ============================================
function showToast(title, message, type = 'info') {
  const container = $('#toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type} animate-slide-up`;
  toast.innerHTML = `
    <div class="toast-icon">
      <i data-lucide="${type === 'success' ? 'check-circle' : type === 'danger' ? 'alert-circle' : type === 'warning' ? 'alert-triangle' : 'info'}" class="icon-sm" style="color:var(--${type === 'info' ? 'accent-cyan' : type})"></i>
    </div>
    <div class="toast-content">
      <div class="toast-title">${escapeHtml(title)}</div>
      <div class="toast-message">${escapeHtml(message)}</div>
    </div>
    <button class="toast-close" aria-label="Dismiss"><i data-lucide="x" class="icon-sm"></i></button>
  `;
  toast.querySelector('.toast-close').onclick = () => toast.remove();
  container.appendChild(toast);
  if (window.lucide) window.lucide.createIcons({ attrs: { 'stroke-width': 1.7 } });
  setTimeout(() => toast.remove(), 5000);
}

// ============================================
// Modal Dialog
// ============================================
function showModal(title, body, onConfirm, confirmText = 'Confirm', confirmClass = 'btn-primary') {
  $('#modalTitle').textContent = title;
  $('#modalBody').innerHTML = body;
  $('#modalConfirm').textContent = confirmText;
  $('#modalConfirm').className = `btn ${confirmClass}`;
  $('#modalOverlay').classList.remove('hidden');
  document.body.style.overflow = 'hidden';

  const cleanup = () => {
    $('#modalOverlay').classList.add('hidden');
    document.body.style.overflow = '';
    $('#modalConfirm').onclick = null;
    $('#modalCancel').onclick = null;
    $('#modalClose').onclick = null;
  };

  $('#modalConfirm').onclick = () => { onConfirm?.(); cleanup(); };
  $('#modalCancel').onclick = cleanup;
  $('#modalClose').onclick = cleanup;
  $('#modalOverlay').onclick = (e) => { if (e.target === $('#modalOverlay')) cleanup(); };
}

// ============================================
// Page Navigation
// ============================================
function showPage(pageName) {
  // Hide all pages
  $$('.page').forEach(p => p.classList.add('hidden'));
  $$('.nav-tab, .sidebar-item').forEach(b => b.classList.remove('active'));

  // Show target page
  const panel = $(`panel-${pageName}`);
  if (panel) panel.classList.remove('hidden');

  // Update nav
  $(`[data-page="${pageName}"]`)?.classList.add('active');

  // Update URL hash
  history.replaceState(null, '', `#${pageName}`);

  state.currentPage = pageName;

  // Page-specific initialization
  switch (pageName) {
    case 'dashboard': initDashboard(); break;
    case 'video': initVideoPage(); break;
    case 'audio': initAudioPage(); break;
    case 'live': initLivePage(); break;
    case 'history': renderHistory(); break;
    case 'reports': break;
    case 'performance': initPerformancePage(); break;
    case 'technology': break;
    case 'about': break;
  }

  // Close mobile sidebar
  $('.app-sidebar')?.classList.remove('open');
  $('.sidebar-overlay')?.classList.remove('visible');

  window.scrollTo(0, 0);
  refreshIcons();
}

// ============================================
// Icon Refresh
// ============================================
function refreshIcons() {
  if (window.lucide) window.lucide.createIcons({ attrs: { 'stroke-width': 1.7 } });
}

// ============================================
// API Health Check
// ============================================
async function pollHealth() {
  try {
    const health = await checkHealth();
    $('#apiStatusBadge').textContent = 'Connected';
    $('#apiStatusBadge').className = 'badge badge-success';
    $('#faceDetectorBadge').textContent = health.face_detector === 'yunet' ? 'YuNet Active' : 'Unavailable';
    $('#faceDetectorBadge').className = health.face_detector === 'yunet' ? 'badge badge-success' : 'badge badge-warning';

    // Update system health if on dashboard
    if (state.currentPage === 'dashboard') {
      $('#healthCpu').textContent = '--'; // Would need backend endpoint
      $('#healthMemory').textContent = '--';
      $('#healthGpu').textContent = health.cuda ? 'CUDA Available' : 'CPU Only';
      $('#healthUptime').textContent = '--';
    }
  } catch (e) {
    $('#apiStatusBadge').textContent = 'Disconnected';
    $('#apiStatusBadge').className = 'badge badge-danger';
  }
}

// ============================================
// Dashboard Page
// ============================================
function initDashboard() {
  renderDashboardStats();
  renderRecentActivity();
  renderDetectionBreakdown();
  renderRecentAlerts();
}

function renderDashboardStats() {
  const history = state.history;
  const videoCount = history.filter(h => h.type === 'video').length;
  const audioCount = history.filter(h => h.type === 'audio').length;
  const highRiskCount = history.filter(h => h.verdict === 'high-risk').length;

  $('#statVideoAnalyses').textContent = videoCount;
  $('#statAudioAnalyses').textContent = audioCount;
  $('#statHighRisk').textContent = highRiskCount;
  $('#statAccuracy').textContent = '72.3%'; // From training metrics
}

function renderRecentActivity() {
  const container = $('#recentActivity');
  const recent = state.history.slice(0, 10);

  if (!recent.length) {
    container.innerHTML = '<div class="text-center text-muted py-4">No recent activity</div>';
    return;
  }

  container.innerHTML = recent.map(item => `
    <div class="timeline-item">
      <div class="timeline-marker" style="background:${getVerdictColor(item.verdict)}; border-color:${getVerdictColor(item.verdict)};"></div>
      <div class="timeline-time">${new Date(item.created).toLocaleString()}</div>
      <div class="timeline-content">
        <strong>${escapeHtml(item.filename)}</strong>
        <span class="ml-2">${getVerdictLabel(item.verdict)}</span>
        <span class="history-verdict ${getVerdictClass(item.verdict)} ml-2">${formatPercent(item.probability / 100)}</span>
      </div>
    </div>
  `).join('');
}

function getVerdictColor(verdict) {
  const map = {
    'low-risk': 'var(--success)',
    'suspicious': 'var(--warning)',
    'high-risk': 'var(--danger)',
    'inconclusive': 'var(--text-muted)',
  };
  return map[verdict] || 'var(--text-muted)';
}

function renderDetectionBreakdown() {
  const history = state.history;
  const counts = {
    low: history.filter(h => h.verdict === 'low-risk').length,
    medium: history.filter(h => h.verdict === 'suspicious').length,
    high: history.filter(h => h.verdict === 'high-risk').length,
    inconclusive: history.filter(h => h.verdict === 'inconclusive' || h.verdict === 'insufficient-signal' || h.verdict === 'insufficient-model-labels').length,
  };
  $('#breakdownLow').textContent = counts.low;
  $('#breakdownMedium').textContent = counts.medium;
  $('#breakdownHigh').textContent = counts.high;
  $('#breakdownInconclusive').textContent = counts.inconclusive;
}

function renderRecentAlerts() {
  const container = $('#recentAlerts');
  const alerts = state.history
    .filter(h => h.verdict === 'high-risk')
    .slice(0, 5);

  if (!alerts.length) {
    container.innerHTML = '<div class="text-center text-muted py-4">No recent alerts</div>';
    return;
  }

  container.innerHTML = alerts.map(item => `
    <div class="timeline-item alert">
      <div class="timeline-marker"></div>
      <div class="timeline-time">${new Date(item.created).toLocaleString()}</div>
      <div class="timeline-content">
        <strong>${escapeHtml(item.filename)}</strong>
        <span class="ml-2 history-verdict verdict-high">${formatPercent(item.probability / 100)}</span>
      </div>
    </div>
  `).join('');
}

// ============================================
// Video Detection Page
// ============================================
let videoFile = null;

function initVideoPage() {
  if (initialized.has("video")) return;
  initialized.add("video");
  const zone = $('#videoUploadZone');
  const input = $('#videoFileInput');
  const preview = $('#videoPreview');
  const previewMedia = $('#videoPreviewMedia');
  const previewName = $('#videoPreviewName');
  const previewSize = $('#videoPreviewSize');
  const previewDuration = $('#videoPreviewDuration');
  const analyzeBtn = $('#btnAnalyzeVideo');
  const clearBtn = $('#btnClearVideo');
  const newAnalysisBtn = $('#btnNewVideoAnalysis');
  const downloadBtn = $('#btnDownloadVideoReport');
  const results = $('#videoResults');
  const resultsContent = $('#videoResultsContent');

  // Drag & drop
  ['dragenter', 'dragover'].forEach(evt => zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.add('drag-active'); }));
  ['dragleave', 'drop'].forEach(evt => zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.remove('drag-active'); }));
  zone.addEventListener('drop', e => handleVideoFile(e.dataTransfer.files[0]));
  zone.addEventListener('click', () => input.click());
  input.addEventListener('change', e => handleVideoFile(e.target.files[0]));

  clearBtn.onclick = clearVideo;
  newAnalysisBtn.onclick = clearVideo;
  analyzeBtn.onclick = analyzeVideoFile;
  downloadBtn.onclick = downloadVideoReport;
}

function handleVideoFile(file) {
  if (!file) return;
  if (!file.type.startsWith('video/')) { showToast('Invalid File', 'Please select a video file.', 'danger'); return; }
  if (file.size > 500 * 1024 * 1024) { showToast('File Too Large', 'Maximum size is 500MB.', 'danger'); return; }

  videoFile = file;
  const zone = $('#videoUploadZone');
  const preview = $('#videoPreview');
  const previewMedia = $('#videoPreviewMedia');
  const previewName = $('#videoPreviewName');
  const previewSize = $('#videoPreviewSize');
  const previewDuration = $('#videoPreviewDuration');

  zone.classList.add('has-file');
  preview.style.display = 'block';
  previewMedia.src = URL.createObjectURL(file);
  previewName.textContent = file.name;
  previewSize.textContent = formatBytes(file.size);
  previewMedia.onloadedmetadata = () => { previewDuration.textContent = formatDuration(previewMedia.duration); };
}

function clearVideo() {
  videoFile = null;
  $('#videoUploadZone').classList.remove('has-file', 'drag-active');
  $('#videoFileInput').value = '';
  $('#videoPreview').style.display = 'none';
  $('#videoPreviewMedia').src = '';
  $('#videoResults').style.display = 'block';
  $('#videoResultsContent').style.display = 'none';
}

async function analyzeVideoFile() {
  if (!videoFile) { showToast('No File', 'Please select a video file first.', 'warning'); return; }

  const analyzeBtn = $('#btnAnalyzeVideo');
  const progress = $('#videoUploadProgress');
  const bar = $('#videoUploadBar');
  const results = $('#videoResults');
  const resultsContent = $('#videoResultsContent');

  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<i data-lucide="loader" class="icon-sm animate-spin"></i> Analyzing...';
  progress.style.display = 'block';
  results.style.display = 'none';
  resultsContent.style.display = 'none';

  // Simulate progress
  let prog = 0;
  const progInterval = setInterval(() => { prog = Math.min(90, prog + Math.random() * 10); bar.style.width = prog + '%'; }, 200);

  try {
    const data = await analyzeFile(videoFile);
    clearInterval(progInterval);
    bar.style.width = '100%';

    displayVideoResults(data);
    showToast('Analysis Complete', `${getVerdictLabel(data.verdict)} · ${formatPercent(data.fake_probability)}`, data.verdict === 'high-risk' ? 'danger' : 'success');

    // Save to history
    const historyItem = {
      filename: videoFile.name,
      type: 'video',
      verdict: data.verdict,
      probability: data.fake_probability ? Math.round(data.fake_probability * 10000) / 100 : 0,
      confidence: data.confidence?.score || null,
      created: new Date().toISOString(),
      data,
    };
    commitHistory([historyItem, ...state.history]);
    renderDashboardStats();
    renderRecentActivity();
    renderDetectionBreakdown();
  } catch (e) {
    clearInterval(progInterval);
    showToast('Analysis Failed', e.message, 'danger');
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = '<i data-lucide="play" class="icon-sm"></i> Analyze';
    progress.style.display = 'none';
    bar.style.width = '0%';
  }
}

function displayVideoResults(data) {
  const results = $('#videoResults');
  const resultsContent = $('#videoResultsContent');

  results.style.display = 'none';
  resultsContent.style.display = 'block';

  const prob = data.fake_probability || 0;
  const verdict = data.verdict || 'inconclusive';

  // Update gauge
  const circumference = 565.48;
  const offset = circumference * (1 - prob);
  $('#videoScoreCircle').style.strokeDashoffset = offset;
  $('#videoScoreCircle').style.stroke = prob > 0.75 ? 'var(--danger)' : prob > 0.45 ? 'var(--warning)' : 'var(--success)';
  $('#videoScoreValue').textContent = formatPercent(prob, 1);

  // Update verdict
  const verdictEl = $('#videoVerdict');
  verdictEl.textContent = getVerdictLabel(verdict);
  verdictEl.className = `score-verdict ${getVerdictClass(verdict)}`;

  // Update details
  $('#videoFramesAnalyzed').textContent = data.video?.frames_analyzed || '--';
  $('#videoFramesWithFaces').textContent = data.video?.frames_with_faces !== undefined ? data.video.frames_with_faces : '--';
  $('#videoDuration').textContent = data.video?.duration ? formatDuration(data.video.duration) : '--';
  $('#videoConfidence').textContent = data.confidence ? `${data.confidence.score}% (${data.confidence.label})` : '--';
  $('#videoPreprocessing').textContent = data.video?.preprocessing || 'Full Frame';

  // Render frame chart
  renderFrameChart(data.video?.frames || []);
}

async function renderFrameChart(frames) {
  const ctx = $('#videoFrameChart')?.getContext('2d');
  const Chart = await getChart();
  if (!ctx || !Chart || !frames.length) return;

  if (state.charts.videoFrame) state.charts.videoFrame.destroy();

  const labels = frames.map(f => `${f.timestamp.toFixed(1)}s`);
  const scores = frames.map(f => {
    const pred = f.predictions?.find(p => p.label.toLowerCase().includes('fake'));
    return pred ? pred.score * 100 : 0;
  });
  const faceDetected = frames.map(f => f.face_detected ? 100 : 0);

  state.charts.videoFrame = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Manipulation %', data: scores, borderColor: 'var(--danger)', backgroundColor: 'rgba(255,71,87,0.1)', tension: 0.3, fill: true, yAxisID: 'y' },
        { label: 'Face Detected', data: faceDetected, borderColor: 'var(--accent-cyan)', backgroundColor: 'rgba(0,212,255,0.1)', tension: 0.3, fill: false, yAxisID: 'y1', type: 'bar', borderWidth: 1 },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        y: { type: 'linear', position: 'left', min: 0, max: 100, title: { display: true, text: 'Manipulation %', color: 'var(--text-muted)' }, grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)' } },
        y1: { type: 'linear', position: 'right', min: 0, max: 100, display: false },
        x: { grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)' } }
      },
      plugins: { legend: { labels: { color: 'var(--text-secondary)' } } }
    }
  });
}

function downloadVideoReport() {
  // Implementation would generate PDF
  showToast('Report', 'Report download initiated', 'info');
}

// ============================================
// Audio Detection Page
// ============================================
let audioFile = null;

function initAudioPage() {
  if (initialized.has("audio")) return;
  initialized.add("audio");
  const zone = $('#audioUploadZone');
  const input = $('#audioFileInput');
  const preview = $('#audioPreview');
  const previewMedia = $('#audioPreviewMedia');
  const previewName = $('#audioPreviewName');
  const previewSize = $('#audioPreviewSize');
  const previewDuration = $('#audioPreviewDuration');
  const analyzeBtn = $('#btnAnalyzeAudio');
  const clearBtn = $('#btnClearAudio');
  const newAnalysisBtn = $('#btnNewAudioAnalysis');
  const downloadBtn = $('#btnDownloadAudioReport');
  const results = $('#audioResults');
  const resultsContent = $('#audioResultsContent');

  ['dragenter', 'dragover'].forEach(evt => zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.add('drag-active'); }));
  ['dragleave', 'drop'].forEach(evt => zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.remove('drag-active'); }));
  zone.addEventListener('drop', e => handleAudioFile(e.dataTransfer.files[0]));
  zone.addEventListener('click', () => input.click());
  input.addEventListener('change', e => handleAudioFile(e.target.files[0]));

  clearBtn.onclick = clearAudio;
  newAnalysisBtn.onclick = clearAudio;
  analyzeBtn.onclick = analyzeAudioFile;
  downloadBtn.onclick = downloadAudioReport;
}

function handleAudioFile(file) {
  if (!file) return;
  if (!file.type.startsWith('audio/')) { showToast('Invalid File', 'Please select an audio file.', 'danger'); return; }
  if (file.size > 100 * 1024 * 1024) { showToast('File Too Large', 'Maximum size is 100MB.', 'danger'); return; }

  audioFile = file;
  const zone = $('#audioUploadZone');
  const preview = $('#audioPreview');
  const previewMedia = $('#audioPreviewMedia');
  const previewName = $('#audioPreviewName');
  const previewSize = $('#audioPreviewSize');
  const previewDuration = $('#audioPreviewDuration');

  zone.classList.add('has-file');
  preview.style.display = 'block';
  previewMedia.src = URL.createObjectURL(file);
  previewName.textContent = file.name;
  previewSize.textContent = formatBytes(file.size);
  previewMedia.onloadedmetadata = () => { previewDuration.textContent = formatDuration(previewMedia.duration); };
}

function clearAudio() {
  audioFile = null;
  $('#audioUploadZone').classList.remove('has-file', 'drag-active');
  $('#audioFileInput').value = '';
  $('#audioPreview').style.display = 'none';
  $('#audioPreviewMedia').src = '';
  $('#audioResults').style.display = 'block';
  $('#audioResultsContent').style.display = 'none';
}

async function analyzeAudioFile() {
  if (!audioFile) { showToast('No File', 'Please select an audio file first.', 'warning'); return; }

  const analyzeBtn = $('#btnAnalyzeAudio');
  const progress = $('#audioUploadProgress');
  const bar = $('#audioUploadBar');
  const results = $('#audioResults');
  const resultsContent = $('#audioResultsContent');

  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<i data-lucide="loader" class="icon-sm animate-spin"></i> Analyzing...';
  progress.style.display = 'block';
  results.style.display = 'none';
  resultsContent.style.display = 'none';

  let prog = 0;
  const progInterval = setInterval(() => { prog = Math.min(90, prog + Math.random() * 10); bar.style.width = prog + '%'; }, 200);

  try {
    const data = await analyzeFile(audioFile);
    clearInterval(progInterval);
    bar.style.width = '100%';

    displayAudioResults(data);
    showToast('Analysis Complete', `${getVerdictLabel(data.verdict)} · ${formatPercent(data.fake_probability)}`, data.verdict === 'high-risk' ? 'danger' : 'success');

    const historyItem = {
      filename: audioFile.name,
      type: 'audio',
      verdict: data.verdict,
      probability: data.fake_probability ? Math.round(data.fake_probability * 10000) / 100 : 0,
      confidence: data.confidence?.score || null,
      created: new Date().toISOString(),
      data,
    };
    commitHistory([historyItem, ...state.history]);
    renderDashboardStats();
    renderRecentActivity();
    renderDetectionBreakdown();
  } catch (e) {
    clearInterval(progInterval);
    showToast('Analysis Failed', e.message, 'danger');
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.innerHTML = '<i data-lucide="play" class="icon-sm"></i> Analyze';
    progress.style.display = 'none';
    bar.style.width = '0%';
  }
}

function displayAudioResults(data) {
  const results = $('#audioResults');
  const resultsContent = $('#audioResultsContent');

  results.style.display = 'none';
  resultsContent.style.display = 'block';

  const prob = data.fake_probability || 0;
  const quality = data.audio?.quality || {};

  // Update score
  $('#audioScoreValue').textContent = formatPercent(prob, 1);
  $('#audioScoreFill').style.width = `${prob * 100}%`;

  // Update quality
  const voiceActivity = quality.voice_activity_ratio || 0;
  $('#audioQualityValue').textContent = formatPercent(voiceActivity);
  $('#audioQualityFill').style.width = `${voiceActivity * 100}%`;

  // Details
  $('#audioDuration').textContent = data.audio?.duration ? formatDuration(data.audio.duration) : '--';
  $('#audioVoiceActivity').textContent = formatPercent(voiceActivity);
  $('#audioSNR').textContent = quality.snr_estimate_db !== undefined ? `${quality.snr_estimate_db.toFixed(1)} dB` : '--';
  $('#audioConfidence').textContent = data.confidence ? `${data.confidence.score}% (${data.confidence.label})` : '--';

  // Render segment chart
  renderAudioSegmentChart(data.audio?.chunks || []);
}

async function renderAudioSegmentChart(chunks) {
  const ctx = $('#audioSegmentChart')?.getContext('2d');
  const Chart = await getChart();
  if (!ctx || !Chart || !chunks.length) return;

  if (state.charts.audioSegment) state.charts.audioSegment.destroy();

  const labels = chunks.map((c, i) => `Seg ${i+1}`);
  const scores = chunks.map(c => {
    const pred = c.predictions?.find(p => p.label.toLowerCase().includes('fake'));
    return pred ? pred.score * 100 : 0;
  });
  const quality = chunks.map(c => (c.quality?.voice_activity_ratio || 0) * 100);

  state.charts.audioSegment = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'Manipulation %', data: scores, backgroundColor: 'rgba(255,71,87,0.7)', borderColor: 'var(--danger)', borderWidth: 1, yAxisID: 'y' },
        { label: 'Voice Activity %', data: quality, backgroundColor: 'rgba(0,212,255,0.3)', borderColor: 'var(--accent-cyan)', borderWidth: 1, yAxisID: 'y1', type: 'line', fill: false, tension: 0.3 },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { type: 'linear', position: 'left', min: 0, max: 100, title: { display: true, text: 'Manipulation %', color: 'var(--text-muted)' }, grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)' } },
        y1: { type: 'linear', position: 'right', min: 0, max: 100, display: false },
        x: { grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)' } }
      },
      plugins: { legend: { labels: { color: 'var(--text-secondary)' } } }
    }
  });
}

function downloadAudioReport() {
  showToast('Report', 'Report download initiated', 'info');
}

// ============================================
// Live Monitor Page
// ============================================
function initLivePage() {
  if (initialized.has("live")) return;
  initialized.add("live");
  // Initialize live page state
  setupLiveEventListeners();
  updateLiveUI('disconnected');
}

function setupLiveEventListeners() {
  // Video controls
  $('#btnCamera')?.addEventListener('click', () => startVideo('camera'));
  $('#btnScreen')?.addEventListener('click', () => startVideo('screen'));
  $('#btnStopVideo')?.addEventListener('click', stopVideo);
  $('#sidebarCamera')?.addEventListener('click', () => startVideo('camera'));
  $('#sidebarScreen')?.addEventListener('click', () => startVideo('screen'));
  $('#headerStartBtn')?.addEventListener('click', startSession);
  $('#headerStopBtn')?.addEventListener('click', stopSession);
  $('#sidebarStart')?.addEventListener('click', startSession);
  $('#sidebarStop')?.addEventListener('click', stopSession);

  // Audio controls
  $('#btnMic')?.addEventListener('click', startAudio);
  $('#btnStartAudio')?.addEventListener('click', startAudio);
  $('#btnStopMic')?.addEventListener('click', stopAudio);
  $('#btnStopAudio')?.addEventListener('click', stopAudio);
  $('#sidebarMic')?.addEventListener('click', startAudio);

  // Session controls
  $('#btnDownloadSession')?.addEventListener('click', downloadSessionReport);
  $('#btnDownloadLiveReport')?.addEventListener('click', downloadSessionReport);
  $('#btnNewSession')?.addEventListener('click', () => { $('#sessionSummaryCard').classList.add('hidden'); updateLiveUI('disconnected'); });
  $('#btnClearTimeline')?.addEventListener('click', () => { $('#detectionTimeline').innerHTML = ''; });

  // Settings toggles
  $('#toggleAudioAnalysis')?.addEventListener('change', e => { state.liveAudioEnabled = e.target.checked; });
  $('#toggleFaceBoxes')?.addEventListener('change', e => { state.liveFaceBoxes = e.target.checked; updateFaceBoxesVisibility(); });
  $('#toggleAlerts')?.addEventListener('change', e => { state.liveAlertsEnabled = e.target.checked; });

  // Default settings
  state.liveAudioEnabled = true;
  state.liveFaceBoxes = true;
  state.liveAlertsEnabled = true;
}

let ws = null;
let videoMedia = null;
let audioContext = null;
let audioAnalyser = null;
let audioStream = null;
let animationFrameId = null;
let sessionStartTime = null;
let sessionTimer = null;

function updateLiveUI(status) {
  // status: disconnected, connecting, connected, session_active
  const isConnected = status === 'connected' || status === 'session_active';
  const isSession = status === 'session_active';

  $('#videoFeedStatus').textContent = isConnected ? 'Active' : 'Waiting';
  $('#videoFeedStatus').className = `badge ${isConnected ? 'badge-success' : 'badge-muted'}`;
  $('#audioFeedStatus').textContent = isConnected ? 'Active' : 'Waiting';
  $('#audioFeedStatus').className = `badge ${isConnected ? 'badge-purple' : 'badge-muted'}`;
  $('#connectionStatus').textContent = isConnected ? 'Connected' : 'Disconnected';
  $('#connectionStatus').className = `badge ${isConnected ? 'badge-success' : 'badge-muted'}`;

  $('#btnCamera').disabled = isConnected;
  $('#btnScreen').disabled = isConnected;
  $('#btnStopVideo').disabled = !isConnected;
  $('#btnMic').disabled = isConnected;
  $('#btnStartAudio').disabled = isConnected;
  $('#btnStopMic').disabled = !isConnected;
  $('#btnStopAudio').disabled = !isConnected;
  $('#sidebarStart').disabled = isSession;
  $('#sidebarStop').disabled = !isSession;
  $('#headerStartBtn').disabled = isSession;
  $('#headerStopBtn').disabled = !isSession;

  if (isSession && !sessionStartTime) {
    sessionStartTime = Date.now();
    sessionTimer = setInterval(updateSessionDuration, 1000);
  } else if (!isSession && sessionTimer) {
    clearInterval(sessionTimer);
    sessionTimer = null;
    sessionStartTime = null;
  }

  $('#pageSubtitle').textContent = isSession
    ? `Session active — ${formatDuration((Date.now() - sessionStartTime) / 1000)}`
    : isConnected
      ? 'Inputs connected — Click "Start Session" to begin analysis'
      : 'Configure inputs and start real-time deepfake detection';
}

function updateSessionDuration() {
  if (!sessionStartTime) return;
  const duration = Math.floor((Date.now() - sessionStartTime) / 1000);
  $('#sidebarDuration').textContent = formatDuration(duration);
  $('#pageSubtitle').textContent = `Session active — ${formatDuration(duration)}`;
}

async function startVideo(type) {
  try {
    const stream = type === 'screen'
      ? await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false })
      : await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' }, audio: false });

    videoMedia = $('#videoMedia');
    videoMedia.srcObject = stream;
    state.videoStream = stream;

    $('#videoOverlay').style.display = 'none';
    $('#videoDetections').style.display = 'block';

    // Wait for video to play
    await videoMedia.play();

    // Setup face detection overlay
    setupFaceDetectionOverlay();

    connectWebSocket();
    updateLiveUI('connected');
    showToast('Video Started', `${type === 'screen' ? 'Screen share' : 'Camera'} active`, 'success');
  } catch (e) {
    showToast('Video Error', e.message, 'danger');
  }
}

function stopVideo() {
  if (state.videoStream) {
    state.videoStream.getTracks().forEach(t => t.stop());
    state.videoStream = null;
  }
  if (videoMedia) {
    videoMedia.srcObject = null;
  }
  $('#videoOverlay').style.display = 'flex';
  $('#videoDetections').style.display = 'none';
  disconnectWebSocket();
  updateLiveUI('disconnected');
  showToast('Video Stopped', 'Video feed disconnected', 'info');
}

async function startAudio() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true }, video: false });
    audioStream = stream;
    state.audioStream = stream;

    // Setup Web Audio API for visualization
    audioContext = new AudioContext();
    const source = audioContext.createMediaStreamSource(stream);
    audioAnalyser = audioContext.createAnalyser();
    audioAnalyser.fftSize = 256;
    source.connect(audioAnalyser);

    $('#audioFeedStatus').textContent = 'Active';
    $('#audioFeedStatus').className = 'badge badge-purple';

    animateAudioLevel();
    showToast('Audio Started', 'Microphone active', 'success');
  } catch (e) {
    showToast('Audio Error', e.message, 'danger');
  }
}

function stopAudio() {
  if (audioStream) {
    audioStream.getTracks().forEach(t => t.stop());
    audioStream = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
    audioAnalyser = null;
  }
  $('#audioFeedStatus').textContent = 'Waiting';
  $('#audioFeedStatus').className = 'badge badge-muted';
  $('#audioLevelBar').style.width = '0%';
  $('#audioLevelText').textContent = '-60 dB';
  showToast('Audio Stopped', 'Microphone disconnected', 'info');
}

function animateAudioLevel() {
  if (!audioAnalyser) return;

  const dataArray = new Uint8Array(audioAnalyser.frequencyBinCount);
  audioAnalyser.getByteFrequencyData(dataArray);

  // Calculate RMS
  let sum = 0;
  for (let i = 0; i < dataArray.length; i++) sum += dataArray[i] * dataArray[i];
  const rms = Math.sqrt(sum / dataArray.length);
  const db = rms > 0 ? 20 * Math.log10(rms / 255) : -60;

  const levelPercent = Math.max(0, Math.min(100, (db + 60) / 60 * 100));
  $('#audioLevelBar').style.width = `${levelPercent}%`;
  $('#audioLevelText').textContent = `${db.toFixed(0)} dB`;

  // Voice activity
  const vad = db > -40 ? 100 : db > -50 ? 50 : 0;
  $('#audioVAD').textContent = `${vad}%`;
  $('#audioRMS').textContent = `${db.toFixed(0)} dB`;

  animationFrameId = requestAnimationFrame(animateAudioLevel);
}

function connectWebSocket() {
  const wsUrl = `${API_BASE.replace(/^http/, 'ws')}/live`;
  ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    ws.send(JSON.stringify({ type: 'start', window_seconds: 3 }));
    ws.send(JSON.stringify({ type: 'config', alert_threshold: 0.75 }));
  };

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      handleLiveMessage(msg);
    } catch (e) {
      console.error('WS parse error', e);
    }
  };

  ws.onerror = (e) => {
    console.error('WS error', e);
    showToast('Connection Error', 'Live connection failed', 'danger');
  };

  ws.onclose = () => {
    console.log('WS closed');
    if (state.videoStream) {
      // Attempt reconnect
      setTimeout(connectWebSocket, 3000);
    }
  };
}

function disconnectWebSocket() {
  if (ws) {
    ws.close();
    ws = null;
  }
}

function handleLiveMessage(msg) {
  switch (msg.type) {
    case 'ready':
      break;
    case 'window_queued':
      break;
    case 'result':
      updateLiveResults(msg);
      break;
    case 'alert':
      handleLiveAlert(msg);
      break;
    case 'session_end':
      handleSessionEnd(msg);
      break;
    case 'error':
      showToast('Live Error', msg.message, 'danger');
      break;
  }
}

function updateLiveResults(msg) {
  const windowNum = msg.window;
  const videoScore = msg.video_score;
  const audioScore = msg.audio_score;
  const combinedScore = msg.combined_score;
  const alert = msg.alert;
  const faceDetected = msg.face_detected;

  // Update score panels
  if (videoScore !== null && videoScore !== undefined) {
    $('#scoreVideo').textContent = formatPercent(videoScore);
    $('#fillVideo').style.width = `${videoScore * 100}%`;
    $('#videoWindowCount').textContent = `Window: ${windowNum}`;
    $('#videoWindowCount').className = 'badge badge-primary';
  }

  if (audioScore !== null && audioScore !== undefined) {
    $('#scoreAudio').textContent = formatPercent(audioScore);
    $('#fillAudio').style.width = `${audioScore * 100}%`;
    $('#audioWindowCount').textContent = `Window: ${windowNum}`;
    $('#audioWindowCount').className = 'badge badge-purple';
  }

  if (combinedScore !== null && combinedScore !== undefined) {
    $('#scoreCombined').textContent = formatPercent(combinedScore);
    $('#fillCombined').style.width = `${combinedScore * 100}%`;
    $('#combinedWindowCount').textContent = `Window: ${windowNum}`;

    // Update session average
    updateSessionAverage(combinedScore);
  }

  // Add to timeline
  addTimelineEntry({
    window: windowNum,
    timestamp: Date.now(),
    video_score: videoScore,
    audio_score: audioScore,
    combined_score: combinedScore,
    alert,
    face_detected: faceDetected,
  });

  // Update sidebar stats
  $('#sidebarWindows').textContent = windowNum;
  if (combinedScore >= 0.75) {
    const alerts = parseInt($('#sidebarAlerts').textContent) + 1;
    $('#sidebarAlerts').textContent = alerts;
  }
}

function updateSessionAverage(score) {
  // Simple running average for display
  const current = parseFloat($('#scoreSessionAvg').textContent) || 0;
  const count = parseInt($('#sidebarWindows').textContent) || 1;
  const avg = ((current * (count - 1)) + score) / count;
  $('#scoreSessionAvg').textContent = formatPercent(avg);
  $('#fillSessionAvg').style.width = `${avg * 100}%`;
}

function addTimelineEntry(entry) {
  const timeline = $('#detectionTimeline');
  const item = document.createElement('div');
  item.className = `timeline-item ${entry.alert ? 'alert' : ''}`;

  const time = new Date(entry.timestamp).toLocaleTimeString();
  const videoScore = entry.video_score !== null ? formatPercent(entry.video_score) : '--';
  const audioScore = entry.audio_score !== null ? formatPercent(entry.audio_score) : '--';
  const combinedScore = entry.combined_score !== null ? formatPercent(entry.combined_score) : '--';

  item.innerHTML = `
    <div class="timeline-marker" style="background:${entry.alert ? 'var(--danger)' : 'var(--accent-cyan)'}; border-color:${entry.alert ? 'var(--danger)' : 'var(--accent-cyan)'};"></div>
    <div class="timeline-time">${time}</div>
    <div class="timeline-content">
      <strong>Window ${entry.window}</strong>
      <div class="flex gap-4 mt-1 text-xs">
        <span class="text-danger">Video: ${videoScore}</span>
        <span class="text-purple">Audio: ${audioScore}</span>
        <span class="font-bold ${entry.combined_score >= 0.75 ? 'text-danger' : entry.combined_score >= 0.45 ? 'text-warning' : 'text-success'}">Combined: ${combinedScore}</span>
        ${entry.face_detected ? '<span class="text-success">👁 Face</span>' : '<span class="text-muted">No Face</span>'}
      </div>
    </div>
  `;

  timeline.insertBefore(item, timeline.firstChild);

  // Limit timeline entries
  while (timeline.children.length > 50) timeline.removeChild(timeline.lastChild);
}

function handleLiveAlert(msg) {
  if (!state.liveAlertsEnabled) return;

  $('#alertBadge').classList.remove('hidden');
  setTimeout(() => $('#alertBadge').classList.add('hidden'), 10000);

  showToast('⚠ High Risk Alert', msg.message, 'danger');
}

function handleSessionEnd(msg) {
  const summary = msg.summary;
  showSessionSummary(summary);
}

function showSessionSummary(summary) {
  $('#sessionSummaryCard').classList.remove('hidden');
  $('#detectionTimeline').innerHTML = '';

  $('#sessionSummaryGrid').innerHTML = `
    <div class="summary-item">
      <div class="summary-value">${summary.session_duration}s</div>
      <div class="summary-label">Duration</div>
    </div>
    <div class="summary-item">
      <div class="summary-value">${summary.total_windows}</div>
      <div class="summary-label">Windows</div>
    </div>
    <div class="summary-item">
      <div class="summary-value ${summary.total_alerts > 0 ? 'text-danger' : ''}">${summary.total_alerts}</div>
      <div class="summary-label">Alerts</div>
    </div>
    <div class="summary-item">
      <div class="summary-value">${summary.video_avg_score !== null ? formatPercent(summary.video_avg_score) : '--'}</div>
      <div class="summary-label">Avg Video</div>
    </div>
    <div class="summary-item">
      <div class="summary-value">${summary.audio_avg_score !== null ? formatPercent(summary.audio_avg_score) : '--'}</div>
      <div class="summary-label">Avg Audio</div>
    </div>
    <div class="summary-item">
      <div class="summary-value">${summary.combined_avg_score !== null ? formatPercent(summary.combined_avg_score) : '--'}</div>
      <div class="summary-label">Avg Combined</div>
    </div>
  `;

  // Full timeline
  const fullTimeline = $('#sessionFullTimeline');
  fullTimeline.innerHTML = summary.timeline.map(w => `
    <div class="timeline-item ${w.alert ? 'alert' : ''}">
      <div class="timeline-marker" style="background:${w.alert ? 'var(--danger)' : 'var(--accent-cyan)'}; border-color:${w.alert ? 'var(--danger)' : 'var(--accent-cyan)'};"></div>
      <div class="timeline-time">${w.timestamp}s</div>
      <div class="timeline-content">
        <strong>Window ${w.window}</strong>
        <div class="flex gap-4 mt-1 text-xs">
          <span class="${w.video_score !== null ? (w.video_score >= 0.75 ? 'text-danger' : w.video_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Video: ${w.video_score !== null ? formatPercent(w.video_score) : '--'}</span>
          <span class="${w.audio_score !== null ? (w.audio_score >= 0.75 ? 'text-danger' : w.audio_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Audio: ${w.audio_score !== null ? formatPercent(w.audio_score) : '--'}</span>
          <span class="font-bold ${w.combined_score !== null ? (w.combined_score >= 0.75 ? 'text-danger' : w.combined_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Combined: ${w.combined_score !== null ? formatPercent(w.combined_score) : '--'}</span>
        </div>
      </div>
    </div>
  `).join('');

  // Save session to history
  const historyItem = {
    filename: `Live Session ${new Date().toLocaleString()}`,
    type: 'live',
    verdict: summary.combined_avg_score >= 0.75 ? 'high-risk' : summary.combined_avg_score >= 0.45 ? 'suspicious' : 'low-risk',
    probability: summary.combined_avg_score ? Math.round(summary.combined_avg_score * 10000) / 100 : 0,
    confidence: null,
    created: new Date().toISOString(),
    data: { summary },
  };
  commitHistory([historyItem, ...state.history]);
}

async function startSession() {
  if (!state.videoStream && !state.audioStream) {
    showToast('No Input', 'Start camera, screen share, or microphone first.', 'warning');
    return;
  }
  updateLiveUI('session_active');
  showToast('Session Started', 'Real-time analysis active', 'success');
}

async function stopSession() {
  if (ws) {
    ws.send(JSON.stringify({ type: 'stop' }));
  }
  // Session end handled by handleSessionEnd
}

function downloadSessionReport() {
  showToast('Report', 'Session report download initiated', 'info');
}

function updateFaceBoxesVisibility() {
  $('#videoDetections').style.display = state.liveFaceBoxes ? 'block' : 'none';
}

function setupFaceDetectionOverlay() {
  // Face detection boxes would be drawn based on backend results
  // This is a placeholder for canvas-based overlay
}

// ============================================
// History Page
// ============================================
function renderHistory() {
  const tbody = $('#historyTableBody');
  const empty = $('#historyEmpty');
  const history = state.history;

  if (!history.length) {
    tbody.innerHTML = '';
    empty.classList.remove('hidden');
    return;
  }

  empty.classList.add('hidden');
  tbody.innerHTML = history.map((item, idx) => `
    <tr class="history-row" data-index="${idx}">
      <td><strong>${escapeHtml(item.filename)}</strong></td>
      <td><span class="badge badge-${item.type === 'video' ? 'primary' : item.type === 'audio' ? 'purple' : 'warning'}">${item.type}</span></td>
      <td><span class="history-verdict ${getVerdictClass(item.verdict)}">${getVerdictLabel(item.verdict)}</span></td>
      <td><span class="history-score font-mono">${formatPercent(item.probability / 100)}</span></td>
      <td>${item.confidence !== null ? `${item.confidence}%` : '--'}</td>
      <td>${new Date(item.created).toLocaleString()}</td>
      <td>
        <button class="btn btn-ghost btn-sm view-report" data-index="${idx}" aria-label="View report"><i data-lucide="eye" class="icon-xs"></i></button>
        <button class="btn btn-ghost btn-sm delete-history" data-index="${idx}" aria-label="Delete"><i data-lucide="trash-2" class="icon-xs"></i></button>
      </td>
    </tr>
  `).join('');

  // Event delegation
  tbody.onclick = (e) => {
    const viewBtn = e.target.closest('.view-report');
    const delBtn = e.target.closest('.delete-history');
    if (viewBtn) viewReport(parseInt(viewBtn.dataset.index));
    if (delBtn) deleteHistoryItem(parseInt(delBtn.dataset.index));
  };

  refreshIcons();
}

function viewReport(index) {
  const item = state.history[index];
  if (!item) return;

  const reportCard = $('#reportCard');
  reportCard.style.display = 'block';
  showPage('reports');

  $('#reportFileName').textContent = item.filename;
  $('#reportGenerated').textContent = `Generated on ${new Date(item.created).toLocaleString()}`;
  $('#reportVerdict').innerHTML = `<span class="history-verdict ${getVerdictClass(item.verdict)}">${getVerdictLabel(item.verdict)}</span>`;
  $('#reportScore').textContent = formatPercent(item.probability / 100);
  $('#reportConfidence').textContent = item.confidence !== null ? `${item.confidence}%` : 'Not available';
  $('#reportType').textContent = item.type.charAt(0).toUpperCase() + item.type.slice(1);

  // Video grid
  const videoGrid = $('#reportVideoGrid');
  if (item.data?.video) {
    const v = item.data.video;
    videoGrid.innerHTML = `
      <div class="report-field"><span class="report-field-label">Frames Analyzed</span><span class="report-field-value">${v.frames_analyzed || '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Faces Detected</span><span class="report-field-value">${v.frames_with_faces !== undefined ? v.frames_with_faces : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Duration</span><span class="report-field-value">${v.duration ? formatDuration(v.duration) : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Preprocessing</span><span class="report-field-value">${v.preprocessing || 'Full Frame'}</span></div>
      <div class="report-field"><span class="report-field-label">Model</span><span class="report-field-value">${v.model || '--'}</span></div>
    `;
  } else {
    videoGrid.innerHTML = '<p class="text-muted">No video analysis</p>';
  }

  // Audio grid
  const audioGrid = $('#reportAudioGrid');
  if (item.data?.audio) {
    const a = item.data.audio;
    const q = a.quality || {};
    audioGrid.innerHTML = `
      <div class="report-field"><span class="report-field-label">Duration</span><span class="report-field-value">${a.duration ? formatDuration(a.duration) : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Voice Activity</span><span class="report-field-value">${q.voice_activity_ratio !== undefined ? formatPercent(q.voice_activity_ratio) : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">SNR Estimate</span><span class="report-field-value">${q.snr_estimate_db !== undefined ? q.snr_estimate_db.toFixed(1) + ' dB' : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Clipping Ratio</span><span class="report-field-value">${q.clipping_ratio !== undefined ? (q.clipping_ratio * 100).toFixed(2) + '%' : '--'}</span></div>
      <div class="report-field"><span class="report-field-label">Model</span><span class="report-field-value">${a.model || '--'}</span></div>
    `;
  } else {
    audioGrid.innerHTML = '<p class="text-muted">No audio analysis</p>';
  }
}

function deleteHistoryItem(index) {
  showModal('Delete Analysis', `Delete "${state.history[index].filename}"?`, () => {
    state.history.splice(index, 1);
    saveHistory(state.history);
    renderHistory();
    renderDashboardStats();
    renderRecentActivity();
    renderDetectionBreakdown();
    showToast('Deleted', 'Analysis removed from history', 'success');
  }, 'Delete', 'btn-danger');
}

$('#btnClearHistory')?.addEventListener('click', () => {
  showModal('Clear History', 'Delete all analysis history? This cannot be undone.', () => {
    state.history = [];
    clearHistory();
    renderHistory();
    renderDashboardStats();
    renderRecentActivity();
    renderDetectionBreakdown();
    showToast('Cleared', 'History cleared', 'success');
  }, 'Clear All', 'btn-danger');
});

$('#btnPrintReport')?.addEventListener('click', () => window.print());

// ============================================
// Performance Page
// ============================================
async function initPerformancePage() {
  if (initialized.has("performance")) return;
  initialized.add("performance");
  try {
    // Fetch metrics from backend
    const res = await fetch(`${API_BASE}/metrics`);
    if (res.ok) {
      const metrics = await res.json();
      renderPerformanceMetrics(metrics);
    } else {
      // Use static data from training
      renderStaticPerformanceMetrics();
    }
  } catch (e) {
    renderStaticPerformanceMetrics();
  }
}

function renderStaticPerformanceMetrics() {
  $('#perfAccuracy').textContent = '72.34%';
  $('#perfF1Fake').textContent = '68.64%';
  $('#perfRecallFake').textContent = '83.96%';
  $('#perfRocAuc').textContent = '79.63%';

  // Training chart
  renderTrainingChart();
  renderConfusionMatrix();
  renderVideoLevelMetrics();
  renderDatasetInfo();
  renderClassificationReport();
}

async function renderTrainingChart() {
  const ctx = $('#trainingChart')?.getContext('2d');
  const Chart = await getChart();
  if (!ctx || !Chart) return;

  if (state.charts.training) state.charts.training.destroy();

  state.charts.training = new Chart(ctx, {
    type: 'line',
    data: {
      labels: ['Epoch 1', 'Epoch 2', 'Epoch 3', 'Epoch 4', 'Epoch 5'],
      datasets: [
        { label: 'Train Loss', data: [0.489, 0.235, 0.161, 0.131, 0.112], borderColor: 'var(--accent-cyan)', backgroundColor: 'rgba(0,212,255,0.1)', tension: 0.3, fill: true, yAxisID: 'y' },
        { label: 'Val F1 (Fake)', data: [55.7, 66.8, 66.2, 69.0, 68.9], borderColor: 'var(--danger)', backgroundColor: 'rgba(255,71,87,0.1)', tension: 0.3, fill: true, yAxisID: 'y1' },
        { label: 'Val ROC-AUC', data: [70.0, 75.5, 77.3, 79.2, 79.9], borderColor: 'var(--success)', backgroundColor: 'rgba(0,230,118,0.1)', tension: 0.3, fill: true, yAxisID: 'y1' },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        y: { type: 'linear', position: 'left', min: 0, max: 1, title: { display: true, text: 'Loss', color: 'var(--text-muted)' }, grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)', callback: v => v.toFixed(2) } },
        y1: { type: 'linear', position: 'right', min: 0, max: 100, title: { display: true, text: 'Percentage', color: 'var(--text-muted)' }, grid: { color: 'transparent' }, ticks: { color: 'var(--text-muted)', callback: v => v + '%' } },
        x: { grid: { color: 'var(--border-subtle)' }, ticks: { color: 'var(--text-muted)' } }
      },
      plugins: { legend: { labels: { color: 'var(--text-secondary)' } } }
    }
  });
}

async function renderConfusionMatrix() {
  const ctx = $('#confusionMatrixChart')?.getContext('2d');
  const Chart = await getChart();
  if (!ctx || !Chart) return;

  if (state.charts.confusion) state.charts.confusion.destroy();

  state.charts.confusion = new Chart(ctx, {
    // Grouped bars avoid the chartjs-matrix plugin dependency.
    type: 'bar',
    data: {
      labels: ['Actual: Real', 'Actual: Fake'],
      datasets: [
        {
          label: 'Predicted Real',
          data: [290, 78],
          backgroundColor: 'rgba(0, 212, 255, 0.65)',
          borderColor: 'var(--accent-cyan)',
          borderWidth: 1,
        },
        {
          label: 'Predicted Fake',
          data: [188, 402],
          backgroundColor: 'rgba(255, 71, 87, 0.65)',
          borderColor: 'var(--danger)',
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: true,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { labels: { color: 'var(--text-secondary)' } },
        tooltip: {
          callbacks: {
            label: (item) => `${item.dataset.label}: ${item.raw} frames`,
          },
        },
      },
      scales: {
        x: {
          title: { display: true, text: 'Actual class', color: 'var(--text-secondary)' },
          ticks: { color: 'var(--text-secondary)' },
          grid: { color: 'var(--border-subtle)' },
        },
        y: {
          title: { display: true, text: 'Frames', color: 'var(--text-secondary)' },
          ticks: { color: 'var(--text-secondary)' },
          grid: { color: 'var(--border-subtle)' },
          beginAtZero: true,
        },
      },
    },
  });
}

function renderVideoLevelMetrics() {
  const container = $('#videoLevelMetrics');
  container.innerHTML = `
    <div class="detail-item">
      <div class="detail-value">60</div>
      <div class="detail-label">Test Videos</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">71.7%</div>
      <div class="detail-label">Video Accuracy</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">68.3%</div>
      <div class="detail-label">Video Macro F1</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">81.7%</div>
      <div class="detail-label">Video Fake Recall</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">78.2%</div>
      <div class="detail-label">Video ROC-AUC</div>
    </div>
  `;
}

function renderDatasetInfo() {
  const container = $('#datasetInfo');
  container.innerHTML = `
    <div class="detail-item">
      <div class="detail-value">FF++ c23</div>
      <div class="detail-label">Dataset</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">YuNet Aligned</div>
      <div class="detail-label">Preprocessing</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">Source-Disjoint</div>
      <div class="detail-label">Split Strategy</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">8 frames/video</div>
      <div class="detail-label">Sampling</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">4 Methods</div>
      <div class="detail-label">Manipulations</div>
    </div>
    <div class="detail-item">
      <div class="detail-value">~958 Frames</div>
      <div class="detail-label">Test Frames</div>
    </div>
  `;
}

function renderClassificationReport() {
  $('#classificationReport').textContent = `              precision    recall  f1-score   support

         fake     0.6819    0.8396    0.7526       480
         real     0.7902    0.6067    0.6864       478

     accuracy                         0.7234       958
    macro avg     0.7360    0.7231    0.7195       958
weighted avg     0.7359    0.7234    0.7195       958`;
}

// ============================================
// Utility Functions
// ============================================
function formatBytes(bytes) {
  if (bytes === 0) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// ============================================
// Initialization
// ============================================
async function init() {
  // Page navigation from hash
  const hash = window.location.hash.slice(1);
  if (hash && $(`panel-${hash}`)) {
    state.currentPage = hash;
  }

  // Bind navigation
  $$('[data-page]').forEach(el => {
    el.addEventListener('click', () => {
      const page = el.dataset.page;
      if (page) showPage(page);
    });
  });

  // Mobile sidebar toggle
  $('.sidebar-toggle')?.addEventListener('click', () => {
    $('.app-sidebar').classList.toggle('collapsed');
  });

  // Sidebar overlay click
  $('.sidebar-overlay')?.addEventListener('click', () => {
    $('.app-sidebar').classList.remove('open');
    $('.sidebar-overlay').classList.remove('visible');
  });

  // Mobile menu button (if needed)
  // ...

  // User dropdown
  $('.user-menu')?.addEventListener('click', (e) => {
    if (e.target.closest('.user-avatar')) {
      $('.user-menu').classList.toggle('open');
    }
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.user-menu')) $('.user-menu').classList.remove('open');
  });

  // Initial page load
  showPage(state.currentPage);

  // Health polling
  await pollHealth();
  setInterval(pollHealth, 30000);

  // Global error handler
  window.addEventListener('error', (e) => {
    console.error('Global error:', e.error);
  });

  window.addEventListener('unhandledrejection', (e) => {
    console.error('Unhandled rejection:', e.reason);
  });

  console.log('UNMASKD Dashboard initialized');
}

// Start when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}

// Export for debugging
window.UnmaskdApp = { state, showToast, showPage, showModal };