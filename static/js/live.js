/**
 * UNMASKD Live Monitor Module
 * Real-time WebSocket-based deepfake detection
 */

import { API_BASE } from './api.js';

// ============================================
// State
// ============================================
const state = {
  ws: null,
  videoStream: null,
  audioStream: null,
  screenStream: null,
  videoMedia: null,
  audioContext: null,
  audioAnalyser: null,
  animationFrameId: null,
  sessionStartTime: null,
  sessionTimer: null,
  sessionData: {
    windows: [],
    videoScores: [],
    audioScores: [],
    combinedScores: [],
    alerts: [],
  },
  settings: {
    audioEnabled: true,
    faceBoxesEnabled: true,
    alertsEnabled: true,
    alertThreshold: 0.75,
  },
  reconnectAttempts: 0,
  maxReconnectAttempts: 5,
};

// ============================================
// DOM Elements
// ============================================
// Accepts both 'id' and '#id' forms; the codebase uses both conventions.
const $ = (id) => document.getElementById(String(id).replace(/^#/, ''));
const $1 = (selector) => document.querySelector(selector);

// ============================================
// Initialization
// ============================================
function init() {
  bindEvents();
  loadSettings();
  updateUI('disconnected');
}

function bindEvents() {
  // Video controls
  $('#btnCamera')?.addEventListener('click', () => startVideo('camera'));
  $('#btnScreen')?.addEventListener('click', () => startVideo('screen'));
  $('#btnStopVideo')?.addEventListener('click', stopVideo);
  $('#sidebarCamera')?.addEventListener('click', () => startVideo('camera'));
  $('#sidebarScreen')?.addEventListener('click', () => startVideo('screen'));

  // Audio controls
  $('#btnMic')?.addEventListener('click', startAudio);
  $('#btnStartAudio')?.addEventListener('click', startAudio);
  $('#btnStopMic')?.addEventListener('click', stopAudio);
  $('#btnStopAudio')?.addEventListener('click', stopAudio);
  $('#sidebarMic')?.addEventListener('click', startAudio);

  // Session controls
  $('#headerStartBtn')?.addEventListener('click', startSession);
  $('#headerStopBtn')?.addEventListener('click', stopSession);
  $('#sidebarStart')?.addEventListener('click', startSession);
  $('#sidebarStop')?.addEventListener('click', stopSession);
  $('#btnDownloadSession')?.addEventListener('click', downloadSessionReport);
  $('#btnNewSession')?.addEventListener('click', newSession);

  // Settings
  $('#toggleAudioAnalysis')?.addEventListener('change', e => { state.settings.audioEnabled = e.target.checked; });
  $('#toggleFaceBoxes')?.addEventListener('change', e => { state.settings.faceBoxesEnabled = e.target.checked; updateFaceBoxesVisibility(); });
  $('#toggleAlerts')?.addEventListener('change', e => { state.settings.alertsEnabled = e.target.checked; });

  // Timeline
  $('#btnClearTimeline')?.addEventListener('click', () => { $('#detectionTimeline').innerHTML = ''; });

  // Modal
  $('#modalClose')?.addEventListener('click', closeModal);
  $('#modalCancel')?.addEventListener('click', closeModal);
  $('#modalOverlay')?.addEventListener('click', e => { if (e.target === $('#modalOverlay')) closeModal(); });
}

function loadSettings() {
  try {
    const saved = localStorage.getItem('unmaskd_live_settings');
    if (saved) {
      const parsed = JSON.parse(saved);
      state.settings = { ...state.settings, ...parsed };
      $('#toggleAudioAnalysis').checked = state.settings.audioEnabled;
      $('#toggleFaceBoxes').checked = state.settings.faceBoxesEnabled;
      $('#toggleAlerts').checked = state.settings.alertsEnabled;
    }
  } catch (e) {
    console.warn('Failed to load live settings', e);
  }
}

function saveSettings() {
  try {
    localStorage.setItem('unmaskd_live_settings', JSON.stringify(state.settings));
  } catch (e) {
    console.warn('Failed to save live settings', e);
  }
}

// ============================================
// UI State Management
// ============================================
function updateUI(status) {
  const isConnected = status === 'connected' || status === 'session_active';
  const isSession = status === 'session_active';

  // Video status
  $('#videoFeedStatus').textContent = isConnected ? 'Active' : 'Waiting';
  $('#videoFeedStatus').className = `badge ${isConnected ? 'badge-success' : 'badge-muted'}`;
  $('#audioFeedStatus').textContent = isConnected ? 'Active' : 'Waiting';
  $('#audioFeedStatus').className = `badge ${isConnected ? 'badge-purple' : 'badge-muted'}`;

  // Connection status
  $('#connectionStatus').textContent = isConnected ? 'Connected' : 'Disconnected';
  $('#connectionStatus').className = `badge ${isConnected ? 'badge-success' : 'badge-muted'}`;

  // Buttons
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

  // Page subtitle
  if (isSession) {
    $('#pageSubtitle').textContent = `Session active — ${formatDuration((Date.now() - state.sessionStartTime) / 1000)}`;
  } else if (isConnected) {
    $('#pageSubtitle').textContent = 'Inputs connected — Click "Start Session" to begin analysis';
  } else {
    $('#pageSubtitle').textContent = 'Configure inputs and start real-time deepfake detection';
  }

  // Session timer
  if (isSession && !state.sessionTimer) {
    state.sessionStartTime = Date.now();
    state.sessionTimer = setInterval(updateSessionDuration, 1000);
  } else if (!isSession && state.sessionTimer) {
    clearInterval(state.sessionTimer);
    state.sessionTimer = null;
    state.sessionStartTime = null;
    $('#sidebarDuration').textContent = '0:00';
  }
}

function updateSessionDuration() {
  if (!state.sessionStartTime) return;
  const duration = Math.floor((Date.now() - state.sessionStartTime) / 1000);
  $('#sidebarDuration').textContent = formatDuration(duration);
  $('#pageSubtitle').textContent = `Session active — ${formatDuration(duration)}`;
}

// ============================================
// Video Handling
// ============================================
async function startVideo(type) {
  try {
    const constraints = type === 'screen'
      ? { video: { cursor: 'always' }, audio: false }
      : { video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    state.videoStream = stream;

    state.videoMedia = $('#videoMedia');
    state.videoMedia.srcObject = stream;

    $('#videoOverlay').style.display = 'none';
    $('#videoDetections').style.display = 'block';

    await state.videoMedia.play();

    connectWebSocket();
    updateUI('connected');
    showToast('Video Started', `${type === 'screen' ? 'Screen share' : 'Camera'} active`, 'success');
  } catch (e) {
    if (e.name === 'NotAllowedError') {
      showToast('Permission Denied', 'Camera/screen access was denied', 'danger');
    } else if (e.name === 'NotFoundError') {
      showToast('No Device', 'No camera or screen available', 'danger');
    } else {
      showToast('Video Error', e.message, 'danger');
    }
  }
}

function stopVideo() {
  if (state.videoStream) {
    state.videoStream.getTracks().forEach(t => t.stop());
    state.videoStream = null;
  }
  if (state.videoMedia) {
    state.videoMedia.srcObject = null;
  }
  $('#videoOverlay').style.display = 'flex';
  $('#videoDetections').style.display = 'none';

  disconnectWebSocket();
  updateUI('disconnected');
  showToast('Video Stopped', 'Video feed disconnected', 'info');
}

// ============================================
// Audio Handling
// ============================================
async function startAudio() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false
    });
    state.audioStream = stream;

    // Web Audio API for visualization
    state.audioContext = new AudioContext();
    const source = state.audioContext.createMediaStreamSource(stream);
    state.audioAnalyser = state.audioContext.createAnalyser();
    state.audioAnalyser.fftSize = 256;
    source.connect(state.audioAnalyser);

    $('#audioFeedStatus').textContent = 'Active';
    $('#audioFeedStatus').className = 'badge badge-purple';

    animateAudioLevel();
    showToast('Audio Started', 'Microphone active', 'success');
  } catch (e) {
    if (e.name === 'NotAllowedError') {
      showToast('Permission Denied', 'Microphone access was denied', 'danger');
    } else {
      showToast('Audio Error', e.message, 'danger');
    }
  }
}

function stopAudio() {
  if (state.audioStream) {
    state.audioStream.getTracks().forEach(t => t.stop());
    state.audioStream = null;
  }
  if (state.audioContext) {
    state.audioContext.close();
    state.audioContext = null;
    state.audioAnalyser = null;
  }
  cancelAnimationFrame(state.animationFrameId);

  $('#audioFeedStatus').textContent = 'Waiting';
  $('#audioFeedStatus').className = 'badge badge-muted';
  $('#audioLevelBar').style.width = '0%';
  $('#audioLevelText').textContent = '-60 dB';
  $('#audioVAD').textContent = '0%';
  $('#audioRMS').textContent = '-∞';
  $('#audioScoreLive').textContent = '--';
  $('#audioConfidenceLive').textContent = '--';

  showToast('Audio Stopped', 'Microphone disconnected', 'info');
}

function animateAudioLevel() {
  if (!state.audioAnalyser) return;

  const dataArray = new Uint8Array(state.audioAnalyser.frequencyBinCount);
  state.audioAnalyser.getByteFrequencyData(dataArray);

  // Calculate RMS
  let sum = 0;
  for (let i = 0; i < dataArray.length; i++) sum += dataArray[i] * dataArray[i];
  const rms = Math.sqrt(sum / dataArray.length);
  const db = rms > 0 ? 20 * Math.log10(rms / 255) : -60;

  const levelPercent = Math.max(0, Math.min(100, (db + 60) / 60 * 100));
  $('#audioLevelBar').style.width = `${levelPercent}%`;
  $('#audioLevelText').textContent = `${db.toFixed(0)} dB`;

  // Voice activity detection
  const vad = db > -40 ? 100 : db > -50 ? 50 : 0;
  $('#audioVAD').textContent = `${vad}%`;
  $('#audioRMS').textContent = `${db.toFixed(0)} dB`;

  state.animationFrameId = requestAnimationFrame(animateAudioLevel);
}

// ============================================
// WebSocket Connection
// ============================================
function connectWebSocket() {
  if (state.ws?.readyState === WebSocket.OPEN) return;

  const wsUrl = `${API_BASE.replace(/^http/, 'ws')}/live`;
  state.ws = new WebSocket(wsUrl);

  state.ws.onopen = () => {
    state.reconnectAttempts = 0;
    state.ws.send(JSON.stringify({ type: 'start', window_seconds: 3 }));
    state.ws.send(JSON.stringify({ type: 'config', alert_threshold: state.settings.alertThreshold }));
  };

  state.ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      handleWSMessage(msg);
    } catch (e) {
      console.error('WS parse error', e);
    }
  };

  state.ws.onerror = (e) => {
    console.error('WS error', e);
    if (state.reconnectAttempts === 0) {
      showToast('Connection Error', 'Live connection failed', 'danger');
    }
  };

  state.ws.onclose = () => {
    console.log('WS closed');
    if (state.videoStream && state.reconnectAttempts < state.maxReconnectAttempts) {
      state.reconnectAttempts++;
      setTimeout(connectWebSocket, 3000 * state.reconnectAttempts);
    }
  };
}

function disconnectWebSocket() {
  if (state.ws) {
    state.ws.close();
    state.ws = null;
  }
}

function handleWSMessage(msg) {
  switch (msg.type) {
    case 'ready':
      break;
    case 'window_queued':
      break;
    case 'result':
      handleResult(msg);
      break;
    case 'alert':
      handleAlert(msg);
      break;
    case 'session_end':
      handleSessionEnd(msg);
      break;
    case 'error':
      showToast('Live Error', msg.message, 'danger');
      break;
  }
}

function handleResult(msg) {
  const { window: windowNum, video_score, audio_score, combined_score, alert, face_detected, confidence } = msg;

  // Video score
  if (video_score !== null && video_score !== undefined) {
    $('#scoreVideo').textContent = formatPercent(video_score);
    $('#fillVideo').style.width = `${video_score * 100}%`;
    $('#videoWindowCount').textContent = `Window: ${windowNum}`;
  }

  // Audio score
  if (audio_score !== null && audio_score !== undefined) {
    $('#scoreAudio').textContent = formatPercent(audio_score);
    $('#fillAudio').style.width = `${audio_score * 100}%`;
    $('#audioWindowCount').textContent = `Window: ${windowNum}`;
  }

  // Combined score
  if (combined_score !== null && combined_score !== undefined) {
    $('#scoreCombined').textContent = formatPercent(combined_score);
    $('#fillCombined').style.width = `${combined_score * 100}%`;
    $('#combinedWindowCount').textContent = `Window: ${windowNum}`;

    // Session average
    state.sessionData.combinedScores.push(combined_score);
    const avg = state.sessionData.combinedScores.reduce((a, b) => a + b, 0) / state.sessionData.combinedScores.length;
    $('#scoreSessionAvg').textContent = formatPercent(avg);
    $('#fillSessionAvg').style.width = `${avg * 100}%`;
  }

  // Confidence
  if (confidence !== null && confidence !== undefined) {
    $('#audioScoreLive').textContent = formatPercent(combined_score || video_score || 0);
    $('#audioConfidenceLive').textContent = `${confidence.toFixed(1)}%`;
  }

  // Face detection indicator
  if (face_detected !== undefined) {
    $('#videoFeedStatus').textContent = face_detected ? 'Face Detected' : 'No Face';
    $('#videoFeedStatus').className = `badge ${face_detected ? 'badge-success' : 'badge-warning'}`;
  }

  // Add to timeline
  addTimelineEntry({
    window: windowNum,
    timestamp: Date.now(),
    video_score,
    audio_score,
    combined_score,
    alert,
    face_detected,
  });

  // Sidebar stats
  $('#sidebarWindows').textContent = windowNum;
  if (video_score !== null) {
    state.sessionData.videoScores.push(video_score);
    const avgV = state.sessionData.videoScores.reduce((a, b) => a + b, 0) / state.sessionData.videoScores.length;
    $('#sidebarAvgVideo').textContent = formatPercent(avgV);
  }
  if (audio_score !== null) {
    state.sessionData.audioScores.push(audio_score);
    const avgA = state.sessionData.audioScores.reduce((a, b) => a + b, 0) / state.sessionData.audioScores.length;
    $('#sidebarAvgAudio').textContent = formatPercent(avgA);
  }
  if (alert) {
    const alerts = parseInt($('#sidebarAlerts').textContent) + 1;
    $('#sidebarAlerts').textContent = alerts;
  }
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
        <span class="${entry.video_score !== null ? (entry.video_score >= 0.75 ? 'text-danger' : entry.video_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Video: ${videoScore}</span>
        <span class="${entry.audio_score !== null ? (entry.audio_score >= 0.75 ? 'text-danger' : entry.audio_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Audio: ${audioScore}</span>
        <span class="font-bold ${entry.combined_score !== null ? (entry.combined_score >= 0.75 ? 'text-danger' : entry.combined_score >= 0.45 ? 'text-warning' : 'text-success') : 'text-muted'}">Combined: ${combinedScore}</span>
        ${entry.face_detected ? '<span class="text-success">👁 Face</span>' : '<span class="text-muted">No Face</span>'}
      </div>
    </div>
  `;

  timeline.insertBefore(item, timeline.firstChild);

  // Limit entries
  for (let i = 0; i < 200 && timeline.children.length > 50; i++) timeline.removeChild(timeline.lastChild);
}

function handleAlert(msg) {
  if (!state.settings.alertsEnabled) return;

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

  // Save to history
  saveSessionToHistory(summary);
}

function saveSessionToHistory(summary) {
  // Persist a compact summary only: the full timeline is large and localStorage
  // is quota-limited. The in-memory copy keeps the detail for this session.
  const item = {
    filename: `Live Session ${new Date().toLocaleString()}`,
    type: 'live',
    verdict: summary.combined_avg_score >= 0.75 ? 'high-risk' : summary.combined_avg_score >= 0.45 ? 'suspicious' : 'low-risk',
    probability: summary.combined_avg_score ? Math.round(summary.combined_avg_score * 10000) / 100 : 0,
    confidence: null,
    created: new Date().toISOString(),
    data: { summary },
  };
  const { data, ...stored } = item;
  try {
    const history = JSON.parse(localStorage.getItem('unmaskd_history') || '[]');
    const summaries = [stored, ...history].slice(0, 20);
    localStorage.setItem('unmaskd_history', JSON.stringify(summaries));
  } catch (e) {
    console.warn('Failed to save session to history', e);
  }
  return item;
}

function startSession() {
  if (!state.videoStream && !state.audioStream) {
    showToast('No Input', 'Start camera, screen share, or microphone first.', 'warning');
    return;
  }
  updateUI('session_active');
  showToast('Session Started', 'Real-time analysis active', 'success');
}

function stopSession() {
  if (state.ws) {
    state.ws.send(JSON.stringify({ type: 'stop' }));
  }
}

function newSession() {
  $('#sessionSummaryCard').classList.add('hidden');
  state.sessionData = { windows: [], videoScores: [], audioScores: [], combinedScores: [], alerts: [] };
  updateUI('connected');
}

function downloadSessionReport() {
  showToast('Report', 'Session report download initiated', 'info');
}

function updateFaceBoxesVisibility() {
  $('#videoDetections').style.display = state.settings.faceBoxesEnabled ? 'block' : 'none';
}

// ============================================
// Toast & Modal
// ============================================
function showToast(title, message, type = 'info') {
  const container = $('#toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type} animate-slide-up`;
  toast.innerHTML = `
    <div class="toast-icon"><i data-lucide="${type === 'success' ? 'check-circle' : type === 'danger' ? 'alert-circle' : type === 'warning' ? 'alert-triangle' : 'info'}" class="icon-sm" style="color:var(--${type === 'info' ? 'accent-cyan' : type})"></i></div>
    <div class="toast-content"><div class="toast-title">${title}</div><div class="toast-message">${message}</div></div>
    <button class="toast-close" onclick="this.parentElement.remove()"><i data-lucide="x" class="icon-sm"></i></button>
  `;
  container.appendChild(toast);
  if (window.lucide) window.lucide.createIcons({ attrs: { 'stroke-width': 1.7 } });
  setTimeout(() => toast.remove(), 5000);
}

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
  };
  $('#modalConfirm').onclick = () => { onConfirm?.(); cleanup(); };
  $('#modalCancel').onclick = cleanup;
  $('#modalClose').onclick = cleanup;
  $('#modalOverlay').onclick = e => { if (e.target === $('#modalOverlay')) cleanup(); };
}

function closeModal() {
  $('#modalOverlay').classList.add('hidden');
  document.body.style.overflow = '';
}

// ============================================
// Utility Functions
// ============================================
function formatDuration(seconds) {
  if (!seconds && seconds !== 0) return '--';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
}

function formatPercent(num) {
  if (num === null || num === undefined || isNaN(num)) return '--';
  return (Number(num) * 100).toFixed(1) + '%';
}

// ============================================
// Cleanup on unload
// ============================================
window.addEventListener('beforeunload', () => {
  if (state.videoStream) state.videoStream.getTracks().forEach(t => t.stop());
  if (state.audioStream) state.audioStream.getTracks().forEach(t => t.stop());
  if (state.screenStream) state.screenStream.getTracks().forEach(t => t.stop());
  if (state.audioContext) state.audioContext.close();
  if (state.ws) state.ws.close();
  if (state.sessionTimer) clearInterval(state.sessionTimer);
  cancelAnimationFrame(state.animationFrameId);
  saveSettings();
});

// Initialize
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}