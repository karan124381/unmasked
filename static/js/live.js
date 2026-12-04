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
  mediaRecorder: null,
  recordingTimer: null,
  sessionRequested: false,
  sessionStopping: false,
  windowSeconds: 3,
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
  $('#toggleAudioAnalysis')?.addEventListener('change', e => { state.settings.audioEnabled = e.currentTarget.checked; syncSettingSwitch(e.currentTarget); saveSettings(); });
  $('#toggleFaceBoxes')?.addEventListener('change', e => { state.settings.faceBoxesEnabled = e.currentTarget.checked; syncSettingSwitch(e.currentTarget); updateFaceBoxesVisibility(); saveSettings(); });
  $('#toggleAlerts')?.addEventListener('change', e => { state.settings.alertsEnabled = e.currentTarget.checked; syncSettingSwitch(e.currentTarget); saveSettings(); });

  // Timeline
  $('#btnClearTimeline')?.addEventListener('click', () => { $('#detectionTimeline').innerHTML = ''; });

  // Modal
  $('#modalClose')?.addEventListener('click', closeModal);
  $('#modalCancel')?.addEventListener('click', closeModal);
  $('#modalOverlay')?.addEventListener('click', e => { if (e.target === $('#modalOverlay')) closeModal(); });
}

function syncSettingSwitch(input) {
  input.nextElementSibling?.setAttribute("aria-checked", String(input.checked));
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
  const hasVideo = Boolean(state.videoStream || state.screenStream);
  const hasAudio = Boolean(state.audioStream);

  $('#videoFeedStatus').textContent = hasVideo ? (isSession ? 'Sampling' : 'Ready') : 'Waiting';
  $('#videoFeedStatus').className = `badge ${hasVideo ? 'badge-success' : 'badge-muted'}`;
  $('#audioFeedStatus').textContent = hasAudio ? (isSession ? 'Sampling' : 'Ready') : 'Waiting';
  $('#audioFeedStatus').className = `badge ${hasAudio ? 'badge-success' : 'badge-muted'}`;
  $('#connectionStatus').textContent = isSession ? 'Analyzing' : isConnected ? 'Inputs ready' : 'Disconnected';
  $('#connectionStatus').className = `badge ${isConnected ? 'badge-success' : 'badge-muted'}`;

  $('#btnCamera').disabled = isSession || hasVideo;
  $('#btnScreen').disabled = isSession || hasVideo;
  $('#btnStopVideo').disabled = !hasVideo;
  $('#btnMic').disabled = isSession || hasAudio;
  $('#btnStartAudio').disabled = isSession || hasAudio;
  $('#btnStopMic').disabled = !hasAudio;
  $('#btnStopAudio').disabled = !hasAudio;
  $('#sidebarStart').disabled = isSession || (!hasVideo && !hasAudio);
  $('#headerStartBtn').disabled = isSession || (!hasVideo && !hasAudio);
  $('#sidebarStop').disabled = !isSession;
  $('#headerStopBtn').disabled = !isSession;

  if (isSession) {
    $('#pageSubtitle').textContent = `Session active — ${formatDuration((Date.now() - state.sessionStartTime) / 1000)} · first result follows the next ${state.windowSeconds}s sample`;
  } else if (isConnected) {
    $('#pageSubtitle').textContent = 'Inputs connected. Start a session to send short samples for analysis.';
  } else {
    $('#pageSubtitle').textContent = 'Choose an input to begin a live review. Results are model signals, not proof.';
  }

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
    const stream = type === 'screen'
      ? await navigator.mediaDevices.getDisplayMedia({ video: { cursor: 'always' }, audio: false })
      : await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });

    if (type === 'screen') state.screenStream = stream;
    else state.videoStream = stream;
    state.videoMedia = $('#videoMedia');
    state.videoMedia.srcObject = stream;
    $('#videoOverlay').style.display = 'none';
    $('#videoDetections').style.display = state.settings.faceBoxesEnabled ? 'block' : 'none';
    await state.videoMedia.play();
    stream.getVideoTracks()[0]?.addEventListener('ended', () => {
      if (type === 'screen') state.screenStream = null;
      else state.videoStream = null;
      if (!state.videoStream && !state.screenStream) {
        $('#videoMedia').srcObject = null;
        $('#videoOverlay').style.display = 'flex';
        $('#videoDetections').style.display = 'none';
        if (state.sessionRequested && !state.audioStream) stopSession();
        else updateUI(state.sessionRequested ? 'session_active' : state.audioStream ? 'connected' : 'disconnected');
      }
    }, { once: true });

    updateUI(state.sessionRequested ? 'session_active' : 'connected');
    showToast(type === 'screen' ? 'Screen ready' : 'Camera ready', 'Start a session when you are ready to analyze.', 'success');
  } catch (e) {
    if (e.name === 'NotAllowedError') showToast('Permission denied', 'Camera or screen access was denied.', 'danger');
    else if (e.name === 'NotFoundError') showToast('No device', 'No camera or screen is available.', 'danger');
    else showToast('Video error', e.message, 'danger');
  }
}

function stopVideo() {
  const streams = [state.videoStream, state.screenStream].filter(Boolean);
  state.videoStream = null;
  state.screenStream = null;
  streams.forEach(stream => stream.getTracks().forEach(track => track.stop()));
  if (state.videoMedia) state.videoMedia.srcObject = null;
  $('#videoOverlay').style.display = 'flex';
  $('#videoDetections').style.display = 'none';
  if (state.sessionRequested && !state.audioStream) stopSession();
  else updateUI(state.sessionRequested ? 'session_active' : state.audioStream ? 'connected' : 'disconnected');
  showToast('Video stopped', 'Video input disconnected.', 'info');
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
    state.audioContext = new AudioContext();
    await state.audioContext.resume();
    const source = state.audioContext.createMediaStreamSource(stream);
    state.audioAnalyser = state.audioContext.createAnalyser();
    state.audioAnalyser.fftSize = 2048;
    source.connect(state.audioAnalyser);
    stream.getAudioTracks()[0]?.addEventListener('ended', () => {
      if (state.audioStream === stream) stopAudio();
    }, { once: true });
    animateAudioLevel();
    updateUI(state.sessionRequested ? 'session_active' : 'connected');
    showToast('Microphone ready', 'Start a session when you are ready to analyze.', 'success');
  } catch (e) {
    if (e.name === 'NotAllowedError') showToast('Permission denied', 'Microphone access was denied.', 'danger');
    else showToast('Audio error', e.message, 'danger');
  }
}

function stopAudio() {
  if (state.sessionRequested) stopSession();
  if (state.audioStream) state.audioStream.getTracks().forEach(track => track.stop());
  state.audioStream = null;
  if (state.audioContext) {
    state.audioContext.close();
    state.audioContext = null;
    state.audioAnalyser = null;
  }
  cancelAnimationFrame(state.animationFrameId);
  $('#audioFeedStatus').textContent = 'Waiting';
  $('#audioFeedStatus').className = 'badge badge-muted';
  $('#audioLevelBar').style.width = '0%';
  $('#audioLevelText').textContent = '— dBFS';
  $('#audioVAD').textContent = '0%';
  $('#audioRMS').textContent = '— dBFS';
  $('#audioScoreLive').textContent = '--';
  $('#audioConfidenceLive').textContent = '--';
  updateUI(state.videoStream || state.screenStream ? 'connected' : 'disconnected');
  showToast('Audio stopped', 'Microphone disconnected.', 'info');
}

function animateAudioLevel() {
  if (!state.audioAnalyser) return;
  const samples = new Float32Array(state.audioAnalyser.fftSize);
  state.audioAnalyser.getFloatTimeDomainData(samples);
  let sumSquares = 0;
  for (const sample of samples) sumSquares += sample * sample;
  const rms = Math.sqrt(sumSquares / samples.length);
  const dbfs = Math.max(-60, Math.min(0, 20 * Math.log10(Math.max(rms, 1e-6))));
  const levelPercent = Math.max(0, Math.min(100, ((dbfs + 60) / 60) * 100));
  $('#audioLevelBar').style.width = `${levelPercent}%`;
  const reading = `${dbfs.toFixed(0)} dBFS`;
  $('#audioLevelText').textContent = reading;
  $('#audioRMS').textContent = reading;
  $('#audioVAD').textContent = dbfs > -38 ? 'Active' : dbfs > -50 ? 'Low' : 'Quiet';
  state.animationFrameId = requestAnimationFrame(animateAudioLevel);
}

function currentCaptureTracks() {
  const videoStream = state.screenStream || state.videoStream;
  const tracks = videoStream ? videoStream.getVideoTracks().filter(track => track.readyState === 'live') : [];
  if (state.audioStream && state.settings.audioEnabled) {
    tracks.push(...state.audioStream.getAudioTracks().filter(track => track.readyState === 'live'));
  }
  return tracks;
}

function startCaptureWindow() {
  if (!state.sessionRequested || state.mediaRecorder || !state.ws || state.ws.readyState !== WebSocket.OPEN) return;
  const tracks = currentCaptureTracks();
  if (!tracks.length) {
    showToast('No active input', 'Choose a camera, screen, or microphone before starting.', 'warning');
    stopSession();
    return;
  }
  const hasVideo = tracks.some(track => track.kind === 'video');
  const hasAudio = tracks.some(track => track.kind === 'audio');
  const stream = new MediaStream(tracks);
  const candidates = hasVideo
    ? ['video/webm;codecs=vp8,opus', 'video/webm;codecs=vp9,opus', 'video/webm']
    : ['audio/webm;codecs=opus', 'audio/webm'];
  const mimeType = candidates.find(type => MediaRecorder.isTypeSupported(type));
  let recorder;
  try {
    recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  } catch (e) {
    showToast('Recording unavailable', 'This browser cannot create a supported WebM sample.', 'danger');
    stopSession();
    return;
  }
  const chunks = [];
  state.mediaRecorder = recorder;
  recorder.ondataavailable = event => { if (event.data?.size) chunks.push(event.data); };
  recorder.onerror = () => showToast('Capture error', 'The current media sample could not be recorded.', 'danger');
  recorder.onstop = () => {
    clearTimeout(state.recordingTimer);
    state.recordingTimer = null;
    if (state.mediaRecorder === recorder) state.mediaRecorder = null;
    const blob = new Blob(chunks, { type: recorder.mimeType || mimeType || 'video/webm' });
    if (blob.size && state.ws?.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: 'window', has_video: hasVideo, has_audio: hasAudio }));
      state.ws.send(blob);
    }
    if (state.sessionRequested) {
      state.recordingTimer = setTimeout(startCaptureWindow, 120);
    } else if (state.ws?.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: 'stop' }));
    }
  };
  recorder.start();
  state.recordingTimer = setTimeout(() => {
    if (recorder.state === 'recording') recorder.stop();
  }, Math.max(1000, state.windowSeconds * 1000));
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
    if (!state.sessionRequested) {
      state.ws.send(JSON.stringify({ type: 'stop' }));
      return;
    }
    state.ws.send(JSON.stringify({ type: 'start', window_seconds: state.windowSeconds }));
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
    if (state.mediaRecorder?.state === 'recording') {
      state.mediaRecorder.onstop = null;
      state.mediaRecorder.stop();
      state.mediaRecorder = null;
    }
    clearTimeout(state.recordingTimer);
    state.recordingTimer = null;
    if (state.sessionRequested && state.reconnectAttempts < state.maxReconnectAttempts) {
      state.reconnectAttempts++;
      setTimeout(connectWebSocket, 1500 * state.reconnectAttempts);
    } else if (state.sessionRequested) {
      state.sessionRequested = false;
      state.sessionStopping = false;
      updateUI(state.videoStream || state.screenStream || state.audioStream ? 'connected' : 'disconnected');
      showToast('Live connection lost', 'Could not reconnect to the analysis service.', 'danger');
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
      state.windowSeconds = Number(msg.config?.window_seconds) || state.windowSeconds;
      if (state.sessionRequested) startCaptureWindow();
      break;
    case 'window_queued':
      if (msg.has_video) $('#videoWindowCount').textContent = `Queued: ${msg.window}`;
      if (msg.has_audio) $('#audioWindowCount').textContent = `Queued: ${msg.window}`;
      $('#combinedWindowCount').textContent = `Queued: ${msg.window}`;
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
  const signal = !Number.isFinite(combined_score) ? 'none'
    : combined_score >= 0.75 ? 'high'
    : combined_score >= 0.45 ? 'uncertain' : 'low';
  $('#liveSignal').dataset.signal = signal;
  $('#liveSignalLabel').textContent = {
    none: 'No score available', low: 'Low signal',
    uncertain: 'Inconclusive', high: 'High signal'
  }[signal];
  const resultNote = $('#liveResultNote');
  const noteParts = [];
  if (msg.video_error) noteParts.push('Video sample received, but the video model could not analyze it.');
  if (msg.audio_error) noteParts.push(msg.audio_error === 'Audio scoring is disabled on this host'
    ? 'Audio scoring is unavailable on this hosting plan.'
    : msg.audio_error);
  if (audio_score != null) noteParts.push('Audio score is for this sample. The combined score uses the median of three consecutive audio samples when available.');
  if (video_score == null && audio_score == null && !noteParts.length) noteParts.push('This window produced no model scores. Check that a compatible model is available on the server.');
  resultNote.textContent = noteParts.join(' ');
  resultNote.classList.toggle('hidden', noteParts.length === 0);

  // Show each window independently and clear stale scores when a model is unavailable.
  if (typeof video_score === 'number' && Number.isFinite(video_score)) {
    $('#scoreVideo').textContent = formatPercent(video_score);
    $('#fillVideo').style.width = `${video_score * 100}%`;
    $('#videoWindowCount').textContent = `Window: ${windowNum}`;
  } else {
    $('#scoreVideo').textContent = '--';
    $('#fillVideo').style.width = '0%';
  }

  if (typeof audio_score === 'number' && Number.isFinite(audio_score)) {
    $('#scoreAudio').textContent = formatPercent(audio_score);
    $('#fillAudio').style.width = `${audio_score * 100}%`;
    $('#audioWindowCount').textContent = `Window: ${windowNum}`;
  } else {
    $('#scoreAudio').textContent = '--';
    $('#fillAudio').style.width = '0%';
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
  } else {
    $('#scoreCombined').textContent = '--';
    $('#fillCombined').style.width = '0%';
  }

  // Keep the audio monitor tied to the audio model, never the combined/video score.
  $('#audioScoreLive').textContent = typeof audio_score === 'number' && Number.isFinite(audio_score)
    ? formatPercent(audio_score)
    : (msg.audio_error ? 'Unavailable' : '--');
  $('#audioConfidenceLive').textContent = typeof msg.audio_confidence === 'number' && Number.isFinite(msg.audio_confidence)
    ? `${msg.audio_confidence.toFixed(1)}%`
    : '--';

  // Face detection indicator
  if (face_detected !== undefined && face_detected !== null) {
    $('#videoFeedStatus').textContent = face_detected ? 'Face detected' : 'No face found';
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
  state.sessionRequested = false;
  state.sessionStopping = false;
  state.mediaRecorder = null;
  clearTimeout(state.recordingTimer);
  state.recordingTimer = null;
  updateUI(state.videoStream || state.screenStream || state.audioStream ? 'connected' : 'disconnected');
  const summary = msg.summary;
  if (summary?.total_windows) showSessionSummary(summary);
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
  if (!state.videoStream && !state.screenStream && !state.audioStream) {
    showToast('No input', 'Start camera, screen share, or microphone first.', 'warning');
    return;
  }
  if (state.sessionRequested) return;
  state.sessionRequested = true;
  state.sessionStopping = false;
  state.sessionData = { windows: [], videoScores: [], audioScores: [], combinedScores: [], alerts: [] };
  state.sessionStartTime = Date.now();
  $('#detectionTimeline').innerHTML = '';
  $('#liveResultNote').classList.add('hidden');
  $('#sessionSummaryCard').classList.add('hidden');
  updateUI('session_active');
  connectWebSocket();
  showToast('Session started', 'A model result will appear after the first sample is analyzed.', 'success');
}

function stopSession() {
  if (!state.sessionRequested) return;
  state.sessionRequested = false;
  state.sessionStopping = true;
  if (state.recordingTimer) clearTimeout(state.recordingTimer);
  if (state.mediaRecorder?.state === 'recording') {
    state.mediaRecorder.stop();
  } else if (state.ws?.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: 'stop' }));
  }
  updateUI(state.videoStream || state.screenStream || state.audioStream ? 'connected' : 'disconnected');
}

function newSession() {
  $('#liveSignal').dataset.signal = 'none';
  $('#liveSignalLabel').textContent = 'Waiting for a score';
  $('#scoreCombined').textContent = '--';
  $('#fillCombined').style.width = '0%';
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
