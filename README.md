# UNMASKD

**Real-Time Audio and Video Deepfake Detection System** — a research prototype.

UNMASKD estimates whether uploaded or live media shows signs of manipulation. It
combines a frame-level video classifier with an audio classifier and reports both
modalities separately, plus a fused estimate and a confidence measure.

> **Not forensic-grade.** Results are probabilistic estimates from models trained
> on specific datasets. They can be wrong, can be evaded, and must not be used as
> the sole basis for a decision about a person or a recording.

---

## Features

**Detection**
- Video: EfficientNet-B0 over sampled frames, with optional YuNet face detection
  and 5-point alignment matching the training preprocessing.
- Audio: Hugging Face audio classifier over 5-second chunks, with voice-activity
  detection, silence handling, and quality metrics (RMS, peak, clipping, SNR).
- Separate `video_score` and `audio_score`, plus a confidence-weighted fused score.
- Explicit **inconclusive** result when no model produced usable labels.
- Live mode: webcam, microphone, and screen capture over WebSocket with overlapping
  windows, a bounded async queue, per-window alerts, a timeline, and a session report.

**Platform**
- FastAPI backend with structured JSON logging, request IDs, rate limiting,
  concurrency limits, CORS allowlist, and WebSocket origin validation.
- Premium dark dashboard (charcoal/midnight blue, cyan/violet accents) with
  drag-and-drop uploads, gauges, timelines, and charts.
- Docker image with a non-root user and a health check.
- 49 automated tests plus GitHub Actions CI (tests + container smoke test).

---

## Architecture

```
browser (ES modules)
  static/js/api.js      network + error normalisation
  static/js/store.js    localStorage history (summaries only)
  static/js/app.js      dashboard, upload, results, history, reports, metrics
  static/js/live.js     capture, WebSocket, timeline, session summary
        │  POST /analyze (multipart)      WS /live (JSON + binary WebM)
        ▼
FastAPI  backend/main.py
  ├─ upload validation (extension, size cap, temp dir, auto-cleanup)
  ├─ asyncio.to_thread inference, semaphore-bounded
  ├─ analyze_video  → OpenCV frames → YuNet align (optional) → EfficientNet-B0
  ├─ analyze_audio  → librosa → VAD/quality → HF audio pipeline
  ├─ fake_probability / model_confidence / _combine
  └─ classify → low-risk | suspicious | high-risk | inconclusive
        │
        ▼
training/  prepare_ffpp.py (source-disjoint splits + YuNet alignment)
           train_video.py  (AMP, early stopping, LR schedule, video-level eval)
           Unmaskd_Aligned_Colab.ipynb
```

### Preprocessing parity

`training/prepare_ffpp.py` and `backend/face_detection.py` use the same YuNet
landmarks, the same 5 target points, and the same 224×224 output. The checkpoint
records `preprocessing.type`; the backend reads it and only applies alignment when
the checkpoint was trained that way, otherwise it falls back to full frames.

### Fusion

`_combine()` weights each modality by `confidence × input quality` (face-detection
rate for video, voice-activity ratio for audio) instead of fixed 0.4/0.6 weights.
`model_confidence` reports frame/chunk agreement, not calibrated accuracy.

---

## Install (Windows / PowerShell)

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>.

Audio extraction uses the bundled FFmpeg installed with backend requirements, or a
system `ffmpeg` on `PATH`. The YuNet model downloads on first startup; set `UNMASKD_SKIP_MODEL_DOWNLOAD=1` to run without it
(face alignment is then disabled and full frames are used).

### Configuration

Copy `.env.example` to `.env` and adjust. Key variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ALLOWED_ORIGINS` | empty | Comma-separated exact browser origins |
| `MAX_UPLOAD_MB` | `50` | Upload size cap |
| `LIVE_MAX_MB` | `12` | Per-window WebSocket cap |
| `MAX_CONCURRENT_INFERENCE` | `2` | Concurrent analyses |
| `LIVE_ALERT_THRESHOLD` | `0.75` | Live alert score |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
| `UNMASKD_SKIP_MODEL_DOWNLOAD` | `0` | Skip YuNet download (offline/CI) |

---

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Dashboard HTML |
| `GET` | `/health` | Status, CUDA, models, face detector |
| `GET` | `/metrics` | Training metrics from the latest checkpoint |
| `POST` | `/analyze` | Multipart `file`; returns verdict + per-modality scores |
| `WS` | `/live` | Live windows (JSON control + binary WebM) |
| `GET` | `/live.html`, `/privacy.html`, `/terms.html` | Static pages |

`POST /analyze` response (abridged):

```json
{
  "filename": "clip.mp4",
  "verdict": "suspicious",
  "fake_probability": 0.512,
  "video_score": 0.512,
  "audio_score": null,
  "conclusive": true,
  "confidence": { "score": 61.2, "label": "moderate" },
  "errors": [],
  "note": "Research prototype..."
}
```

Errors use standard HTTP status codes; `detail` is a string (or an array of
validation objects for 422).

---

## Training

```bash
# 1. Download YuNet
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o yunet.onnx

# 2. Prepare aligned frames (FF++ c23, official access required)
python training/prepare_ffpp.py --dataset-root /path/to/FF_Dataset \
  --output-dir training/data --face-model yunet.onnx --frames-per-video 8

# 3. Train
python training/train_video.py --data-dir training/data --epochs 15 --patience 3
```

Or run `training/Unmaskd_Aligned_Colab.ipynb` on a GPU runtime. The notebook clones
this branch, prepares data from Google Drive, trains, and exports artifacts to Drive.
It does not download restricted datasets or deploy a checkpoint.

Splits are **source-disjoint**: connected components over FF++ `target_source` IDs
keep every derivative of a source video in one split, and the manifest is verified
for leakage before training.

---

## Tests

```powershell
python -m pip install -r tests/requirements.txt
python -m pytest tests -q
```

Tests run fully offline (`UNMASKD_SKIP_MODEL_DOWNLOAD=1`, `HF_HUB_OFFLINE=1`) and
stub model inference. Coverage: split integrity, face preprocessing, checkpoint
compatibility, audio analysis, API validation, WebSocket protocol, frontend wiring.

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.11 and builds the Docker
image, then smoke-tests `/health`.

---

## Docker

```bash
docker build -f backend/Dockerfile -t unmaskd-api .
docker run -p 8000:8000 -e ALLOWED_ORIGINS=http://localhost:8000 unmaskd-api
```

The image runs as a non-root user, installs ffmpeg, and includes a `HEALTHCHECK`.

---

## Limitations

- **Not calibrated.** Confidence measures agreement across samples, not accuracy.
- **Dataset bias.** Trained on FF++ c23; cross-dataset generalisation is unverified.
- **Frame sampling.** 4–16 frames per video; fast or localised manipulation can be missed.
- **Compression / low light / blur / low resolution** degrade accuracy; live capture is
  especially affected.
- **Audio model labels vary.** The default model emits `AIVoice`/`HumanVoice`; other
  models may use different label sets, which yields an inconclusive result rather than
  a guess.
- **Live audio is not analysed.** The browser sends video windows only; microphone
  capture drives the level meter but is not streamed for inference.
- **No native meeting-platform integration.** Screen sharing works through the browser's
  `getDisplayMedia`; there is no Zoom/Meet/Teams API integration.
- **No auth or multi-tenant isolation.** Intended for local or trusted-network research use.

---

## License

MIT. See repository history for prior commits.