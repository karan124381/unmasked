import asyncio
import json
import logging
import os
import re
import subprocess
import shutil
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, List

import cv2
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from torchvision import models, transforms
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

pipeline = None  # Loaded only if an enabled model actually needs it

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

from face_detection import get_face_detector, aligned_face, download_yunet_model, validate_model_exists

logger = logging.getLogger("unmaskd")

# Configure structured JSON logging
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, 'request_id'):
            log_data["request_id"] = record.request_id
        if hasattr(record, 'client_ip'):
            log_data["client_ip"] = record.client_ip
        for key in ("method", "path", "status_code", "duration_ms", "cf_ray"):
            if hasattr(record, key):
                log_data[key] = getattr(record, key)
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)

# Setup logging
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logging.basicConfig(level=log_level, handlers=[handler])

# Avoid excessive per-operation thread pools on small CPU instances.
torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "1"))))

# Rate limiter
limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])

AUDIO_MODEL = os.getenv("AUDIO_MODEL", "Hemgg/Deepfake-audio-detection")
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "Hemg/Deepfake-Detection")
MAX_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ENABLE_AUDIO_ANALYSIS = os.getenv("ENABLE_AUDIO_ANALYSIS", "true").strip().lower() in {"1", "true", "yes"}
ROOT_DIR = Path(__file__).resolve().parent.parent

# Face detection model
YUNET_MODEL_PATH = Path(os.getenv("YUNET_MODEL", str(ROOT_DIR / "backend" / "yunet.onnx")))

# Concurrency control
MAX_CONCURRENT_INFERENCE = int(os.getenv("MAX_CONCURRENT_INFERENCE", "2"))
inference_semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)

# Request ID middleware
request_id_counter = 0
request_id_lock = threading.Lock()

def get_request_id():
    global request_id_counter
    with request_id_lock:
        request_id_counter += 1
        return f"req_{request_id_counter}_{int(time.time() * 1000)}"

# Initialize face detector on startup (lazy loaded via get_face_detector)
_face_detector = None

def get_face_detector_instance():
    global _face_detector
    if _face_detector is None:
        _face_detector = get_face_detector(YUNET_MODEL_PATH)
    return _face_detector

app = FastAPI(title="Unmaskd Detection API", version="0.3.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

def allowed_origins():
    configured = [origin.strip().rstrip("/") for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()]
    deployed = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    return list(dict.fromkeys(configured + ([deployed] if deployed else [])))
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "static")), name="static")

NEXT_STATIC = ROOT_DIR / "frontend" / "out" / "_next" / "static"
if NEXT_STATIC.is_dir():
    app.mount("/_next/static", StaticFiles(directory=str(NEXT_STATIC)), name="next-static")

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = get_request_id()
    request.state.request_id = request_id
    request.state.client_ip = get_remote_address(request)
    start_time = time.time()

    # Log request
    logger.info("Request started", extra={"request_id": request_id, "client_ip": request.state.client_ip, "method": request.method, "path": request.url.path, "cf_ray": request.headers.get("cf-ray")})

    response = await call_next(request)

    process_time = time.time() - start_time
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{process_time:.4f}"

    logger.info("Request completed", extra={"request_id": request_id, "client_ip": request.state.client_ip, "status_code": response.status_code, "duration_ms": round(process_time * 1000, 2)})

    return response

@app.on_event("startup")
async def startup_event():
    """Initialize face detector and download YuNet model if needed."""
    global _face_detector

    if os.getenv("UNMASKD_SKIP_MODEL_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}:
        logger.info("Model download disabled by UNMASKD_SKIP_MODEL_DOWNLOAD; face alignment unavailable")
        return

    try:
        if not validate_model_exists(YUNET_MODEL_PATH):
            logger.info("YuNet model not found at %s, downloading...", YUNET_MODEL_PATH)
            success = download_yunet_model(YUNET_MODEL_PATH)
            if not success:
                logger.warning("Failed to download YuNet model. Face alignment will be unavailable.")
        _face_detector = get_face_detector(YUNET_MODEL_PATH)
        logger.info("Face detector initialized successfully")
    except Exception as e:
        logger.warning("Face detector initialization failed: %s", e)

_load_lock = threading.Lock()
_audio_pipe = None
_video_pipe = None
_local_video_model = None
_local_video_transform = None
_local_video_class_to_idx = None
_video_temperature = 1.0  # temperature scaling for calibration (1.0 = no scaling)
_video_calibrated = False

RELIABILITY_CHECKPOINT = "unmaskd_kaggle_frames_candidate.pt"
LOCAL_VIDEO_MODEL = os.getenv(
    "LOCAL_VIDEO_MODEL",
    str(ROOT_DIR / "training" / "checkpoints" / RELIABILITY_CHECKPOINT),
)


def _load_hf_pipeline():
    global pipeline
    if pipeline is None:
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError as exc:
            raise RuntimeError("Transformers is not installed") from exc
        pipeline = hf_pipeline
    return pipeline


def get_audio_pipe():
    global _audio_pipe
    with _load_lock:
        if _audio_pipe is None:
            _audio_pipe = _load_hf_pipeline()("audio-classification", model=AUDIO_MODEL, device=0 if torch.cuda.is_available() else -1)
        return _audio_pipe


def get_video_pipe():
    global _video_pipe
    with _load_lock:
        if _video_pipe is None:
            _video_pipe = _load_hf_pipeline()("image-classification", model=VIDEO_MODEL, device=0 if torch.cuda.is_available() else -1)
        return _video_pipe


_FAKE_LABELS = {
    "fake", "deepfake", "spoof", "spoofing", "synthetic", "generated", "manipulated",
    "ai", "aivoice", "aispeech", "aiaudio", "neural", "bot", "impostor",
}
_REAL_LABELS = {
    "real", "bonafide", "bona fide", "genuine", "authentic", "human", "humanvoice",
    "natural", "recorded", "notfake", "nonfake", "original",
}
_FAKE_PATTERN = re.compile(
    r"\b(fake|deepfake|spoof|synthetic|generated|manipulated|ai|neural|bot)\b"
)
_REAL_PATTERN = re.compile(
    r"\b(real|bona fide|bonafide|genuine|authentic|human|natural|recorded)\b"
)


def fake_probability(predictions):
    """Map model labels to a fake probability.

    Labels vary by model (``fake``/``real``, ``AIVoice``/``HumanVoice``,
    ``spoof``/``bona fide`` ...). Matching is done on a compact form first and
    then on word boundaries, so ``AIVoice`` is fake while ``said`` is not
    mistaken for ``ai``. Returns None when no label is recognised, which the API
    surfaces as an inconclusive result rather than a fabricated score.
    """
    fake = real = 0.0
    known = False
    for item in predictions:
        raw = str(item.get("label", "")).strip().lower()
        if not raw:
            continue
        score = float(item.get("score", 0.0))
        compact = re.sub(r"[^a-z0-9]+", "", raw)

        # Real/negated labels are checked first so "not fake" is not read as fake.
        if compact in _REAL_LABELS or _REAL_PATTERN.search(raw):
            real += score
            known = True
        elif compact in _FAKE_LABELS or _FAKE_PATTERN.search(raw):
            fake += score
            known = True

    if not known:
        return None
    total = fake + real
    return fake / total if total else None


def run_ffmpeg_extract_audio(src: str, dst: str):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe() if imageio_ffmpeg else shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is unavailable. Install the backend requirements or add FFmpeg to PATH.")
    result = subprocess.run(
        [ffmpeg, "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", dst],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
    )
    if result.returncode != 0:
        logger.error("ffmpeg failed: %s", result.stderr[-500:])
        raise RuntimeError("ffmpeg could not extract an audio track")


def audio_input_issue(y: np.ndarray, sr: int) -> Optional[str]:
    """Reject short, silent, or stationary single-tone inputs before model loading."""
    if len(y) < sr:
        return "Audio analysis needs at least one second of audio."
    sample = y[:150 * sr]
    if float(np.sqrt(np.mean(sample ** 2))) < 0.001:
        return "Audio analysis needs an audible speech sample."
    size = sr // 2
    frames = sample[:len(sample) // size * size].reshape(-1, size)
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(size), axis=1)) ** 2
    peaks = np.argmax(spectrum, axis=1)
    if np.ptp(peaks) <= 1:
        dominant = np.array([row[max(0, peak-2):peak+3].sum()
                             for row, peak in zip(spectrum, peaks)])
        if np.all(dominant / np.maximum(spectrum.sum(axis=1), 1e-20) > 0.995):
            return "Audio analysis needs speech. This sample is a steady tone."
    return None


def analyze_audio(path: str):
    try:
        info = sf.info(path)
    except RuntimeError:
        info = None
    if info and info.samplerate == 16000 and info.channels == 1:
        y, sr = sf.read(path, dtype="float32")
    else:
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "normalized.wav")
            run_ffmpeg_extract_audio(path, wav)
            y, sr = sf.read(wav, dtype="float32")
    if y.size == 0:
        raise ValueError("Audio track is empty")
    issue = audio_input_issue(y, sr)
    if issue:
        return {"available": False, "fake_probability": None, "error": issue,
                "duration": round(len(y) / sr, 2)}
    pipe = get_audio_pipe()

    # Audio quality assessment
    duration = len(y) / sr
    rms = float(np.sqrt(np.mean(y**2)))
    peak = float(np.max(np.abs(y)))
    clipping_ratio = float(np.sum(np.abs(y) > 0.99) / len(y))
    dynamic_range = 20 * np.log10(peak / (rms + 1e-10)) if rms > 0 else 0
    snr_estimate = 20 * np.log10(rms / (np.std(y) + 1e-10)) if np.std(y) > 0 else 0

    # Voice activity detection using energy-based VAD
    frame_length = int(0.025 * sr)  # 25ms frames
    hop_length = int(0.010 * sr)    # 10ms hop
    padded = np.pad(y, frame_length // 2)
    energy = np.concatenate(([0.0], np.cumsum(padded ** 2, dtype=np.float64)))
    starts = np.arange(0, len(padded) - frame_length + 1, hop_length)
    rms_frames = np.sqrt((energy[starts + frame_length] - energy[starts]) / frame_length)
    energy_threshold = np.median(rms_frames) * 0.5
    voiced_frames = rms_frames > energy_threshold
    voice_activity_ratio = float(np.mean(voiced_frames))

    # Segment into chunks (5 seconds each, max 30 chunks = 150 seconds)
    chunk_len = 5 * sr
    chunks = []
    for start in range(0, len(y), chunk_len):
        chunk = y[start:start + chunk_len]
        if len(chunk) >= int(1.0 * sr):  # At least 1 second
            chunks.append((start / sr, min((start + len(chunk)) / sr, duration), chunk))

    if not chunks:
        chunks = [(0.0, duration, y)]

    scores, details = [], []
    for start, end, chunk in chunks[:30]:
        # Per-chunk quality
        chunk_rms = float(np.sqrt(np.mean(chunk**2)))
        chunk_peak = float(np.max(np.abs(chunk)))
        chunk_clipping = float(np.sum(np.abs(chunk) > 0.99) / len(chunk))

        preds = pipe({"array": chunk, "sampling_rate": sr}, top_k=None)
        fp = fake_probability(preds)
        detail = {
            "start": round(start, 2),
            "end": round(end, 2),
            "predictions": preds,
            "quality": {
                "rms": round(chunk_rms, 6),
                "peak": round(chunk_peak, 4),
                "clipping_ratio": round(chunk_clipping, 4)
            }
        }
        details.append(detail)
        if fp is not None:
            scores.append(fp)

    confidence = model_confidence(scores)
    analyzed_seconds = min(len(y), 30 * chunk_len) / sr

    return {
        "available": True,
        "fake_probability": round(float(np.mean(scores)), 4) if scores else None,
        "duration": round(duration, 2),
        "analyzed_duration": round(analyzed_seconds, 2),
        "truncated": len(y) > 30 * chunk_len,
        "chunks": details,
        "model": AUDIO_MODEL,
        "confidence": confidence,
        "quality": {
            "rms": round(rms, 6),
            "peak": round(peak, 4),
            "clipping_ratio": round(clipping_ratio, 4),
            "dynamic_range_db": round(float(dynamic_range), 2),
            "snr_estimate_db": round(float(snr_estimate), 2),
            "voice_activity_ratio": round(voice_activity_ratio, 3)
        }
    }


def analyze_video(path: str):
    global _local_video_model, _local_video_transform, _local_video_class_to_idx, _video_calibrated, _video_temperature
    checkpoint_path = Path(LOCAL_VIDEO_MODEL)
    if checkpoint_path.exists():
        with _load_lock:
            if _local_video_model is None:
                model = models.efficientnet_b0(weights=None)
                model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["model_state_dict"])
                model.eval()
                weights = models.EfficientNet_B0_Weights.DEFAULT
                _local_video_transform = weights.transforms()
                _local_video_class_to_idx = checkpoint.get("class_to_idx", {"fake": 0, "real": 1})
                # Load temperature calibration if present
                calibration = checkpoint.get("calibration", {})
                _video_temperature = float(calibration.get("temperature", 1.0))
                _video_calibrated = bool(calibration)
                _local_video_model = model
        pipe = None
    else:
        pipe = get_video_pipe()

    # Check if checkpoint was trained with aligned faces
    use_aligned_preprocessing = False
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        preprocessing = checkpoint.get("preprocessing", {"type": "full_frame"})
        use_aligned_preprocessing = preprocessing.get("type") == "yunet_aligned_224"

    face_detector = None
    if use_aligned_preprocessing:
        try:
            face_detector = get_face_detector_instance()
        except Exception as e:
            logger.warning("Face detector unavailable, falling back to full-frame: %s", e)

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("Video could not be opened")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if frame_count else 0.0
        target = 4 if checkpoint_path.name == RELIABILITY_CHECKPOINT else min(8, max(4, int(duration / 2) + 1))
        indices = np.linspace(0, max(frame_count - 1, 0), target, dtype=int)
        scores, details = [], []
        frames_with_faces = 0
        frames_without_faces = 0

        for idx in sorted(set(indices.tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue

            # Preprocess frame: use aligned face if available, else full frame
            rgb = None
            face_detected = False
            if use_aligned_preprocessing and face_detector is not None:
                aligned_rgb = aligned_face(frame, face_detector)
                if aligned_rgb is not None:
                    rgb = aligned_rgb
                    face_detected = True
                    frames_with_faces += 1
                else:
                    frames_without_faces += 1

            if rgb is None:
                # Fallback to full frame
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if use_aligned_preprocessing:
                    frames_without_faces += 1

            if pipe is not None:
                preds = pipe(Image.fromarray(rgb), top_k=None)
                fp = fake_probability(preds)
                details.append({"timestamp": round(idx / fps, 2), "predictions": preds, "face_detected": face_detected})
            else:
                pil_image = Image.fromarray(rgb)
                tensor = _local_video_transform(pil_image).unsqueeze(0)
                with torch.no_grad():
                    logits = _local_video_model(tensor)
                    # Apply temperature scaling for calibrated probabilities
                    logits = logits / _video_temperature
                    probabilities = torch.softmax(logits, dim=1)[0]
                class_to_idx = _local_video_class_to_idx or {}
                if "fake" not in class_to_idx or set(class_to_idx.values()) != {0, 1}:
                    raise RuntimeError("Invalid checkpoint class mapping")
                fake_index = int(class_to_idx["fake"])
                fp = float(probabilities[fake_index].item())
                preds = [
                    {"label": label, "score": float(probabilities[int(index)].item())}
                    for label, index in sorted(class_to_idx.items(), key=lambda item: item[1])
                ]
                details.append({"timestamp": round(idx / fps, 2), "predictions": preds, "face_detected": face_detected})
            if fp is not None:
                scores.append(fp)

        # Log face detection stats
        total_analyzed = frames_with_faces + frames_without_faces
        if total_analyzed > 0 and use_aligned_preprocessing:
            logger.info("Face detection: %d/%d frames had detectable faces", frames_with_faces, total_analyzed)

    finally:
        cap.release()

    confidence = model_confidence(scores)
    return {
        "available": True,
        "fake_probability": round(float(np.mean(scores)), 4) if scores else None,
        "duration": round(duration, 2),
        "frames_analyzed": len(details),
        "frames_with_faces": frames_with_faces if use_aligned_preprocessing else None,
        "frames_without_faces": frames_without_faces if use_aligned_preprocessing else None,
        "frames": details,
        "model": str(checkpoint_path) if checkpoint_path.exists() else VIDEO_MODEL,
        "preprocessing": "yunet_aligned_224" if use_aligned_preprocessing else "full_frame",
        "confidence": confidence
    }


def classify(overall_fake: Optional[float]):
    if overall_fake is None:
        return "insufficient-model-labels"
    if overall_fake >= 0.75:
        return "high-risk"
    if overall_fake >= 0.45:
        return "suspicious"
    return "low-risk"


def _combine(video_result, audio_result):
    """Fuse video and audio scores using confidence-weighted averaging.

    Weights are based on:
    - Model confidence (agreement across frames/chunks)
    - Input quality (voice activity for audio, face detection rate for video)
    """
    scores = []
    weights = []

    if audio_result and audio_result.get("fake_probability") is not None:
        audio_conf = audio_result.get("confidence", {}).get("score", 50) / 100.0
        audio_quality = audio_result.get("quality", {}).get("voice_activity_ratio", 0.5)
        # Weight by confidence * quality
        weight = audio_conf * audio_quality
        scores.append(audio_result["fake_probability"])
        weights.append(weight if weight > 0 else 0.1)

    if video_result and video_result.get("fake_probability") is not None:
        video_conf = video_result.get("confidence", {}).get("score", 50) / 100.0
        # Video quality based on face detection rate
        face_rate = 1.0
        if video_result.get("frames_with_faces") is not None and video_result.get("frames_analyzed"):
            face_rate = video_result["frames_with_faces"] / max(1, video_result["frames_analyzed"])
        weight = video_conf * face_rate
        scores.append(video_result["fake_probability"])
        weights.append(weight if weight > 0 else 0.1)

    if not scores:
        return None

    # Normalize weights
    total_weight = sum(weights)
    if total_weight == 0:
        return float(np.mean(scores))
    normalized_weights = [w / total_weight for w in weights]
    return float(np.average(scores, weights=normalized_weights))


def model_confidence(scores):
    if not scores:
        return None

    values = [float(score) for score in scores if score is not None]
    if not values:
        return None

    mean_probability = float(np.mean(values))
    standard_deviation = float(np.std(values))
    dominant_side = 1 if mean_probability >= 0.5 else 0
    agreement = float(
        np.mean([1.0 if ((value >= 0.5) == (dominant_side == 1)) else 0.0 for value in values])
    )
    probability_margin = float(np.mean([abs(value - 0.5) * 2.0 for value in values]))
    consistency = max(0.0, 1.0 - (standard_deviation / 0.5))
    coverage = min(1.0, len(values) / 8.0)
    raw_score = (0.45 * agreement) + (0.35 * probability_margin) + (0.20 * consistency)
    confidence = round(max(0.0, min(1.0, raw_score * coverage)) * 100.0, 1)

    if confidence >= 75:
        label = "high"
    elif confidence >= 45:
        label = "moderate"
    else:
        label = "low"

    return {
        "score": confidence,
        "label": label,
        "frame_agreement": round(agreement * 100.0, 1),
        "probability_variability": round(standard_deviation, 4),
        "samples": len(values),
    }


@app.get("/")
def root():
    frontend = ROOT_DIR / "frontend" / "out" / "index.html"
    if not frontend.is_file():
        frontend = ROOT_DIR / "index.html"
    if frontend.exists():
        return FileResponse(frontend)
    return {"service": "Unmaskd Detection API", "status": "ok", "live_ws": "/live"}


@app.get("/health")
def health():
    has_checkpoint = Path(LOCAL_VIDEO_MODEL).is_file()
    # Keep health checks cheap: loading the video checkpoint here can exceed
    # Render's 5-second probe timeout on a cold, CPU-only instance.
    calibration_info = (
        {"calibrated": _video_calibrated, "temperature": _video_temperature}
        if _local_video_model is not None
        else {"calibrated": None}
    )

    return {
        "status": "healthy",
        "cuda": torch.cuda.is_available(),
        "audio_model": AUDIO_MODEL if ENABLE_AUDIO_ANALYSIS else None,
        "audio_analysis_enabled": ENABLE_AUDIO_ANALYSIS,
        "video_model": "local-efficientnet-b0" if has_checkpoint else VIDEO_MODEL,
        "face_detector": "yunet" if _face_detector is not None else "unavailable",
        "yunet_model_exists": validate_model_exists(YUNET_MODEL_PATH),
        "max_concurrent_inference": MAX_CONCURRENT_INFERENCE,
        "calibration": calibration_info,
    }


@app.get("/metrics")
@limiter.limit("30/minute")
async def metrics(request: Request):
    """Return training metrics from the latest checkpoint.

    The payload is passed through as-is (older checkpoints have fewer fields),
    with the plain-text classification report attached when present.
    """
    checkpoint_path = Path(LOCAL_VIDEO_MODEL)
    metrics_file = checkpoint_path.parent / "metrics.json"
    if not metrics_file.exists():
        raise HTTPException(404, "Metrics not available")

    try:
        with open(metrics_file, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.error("Failed to load metrics: %s", e)
        raise HTTPException(500, "Failed to load metrics")

    report_file = checkpoint_path.parent / "classification_report.txt"
    if report_file.is_file():
        try:
            data["classification_report"] = report_file.read_text(encoding="utf-8")
        except Exception:
            logger.warning("Could not read classification report", exc_info=True)

    data.setdefault("schema", "unmaskd.metrics.v1")
    return data


@app.get("/live.html")
def live_page():
    frontend = ROOT_DIR / "live.html"
    if frontend.exists():
        return FileResponse(frontend)
    raise HTTPException(404, "Live page not found")


@app.get("/privacy.html")
def privacy_page():
    frontend = ROOT_DIR / "privacy.html"
    if frontend.exists():
        return FileResponse(frontend)
    raise HTTPException(404, "Privacy policy not found")


@app.get("/terms.html")
def terms_page():
    frontend = ROOT_DIR / "terms.html"
    if frontend.exists():
        return FileResponse(frontend)
    raise HTTPException(404, "Terms and conditions not found")


@app.get("/favicon.svg")
def favicon():
    frontend = ROOT_DIR / "favicon.svg"
    if frontend.exists():
        return FileResponse(frontend, media_type="image/svg+xml")
    raise HTTPException(404, "Favicon not found")


def _run_media_analysis(src: str, td: str, is_video: bool):
    """Blocking inference. Executed in a worker thread so the event loop stays responsive."""
    video_result = audio_result = None
    errors = []
    if is_video:
        try:
            video_result = analyze_video(src)
        except Exception:
            logger.exception("Video analysis failed")
            errors.append("Video analysis unavailable for this file.")

    if ENABLE_AUDIO_ANALYSIS:
        try:
            audio_path = src
            if is_video:
                audio_path = os.path.join(td, "audio.wav")
                run_ffmpeg_extract_audio(src, audio_path)
            audio_result = analyze_audio(audio_path)
            if audio_result.get("error"):
                errors.append(audio_result["error"])
        except Exception:
            logger.exception("Audio analysis failed")
            errors.append("Audio analysis unavailable for this file.")
    else:
        errors.append("Audio analysis is disabled on this hosting plan.")
    return video_result, audio_result, errors


@app.post("/analyze")
@limiter.limit("20/minute")
async def analyze(request: Request, file: UploadFile = File(...)):
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    allowed = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".mov", ".webm", ".avi", ".mkv"}
    if suffix not in allowed:
        raise HTTPException(400, "Unsupported media type")

    # Concurrency control
    async with inference_semaphore:
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, f"input{suffix}")
            with open(src, "wb") as out:
                total = 0
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_MB * 1024 * 1024:
                        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit")
                    out.write(chunk)
            is_video = suffix in {".mp4", ".mov", ".webm", ".avi", ".mkv"}
            video_result, audio_result, errors = await asyncio.to_thread(_run_media_analysis, src, td, is_video)

    overall = _combine(video_result, audio_result)

    # Determine if result is conclusive
    has_video = video_result and video_result.get("fake_probability") is not None
    has_audio = audio_result and audio_result.get("fake_probability") is not None
    conclusive = has_video or has_audio

    # Separate scores for transparency
    video_score = video_result.get("fake_probability") if has_video else None
    audio_score = audio_result.get("fake_probability") if has_audio else None

    confidences = []
    if video_result and video_result.get("confidence"):
        confidences.append(video_result["confidence"]["score"])
    if audio_result and audio_result.get("confidence"):
        confidences.append(audio_result["confidence"]["score"])
    overall_confidence = None
    if confidences:
        confidence_score = round(float(np.mean(confidences)), 1)
        if confidence_score >= 75:
            confidence_label = "high"
        elif confidence_score >= 45:
            confidence_label = "moderate"
        else:
            confidence_label = "low"
        overall_confidence = {
            "score": confidence_score,
            "label": confidence_label,
            "method": "Confidence-weighted fusion of frame/chunk agreement and input quality",
        }

    verdict = classify(overall) if conclusive else "inconclusive"
    if has_video and Path(LOCAL_VIDEO_MODEL).name == RELIABILITY_CHECKPOINT:
        if video_score < 0.26:
            verdict = "low-risk"
        elif video_score >= 0.55:
            verdict = "high-risk"
        else:
            verdict = "inconclusive"
        conclusive = verdict != "inconclusive"

    return {
        "request_id": request.state.request_id,
        "filename": filename,
        "verdict": verdict,
        "fake_probability": round(overall, 4) if overall is not None else None,
        "confidence": overall_confidence,
        "video_score": video_score,
        "audio_score": audio_score,
        "conclusive": conclusive,
        "audio": audio_result,
        "video": video_result,
        "errors": errors,
        "note": "Research prototype. Model performance can vary across codecs, languages, generators and real-world media."
    }


@app.websocket("/live")
async def live(websocket: WebSocket):
    # Lazy import prevents circular startup work and keeps the upload endpoint independent.
    from live import live_socket
    await live_socket(websocket)
