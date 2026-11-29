import asyncio
import logging
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional

import cv2
import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from fastapi.responses import FileResponse
from torchvision import models, transforms

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

logger = logging.getLogger("unmaskd")

AUDIO_MODEL = os.getenv("AUDIO_MODEL", "Hemgg/Deepfake-audio-detection")
VIDEO_MODEL = os.getenv("VIDEO_MODEL", "Hemg/Deepfake-Detection")
MAX_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
ROOT_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="Unmaskd Detection API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(ROOT_DIR / "static")), name="static")

_load_lock = threading.Lock()
_audio_pipe = None
_video_pipe = None
_local_video_model = None
_local_video_transform = None
_local_video_class_to_idx = None

LOCAL_VIDEO_MODEL = os.getenv(
    "LOCAL_VIDEO_MODEL",
    str(ROOT_DIR / "training" / "checkpoints" / "unmaskd_video_best.pt"),
)


def get_audio_pipe():
    global _audio_pipe
    with _load_lock:
        if _audio_pipe is None:
            if pipeline is None:
                raise RuntimeError("Transformers is not installed")
            _audio_pipe = pipeline("audio-classification", model=AUDIO_MODEL, device=0 if torch.cuda.is_available() else -1)
        return _audio_pipe


def get_video_pipe():
    global _video_pipe
    with _load_lock:
        if _video_pipe is None:
            if pipeline is None:
                raise RuntimeError("Transformers is not installed")
            _video_pipe = pipeline("image-classification", model=VIDEO_MODEL, device=0 if torch.cuda.is_available() else -1)
        return _video_pipe


def fake_probability(predictions):
    fake_words = ("fake", "spoof", "synthetic", "deepfake", "generated", "manipulated")
    real_words = ("real", "bonafide", "bona fide", "genuine", "authentic")
    fake = real = 0.0
    known = False
    for item in predictions:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))
        if label in {"not fake", "not_fake", "non-fake", "non_fake"}:
            real += score; known = True
        elif any(w in label for w in fake_words):
            fake += score; known = True
        elif any(w in label for w in real_words):
            real += score; known = True
    if not known:
        return None
    total = fake + real
    return fake / total if total else None


def run_ffmpeg_extract_audio(src: str, dst: str):
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", dst],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
    )
    if result.returncode != 0:
        logger.error("ffmpeg failed: %s", result.stderr[-500:])
        raise RuntimeError("ffmpeg could not extract an audio track")


def analyze_audio(path: str):
    pipe = get_audio_pipe()
    y, sr = librosa.load(path, sr=16000, mono=True)
    if y.size == 0:
        raise ValueError("Audio track is empty")
    chunk_len = 5 * sr
    chunks = []
    for start in range(0, len(y), chunk_len):
        chunk = y[start:start + chunk_len]
        if len(chunk) >= int(1.0 * sr):
            chunks.append((start / sr, min((start + len(chunk)) / sr, len(y) / sr), chunk))
    if not chunks:
        chunks = [(0.0, len(y) / sr, y)]
    scores, details = [], []
    for start, end, chunk in chunks[:30]:
        preds = pipe(chunk, sampling_rate=16000, top_k=None)
        fp = fake_probability(preds)
        details.append({"start": round(start, 2), "end": round(end, 2), "predictions": preds})
        if fp is not None:
            scores.append(fp)
    confidence = model_confidence(scores)
    analyzed_seconds = min(len(y), 30 * chunk_len) / sr
    return {"available": True, "fake_probability": round(float(np.mean(scores)), 4) if scores else None,
            "duration": round(len(y) / sr, 2), "analyzed_duration": round(analyzed_seconds, 2),
            "truncated": len(y) > 30 * chunk_len,
            "chunks": details, "model": AUDIO_MODEL, "confidence": confidence}


def analyze_video(path: str):
    global _local_video_model, _local_video_transform, _local_video_class_to_idx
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
                _local_video_class_to_idx = checkpoint["class_to_idx"]
                _local_video_model = model
        pipe = None
    else:
        pipe = get_video_pipe()

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("Video could not be opened")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if frame_count else 0.0
        target = min(16, max(4, int(duration) + 1))
        indices = np.linspace(0, max(frame_count - 1, 0), target, dtype=int)
        scores, details = [], []
        for idx in sorted(set(indices.tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if pipe is not None:
                preds = pipe(Image.fromarray(rgb), top_k=None)
                fp = fake_probability(preds)
                details.append({"timestamp": round(idx / fps, 2), "predictions": preds})
            else:
                pil_image = Image.fromarray(rgb)
                tensor = _local_video_transform(pil_image).unsqueeze(0)
                with torch.no_grad():
                    logits = _local_video_model(tensor)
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
                details.append({"timestamp": round(idx / fps, 2), "predictions": preds})
            if fp is not None:
                scores.append(fp)
    finally:
        cap.release()
    confidence = model_confidence(scores)
    return {"available": True, "fake_probability": round(float(np.mean(scores)), 4) if scores else None,
            "duration": round(duration, 2), "frames_analyzed": len(details), "frames": details,
            "model": str(checkpoint_path) if checkpoint_path.exists() else VIDEO_MODEL,
            "confidence": confidence}


def classify(overall_fake: Optional[float]):
    if overall_fake is None:
        return "insufficient-model-labels"
    if overall_fake >= 0.75:
        return "high-risk"
    if overall_fake >= 0.45:
        return "suspicious"
    return "low-risk"


def _combine(video_result, audio_result):
    scores, weights = [], []
    if audio_result and audio_result.get("fake_probability") is not None:
        scores.append(audio_result["fake_probability"]); weights.append(0.4 if video_result else 1.0)
    if video_result and video_result.get("fake_probability") is not None:
        scores.append(video_result["fake_probability"]); weights.append(0.6 if audio_result else 1.0)
    return float(np.average(scores, weights=weights)) if scores else None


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
    frontend = ROOT_DIR / "index.html"
    if frontend.exists():
        return FileResponse(frontend)
    return {"service": "Unmaskd Detection API", "status": "ok", "live_ws": "/live"}


@app.get("/health")
def health():
    return {"status": "healthy", "cuda": torch.cuda.is_available(), "audio_model": AUDIO_MODEL, "video_model": "local-efficientnet-b0" if Path(LOCAL_VIDEO_MODEL).is_file() else VIDEO_MODEL}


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
    try:
        if is_video:
            video_result = analyze_video(src)
            audio_path = os.path.join(td, "audio.wav")
            try:
                run_ffmpeg_extract_audio(src, audio_path)
                audio_result = analyze_audio(audio_path)
            except Exception:
                logger.exception("Audio analysis failed")
                errors.append("Audio analysis unavailable for this file.")
        else:
            audio_result = analyze_audio(src)
    except Exception:
        logger.exception("Media analysis failed")
        errors.append("Analysis failed. Check that the file is a valid, decodable media file.")
    return video_result, audio_result, errors


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    allowed = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".mp4", ".mov", ".webm", ".avi", ".mkv"}
    if suffix not in allowed:
        raise HTTPException(400, "Unsupported media type")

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
            "method": "Frame and chunk agreement with probability margin",
        }
    return {"filename": filename, "verdict": classify(overall),
            "fake_probability": round(overall, 4) if overall is not None else None,
            "confidence": overall_confidence,
            "audio": audio_result, "video": video_result, "errors": errors,
            "note": "Research prototype. Model performance can vary across codecs, languages, generators and real-world media."}


@app.websocket("/live")
async def live(websocket: WebSocket):
    # Lazy import prevents circular startup work and keeps the upload endpoint independent.
    from live import live_socket
    await live_socket(websocket)
