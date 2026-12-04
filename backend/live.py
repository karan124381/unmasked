"""Live deepfake detection over WebSocket.

Protocol
--------
Client -> server:
  * text  : JSON object, e.g. {"type": "start"} / {"type": "config", "alert_threshold": 0.7} / {"type": "stop"}
  * binary: one self-contained WebM window

Server -> client:
  * {"type": "ready", "config": {...}}
  * {"type": "window_queued", "window": n, "queue_depth": k}
  * {"type": "result", ...}
  * {"type": "alert", ...}
  * {"type": "session_end", "summary": {...}}
  * {"type": "error", "message": "..."}

Design notes
------------
* Inference runs in worker threads and is bounded by a semaphore, so a slow
  model cannot grow the queue without limit.
* Each window is analysed independently and the client averages a rolling set of
  window scores; the server therefore reports per-window results plus a session
  summary rather than a single "live verdict".
* The alert threshold is per-session state (not a module global) so concurrent
  sessions cannot change each other's behaviour.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from main import ENABLE_AUDIO_ANALYSIS, inference_semaphore, analyze_audio, analyze_video, get_face_detector_instance, run_ffmpeg_extract_audio

logger = logging.getLogger("unmaskd.live")

LIVE_MAX_MB = int(os.getenv("LIVE_MAX_MB", "12"))
LIVE_WINDOW_SECONDS = float(os.getenv("LIVE_WINDOW_SECONDS", "3.0"))
LIVE_OVERLAP_SECONDS = float(os.getenv("LIVE_OVERLAP_SECONDS", "1.0"))
LIVE_MAX_QUEUE = int(os.getenv("LIVE_MAX_QUEUE", "4"))
LIVE_ALERT_THRESHOLD = float(os.getenv("LIVE_ALERT_THRESHOLD", "0.75"))


@dataclass
class LiveWindow:
    window_id: int
    timestamp: float
    media_path: Optional[str] = None
    video_path: Optional[str] = None
    audio_path: Optional[str] = None
    has_video: bool = True
    has_audio: bool = False
    video_result: Optional[dict] = None
    audio_result: Optional[dict] = None
    combined_score: Optional[float] = None
    alert: bool = False


@dataclass
class LiveSession:
    start_time: float = field(default_factory=time.time)
    alert_threshold: float = LIVE_ALERT_THRESHOLD
    windows: List[LiveWindow] = field(default_factory=list)
    video_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    audio_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    combined_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=20))
    alerts: List[dict] = field(default_factory=list)
    total_windows: int = 0
    total_alerts: int = 0

    def add_window(self, window: LiveWindow) -> None:
        self.windows.append(window)
        self.total_windows += 1
        if window.video_result and window.video_result.get("fake_probability") is not None:
            self.video_scores.append(float(window.video_result["fake_probability"]))
        if window.audio_result and window.audio_result.get("fake_probability") is not None:
            self.audio_scores.append(float(window.audio_result["fake_probability"]))
        if window.combined_score is not None:
            self.combined_scores.append(window.combined_score)
        if window.alert:
            self.total_alerts += 1
            self.alerts.append({
                "window": window.window_id,
                "timestamp": round(window.timestamp - self.start_time, 2),
                "score": window.combined_score,
                "level": "high" if (window.combined_score or 0) >= 0.75 else "medium",
            })

    def summary(self) -> dict:
        video_avg = float(np.mean(self.video_scores)) if self.video_scores else None
        audio_avg = float(np.mean(self.audio_scores)) if self.audio_scores else None
        combined_avg = float(np.mean(self.combined_scores)) if self.combined_scores else None

        return {
            "session_duration": round(time.time() - self.start_time, 1),
            "total_windows": self.total_windows,
            "total_alerts": self.total_alerts,
            "video_avg_score": round(video_avg, 4) if video_avg is not None else None,
            "audio_avg_score": round(audio_avg, 4) if audio_avg is not None else None,
            "combined_avg_score": round(combined_avg, 4) if combined_avg is not None else None,
            "alert_threshold": self.alert_threshold,
            "alerts": self.alerts,
            "timeline": [
                {
                    "window": w.window_id,
                    "timestamp": round(w.timestamp - self.start_time, 2),
                    "video_score": w.video_result.get("fake_probability") if w.video_result else None,
                    "audio_score": w.audio_result.get("fake_probability") if w.audio_result else None,
                    "combined_score": w.combined_score,
                    "alert": w.alert,
                }
                for w in self.windows
            ],
        }


async def _process_window(
    session: LiveSession,
    window: LiveWindow,
    semaphore: asyncio.Semaphore,
    completed: "asyncio.Queue[LiveWindow]",
) -> None:
    """Analyse one window under the concurrency limit, then hand it to the result pump."""
    try:
        async with semaphore:
            try:
                if window.has_video and window.media_path and Path(window.media_path).is_file():
                    try:
                        window.video_result = await asyncio.to_thread(analyze_video, window.media_path)
                    except Exception:
                        logger.exception("Live video analysis failed for window %s", window.window_id)
                        window.video_result = {"error": "video analysis failed"}

                if window.has_audio and not ENABLE_AUDIO_ANALYSIS:
                    window.audio_result = {"error": "Audio scoring is disabled on this host"}
                elif window.has_audio and window.media_path and Path(window.media_path).is_file():
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
                            window.audio_path = audio_file.name
                        await asyncio.to_thread(run_ffmpeg_extract_audio, window.media_path, window.audio_path)
                        window.audio_result = await asyncio.to_thread(analyze_audio, window.audio_path)
                    except Exception:
                        logger.exception("Live audio analysis failed for window %s", window.window_id)
                        window.audio_result = {"error": "audio analysis failed"}

                video_score = window.video_result.get("fake_probability") if window.video_result else None
                audio_score = window.audio_result.get("fake_probability") if window.audio_result else None

                # A single noisy window should not determine the combined score.
                recent = [item.audio_result.get("fake_probability") if item.audio_result else None
                          for item in session.windows[-2:]]
                audio_for_combined = None
                if audio_score is not None and len(recent) == 2 and None not in recent:
                    audio_for_combined = float(np.median([*recent, audio_score]))

                if video_score is not None and audio_for_combined is not None:
                    window.combined_score = (video_score + audio_for_combined) / 2.0
                else:
                    window.combined_score = video_score if video_score is not None else audio_for_combined

                if window.combined_score is not None and window.combined_score >= session.alert_threshold:
                    window.alert = True

                session.add_window(window)
            except Exception:
                logger.exception("Live window %s failed", window.window_id)
                window.video_result = {"error": "analysis failed"}
    finally:
        for path in (window.media_path, window.video_path, window.audio_path):
            if path:
                Path(path).unlink(missing_ok=True)
        await completed.put(window)


async def live_socket(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    allowed_origins = [o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    deployed_origin = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if deployed_origin and deployed_origin not in allowed_origins:
        allowed_origins.append(deployed_origin)
    if allowed_origins and origin and origin not in allowed_origins:
        await websocket.close(code=4003, reason="Origin not allowed")
        return

    await websocket.accept()

    semaphore = inference_semaphore
    session = LiveSession()
    completed: "asyncio.Queue[LiveWindow]" = asyncio.Queue()
    pending: List[asyncio.Task] = []
    window_id = 0
    next_has_video = True
    next_has_audio = False

    try:
        face_detector = get_face_detector_instance()
    except Exception:
        logger.warning("Face detector unavailable for live sessions", exc_info=True)
        face_detector = None

    config = {
        "window_seconds": LIVE_WINDOW_SECONDS,
        "overlap_seconds": LIVE_OVERLAP_SECONDS,
        "alert_threshold": session.alert_threshold,
        "max_queue": LIVE_MAX_QUEUE,
    }

    async def emit(window: LiveWindow) -> None:
        """Send one window result (and alert, if any) to the client."""
        video_result = window.video_result or {}
        audio_result = window.audio_result or {}
        await websocket.send_json({
            "type": "result",
            "window": window.window_id,
            "timestamp": round(window.timestamp - session.start_time, 2),
            "video_score": video_result.get("fake_probability"),
            "audio_score": audio_result.get("fake_probability"),
            "audio_confidence": (audio_result.get("confidence") or {}).get("score"),
            "combined_score": window.combined_score,
            "video_error": video_result.get("error"),
            "audio_error": audio_result.get("error"),
            "confidence": (
                (video_result.get("confidence") or audio_result.get("confidence") or {}).get("score")
            ),
            "alert": window.alert,
            "face_detected": (
                bool(video_result.get("frames_with_faces"))
                if video_result.get("frames_with_faces") is not None else None
            ),
            "note": "Realtime estimate based on rolling windows. Not proof of authenticity.",
        })
        if window.alert:
            await websocket.send_json({
                "type": "alert",
                "level": "high" if (window.combined_score or 0) >= 0.75 else "medium",
                "window": window.window_id,
                "score": window.combined_score,
                "message": f"Manipulation probability {window.combined_score:.1%} exceeds threshold",
            })

    async def pump() -> None:
        """Emit results as windows complete, independently of inbound messages."""
        while True:
            window = await completed.get()
            try:
                await emit(window)
            except Exception:
                logger.debug("Result emission stopped", exc_info=True)
                return

    pump_task = asyncio.create_task(pump())

    try:
        await websocket.send_json({"type": "ready", "config": config})

        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON"})
                    continue
                if not isinstance(payload, dict):
                    await websocket.send_json({"type": "error", "message": "Expected a JSON object"})
                    continue

                msg_type = payload.get("type")
                if msg_type == "stop":
                    await websocket.send_json({"type": "stopped"})
                    break
                if msg_type == "window":
                    next_has_video = bool(payload.get("has_video", True))
                    next_has_audio = bool(payload.get("has_audio", False))
                    if not next_has_video and not next_has_audio:
                        await websocket.send_json({"type": "error", "message": "A live window must contain video or audio"})
                    continue
                if msg_type == "config":
                    if "alert_threshold" in payload:
                        try:
                            session.alert_threshold = max(0.1, min(0.99, float(payload["alert_threshold"])))
                        except (TypeError, ValueError):
                            await websocket.send_json({"type": "error", "message": "Invalid alert_threshold"})
                            continue
                    await websocket.send_json({"type": "config_ack", "alert_threshold": session.alert_threshold})
                    continue

                await websocket.send_json({"type": "ready", "config": {
                    "window_seconds": LIVE_WINDOW_SECONDS,
                    "overlap_seconds": LIVE_OVERLAP_SECONDS,
                    "alert_threshold": session.alert_threshold,
                    "max_queue": LIVE_MAX_QUEUE,
                }})
                continue

            chunk = message.get("bytes")
            if not chunk:
                continue
            if len(chunk) > LIVE_MAX_MB * 1024 * 1024:
                await websocket.send_json({"type": "error", "message": f"Window exceeds {LIVE_MAX_MB} MB limit"})
                continue

            window_id += 1
            window = LiveWindow(
                window_id=window_id,
                timestamp=time.time(),
                has_video=next_has_video,
                has_audio=next_has_audio,
            )
            next_has_video, next_has_audio = True, False
            with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
                tmp.write(chunk)
                window.media_path = tmp.name

            pending.append(asyncio.create_task(
                _process_window(session, window, semaphore, completed)
            ))
            await websocket.send_json({
                "type": "window_queued",
                "window": window_id,
                "queue_depth": len(pending),
                "has_video": window.has_video,
                "has_audio": window.has_audio,
            })

    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Live socket error")
        try:
            await websocket.send_json({"type": "error", "message": "Server error"})
        except Exception:
            pass
    finally:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        # Drain any results produced but not yet emitted, then stop the pump.
        while not completed.empty():
            window = completed.get_nowait()
            try:
                await emit(window)
            except Exception:
                break

        pump_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump_task

        for window in session.windows:
            for path in (window.media_path, window.video_path, window.audio_path):
                if path:
                    Path(path).unlink(missing_ok=True)

        try:
            await websocket.send_json({"type": "session_end", "summary": session.summary()})
        except Exception:
            pass
