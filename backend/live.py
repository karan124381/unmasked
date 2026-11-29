import asyncio
import json
import os
import tempfile
from collections import deque
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect

from main import analyze_video

# WebSocket protocol for the browser live prototype.
# Client sends JSON metadata followed by binary WebM chunks.
# Each binary chunk is treated as a short rolling observation window.

LIVE_MAX_MB = int(os.getenv("LIVE_MAX_MB", "12"))


async def live_socket(websocket: WebSocket):
    await websocket.accept()
    total_bytes = 0
    rolling_scores = deque(maxlen=8)
    rolling_confidence = deque(maxlen=8)
    window_count = 0
    try:
        while True:
            message = await websocket.receive()
            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON"})
                    continue
                if payload.get("type") == "stop":
                    await websocket.send_json({"type": "stopped"})
                    break
                await websocket.send_json({"type": "ready", "window_seconds": payload.get("window_seconds", 5)})
                continue

            chunk = message.get("bytes")
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > LIVE_MAX_MB * 1024 * 1024:
                await websocket.send_json({"type": "error", "message": "Live session size limit exceeded"})
                break

            with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
                tmp.write(chunk)
                path = tmp.name

            try:
                result = await asyncio.to_thread(analyze_video, path)
                score = result.get("fake_probability")
                if score is not None:
                    rolling_scores.append(score)
                result_confidence = result.get("confidence")
                if result_confidence:
                    rolling_confidence.append(result_confidence["score"])

                window_count += 1
                stable_probability = None
                if len(rolling_scores) >= 2:
                    stable_probability = round(
                        sum(rolling_scores) / len(rolling_scores),
                        4,
                    )

                if stable_probability is None:
                    verdict = "insufficient-signal"
                elif stable_probability >= 0.75:
                    verdict = "high-risk"
                elif stable_probability >= 0.45:
                    verdict = "suspicious"
                else:
                    verdict = "low-risk"

                await websocket.send_json({
                    "type": "result",
                    "window": window_count,
                    "window_result": result,
                    "fake_probability": stable_probability,
                    "confidence": round(sum(rolling_confidence) / len(rolling_confidence), 1) if rolling_confidence else None,
                    "verdict": verdict,
                    "rolling_windows": len(rolling_scores),
                    "note": "Realtime estimate based on rolling video windows. Not proof of authenticity.",
                })
            except Exception as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
            finally:
                Path(path).unlink(missing_ok=True)
    except WebSocketDisconnect:
        return
