"""WebSocket /live protocol tests.

Inference is stubbed so no model is loaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

main = pytest.importorskip("main")


@pytest.fixture(autouse=True)
def stub_inference(monkeypatch):
    monkeypatch.setattr(main, "analyze_video", lambda path: {
        "available": True,
        "fake_probability": 0.8,
        "duration": 1.0,
        "frames_analyzed": 4,
        "frames_with_faces": 4,
        "frames": [],
        "model": "stub",
        "preprocessing": "yunet_aligned_224",
        "confidence": {"score": 80.0, "label": "high", "samples": 4},
    })
    monkeypatch.setattr(main, "get_face_detector_instance", lambda: (_ for _ in ()).throw(RuntimeError("no model")))


def recv_until(ws, message_type: str, limit: int = 10) -> dict:
    """Read messages until one of ``message_type`` arrives (skipping alerts/results)."""
    for _ in range(limit):
        message = ws.receive_json()
        if message.get("type") == message_type:
            return message
    raise AssertionError(f"did not receive {message_type!r} within {limit} messages")


def test_websocket_rejects_bad_json(client):
    with client.websocket_connect("/live") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_text("not json")
        assert ws.receive_json() == {"type": "error", "message": "Invalid JSON"}

        ws.send_text("[1,2,3]")
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "JSON object" in message["message"]


def test_websocket_stop_returns_summary(client):
    with client.websocket_connect("/live") as ws:
        ws.receive_json()  # ready
        ws.send_text(json.dumps({"type": "stop"}))
        assert recv_until(ws, "stopped")["type"] == "stopped"
        summary = recv_until(ws, "session_end")
        assert summary["summary"]["total_windows"] == 0


def test_websocket_config_updates_threshold(client):
    with client.websocket_connect("/live") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "config", "alert_threshold": 0.5}))
        ack = ws.receive_json()
        assert ack["type"] == "config_ack"
        assert ack["alert_threshold"] == pytest.approx(0.5)


def test_websocket_config_rejects_invalid_threshold(client):
    with client.websocket_connect("/live") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "config", "alert_threshold": "abc"}))
        message = ws.receive_json()
        assert message["type"] == "error"
        assert "alert_threshold" in message["message"]


def test_websocket_window_produces_result(client):
    with client.websocket_connect("/live") as ws:
        ws.receive_json()  # ready
        ws.send_bytes(b"\x1aE\xdf\xa3fake-webm-bytes")
        queued = ws.receive_json()
        assert queued["type"] == "window_queued"

        # First window has no rolling average, so the client shows "collecting".
        result = ws.receive_json()
        assert result["type"] == "result"
        assert result["video_score"] == pytest.approx(0.8)
        assert result["face_detected"] is True

        ws.send_text(json.dumps({"type": "stop"}))
        assert recv_until(ws, "stopped")["type"] == "stopped"
        summary = recv_until(ws, "session_end")["summary"]
        assert summary["total_windows"] == 1
        assert summary["total_alerts"] == 1
        assert len(summary["timeline"]) == 1


def test_websocket_oversize_window_rejected(client):
    import live

    with client.websocket_connect("/live") as ws:
        ws.receive_json()
        original = live.LIVE_MAX_MB
        live.LIVE_MAX_MB = 0
        try:
            ws.send_bytes(b"x" * 1024)
            message = ws.receive_json()
            assert message["type"] == "error"
            assert "limit" in message["message"]
        finally:
            live.LIVE_MAX_MB = original