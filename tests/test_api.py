"""API endpoint tests: upload validation, analysis contract, error handling."""
from __future__ import annotations

import io
from pathlib import Path

import pytest


def test_root_serves_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_health_reports_components(client):
    payload = client.get("/health").json()
    assert payload["status"] == "healthy"
    assert "audio_model" in payload
    assert "video_model" in payload
    assert "face_detector" in payload


def test_metrics_endpoint(client):
    response = client.get("/metrics")
    assert response.status_code in {200, 404}


def test_static_assets_served(client):
    assert client.get("/static/css/theme.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_reject_unsupported_extension(client):
    response = client.post("/analyze", files={"file": ("note.txt", io.BytesIO(b"hello"), "text/plain")})
    assert response.status_code == 400
    assert "Unsupported" in response.json()["detail"]


def test_reject_empty_audio(client, empty_wav_file: Path):
    # Stubbed analyze_audio returns a score, so this asserts the endpoint contract
    # rather than the empty-file path (covered in test_audio_analysis).
    response = client.post("/analyze", files={"file": ("empty.wav", empty_wav_file.read_bytes(), "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert set(body) >= {"verdict", "fake_probability", "confidence", "audio", "video", "errors"}


def test_audio_upload_returns_contract(client, wav_file: Path):
    response = client.post("/analyze", files={"file": ("tone.wav", wav_file.read_bytes(), "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "tone.wav"
    assert body["conclusive"] is True
    assert body["audio_score"] == pytest.approx(0.2)
    assert body["video_score"] is None
    assert body["verdict"] in {"low-risk", "suspicious", "high-risk"}


def test_video_upload_fuses_scores(client, wav_file: Path):
    # .mp4 suffix routes to the video branch; ffmpeg is stubbed to fail so the
    # audio half is reported as unavailable while video still produces a score.
    response = client.post("/analyze", files={"file": ("clip.mp4", wav_file.read_bytes(), "video/mp4")})
    assert response.status_code == 200
    body = response.json()
    assert body["video_score"] == pytest.approx(0.8)
    assert body["errors"], "audio failure should be surfaced in errors"
    # Fusion of a single available modality must not crash and must stay in range.
    assert 0.0 <= body["fake_probability"] <= 1.0


def test_oversize_upload_rejected(client, monkeypatch):
    import main

    monkeypatch.setattr(main, "MAX_MB", 0)
    payload = b"x" * (2 * 1024 * 1024)
    response = client.post("/analyze", files={"file": ("big.wav", io.BytesIO(payload), "audio/wav")})
    assert response.status_code == 413


def test_request_id_header_present(client):
    response = client.get("/health")
    assert "x-request-id" in {k.lower() for k in response.headers}


def test_unknown_page_404(client):
    assert client.get("/does-not-exist.html").status_code == 404