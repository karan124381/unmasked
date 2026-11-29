"""Shared pytest fixtures."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import pytest

# Tests must never hit the network: no YuNet download, no Hugging Face fetch.
os.environ.setdefault("UNMASKD_SKIP_MODEL_DOWNLOAD", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))


def write_wav(path: Path, seconds: float = 1.0, sr: int = 16000, freq: float = 440.0) -> Path:
    """Write a small mono 16-bit PCM WAV file."""
    import math

    n = int(sr * seconds)
    frames = bytearray()
    for i in range(n):
        value = int(8000 * math.sin(2 * math.pi * freq * i / sr))
        frames += struct.pack("<h", value)
    header = b"RIFF" + struct.pack("<I", 36 + len(frames)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
    header += b"data" + struct.pack("<I", len(frames))
    path.write_bytes(header + bytes(frames))
    return path


@pytest.fixture()
def wav_file(tmp_path: Path) -> Path:
    return write_wav(tmp_path / "tone.wav", seconds=1.0)


@pytest.fixture()
def long_wav_file(tmp_path: Path) -> Path:
    """200 s of audio, longer than the 150 s analysis cap."""
    return write_wav(tmp_path / "long.wav", seconds=200.0)


@pytest.fixture()
def empty_wav_file(tmp_path: Path) -> Path:
    return write_wav(tmp_path / "empty.wav", seconds=0.0)


@pytest.fixture()
def client(monkeypatch):
    """FastAPI TestClient with inference stubbed out (no model downloads).

    monkeypatch is used so the real functions are restored after each test.
    """
    import main

    monkeypatch.setattr(main, "analyze_audio", lambda path: {
        "available": True,
        "fake_probability": 0.2,
        "duration": 1.0,
        "analyzed_duration": 1.0,
        "truncated": False,
        "chunks": [],
        "model": "stub-audio",
        "confidence": {"score": 80.0, "label": "high", "samples": 1},
        "quality": {"voice_activity_ratio": 0.9, "snr_estimate_db": 20.0, "clipping_ratio": 0.0},
    })
    monkeypatch.setattr(main, "analyze_video", lambda path: {
        "available": True,
        "fake_probability": 0.8,
        "duration": 1.0,
        "frames_analyzed": 4,
        "frames_with_faces": 4,
        "frames": [],
        "model": "stub-video",
        "preprocessing": "yunet_aligned_224",
        "confidence": {"score": 75.0, "label": "high", "samples": 4},
    })

    def fail_ffmpeg(src, dst):
        raise RuntimeError("ffmpeg disabled in tests")

    monkeypatch.setattr(main, "run_ffmpeg_extract_audio", fail_ffmpeg)

    from fastapi.testclient import TestClient

    with TestClient(main.app) as test_client:
        yield test_client