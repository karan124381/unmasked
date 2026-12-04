"""Audio analysis unit tests (real librosa path, stubbed model)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

main = pytest.importorskip("main")


@pytest.fixture(autouse=True)
def stub_pipe(monkeypatch):
    """Avoid downloading the Hugging Face audio model."""
    def fake_pipe(chunk, *, top_k=None):
        assert chunk["sampling_rate"] == 16000
        assert chunk["array"].ndim == 1
        return [
            {"label": "fake", "score": 0.3},
            {"label": "real", "score": 0.7},
        ]

    monkeypatch.setattr(main, "get_audio_pipe", lambda: fake_pipe)


def test_empty_audio_raises(empty_wav_file: Path):
    with pytest.raises(ValueError):
        main.analyze_audio(str(empty_wav_file))


def test_audio_result_contract(wav_file: Path, monkeypatch):
    monkeypatch.setattr(main, "audio_input_issue", lambda *_: None)
    result = main.analyze_audio(str(wav_file))
    assert result["available"] is True
    assert result["fake_probability"] == pytest.approx(0.3, abs=1e-6)
    assert result["duration"] == pytest.approx(1.0, abs=0.05)
    assert result["truncated"] is False
    assert result["chunks"], "expected at least one chunk"
    assert result["confidence"]["samples"] >= 1
    quality = result["quality"]
    assert {"rms", "peak", "clipping_ratio", "dynamic_range_db", "snr_estimate_db", "voice_activity_ratio"} <= set(quality)


def test_long_audio_is_truncated(long_wav_file: Path, monkeypatch):
    monkeypatch.setattr(main, "audio_input_issue", lambda *_: None)
    result = main.analyze_audio(str(long_wav_file))
    assert result["truncated"] is True
    assert result["analyzed_duration"] == pytest.approx(150.0, abs=1.0)
    assert len(result["chunks"]) == 30


def test_fake_probability_label_handling():
    assert main.fake_probability([{"label": "FAKE", "score": 1.0}]) == pytest.approx(1.0)
    assert main.fake_probability([{"label": "real", "score": 1.0}]) == pytest.approx(0.0)
    assert main.fake_probability([{"label": "not fake", "score": 1.0}]) == pytest.approx(0.0)
    assert main.fake_probability([{"label": "unknown-label", "score": 1.0}]) is None


def test_fake_probability_handles_voice_model_labels():
    """The default audio model emits AIVoice / HumanVoice."""
    preds = [{"label": "AIVoice", "score": 0.97}, {"label": "HumanVoice", "score": 0.03}]
    assert main.fake_probability(preds) == pytest.approx(0.97, abs=1e-6)

    flipped = [{"label": "HumanVoice", "score": 0.9}, {"label": "AIVoice", "score": 0.1}]
    assert main.fake_probability(flipped) == pytest.approx(0.1, abs=1e-6)


def test_fake_probability_does_not_match_ai_substring():
    """'said' contains 'ai' but must not be treated as a fake label."""
    assert main.fake_probability([{"label": "said", "score": 1.0}]) is None
    assert main.fake_probability([{"label": "training", "score": 1.0}]) is None


def test_combine_uses_quality_weights():
    video = {"fake_probability": 0.9, "confidence": {"score": 90.0}, "frames_with_faces": 8, "frames_analyzed": 8}
    audio = {"fake_probability": 0.1, "confidence": {"score": 90.0}, "quality": {"voice_activity_ratio": 1.0}}
    fused = main._combine(video, audio)
    assert 0.0 <= fused <= 1.0
    # Both modalities agree strongly, so fusion stays near the midpoint.
    assert fused == pytest.approx(0.5, abs=0.05)


def test_combine_returns_none_without_scores():
    assert main._combine(None, None) is None
    assert main._combine({"fake_probability": None}, {"fake_probability": None}) is None


def test_classify_thresholds():
    assert main.classify(None) == "insufficient-model-labels"
    assert main.classify(0.10) == "low-risk"
    assert main.classify(0.50) == "suspicious"
    assert main.classify(0.90) == "high-risk"


def test_model_confidence_bounds():
    assert main.model_confidence([]) is None
    conf = main.model_confidence([0.9, 0.9, 0.9, 0.9])
    assert 0.0 <= conf["score"] <= 100.0
    assert conf["label"] in {"high", "moderate", "low"}
    assert conf["samples"] == 4
def test_tone_is_gated_before_loading_the_model(wav_file: Path, monkeypatch):
    def unexpected_model_load():
        pytest.fail("Steady tones should be rejected before loading the classifier")

    monkeypatch.setattr(main, "get_audio_pipe", unexpected_model_load)
    result = main.analyze_audio(str(wav_file))
    assert result["fake_probability"] is None
    assert result["available"] is False
    assert "steady tone" in result["error"]
