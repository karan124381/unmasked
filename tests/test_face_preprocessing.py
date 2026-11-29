"""Face detection / alignment tests for backend.face_detection.

Skipped when the YuNet ONNX model is not present, so CI without the model
download still passes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

YUNET = BACKEND / "yunet.onnx"

face_detection = pytest.importorskip("face_detection")


def test_target_landmarks_shape():
    assert face_detection.YUNET_TARGET_POINTS.shape == (5, 2)
    assert face_detection.ALIGNED_SIZE == (224, 224)


def test_validate_model_exists_false_for_missing(tmp_path):
    assert face_detection.validate_model_exists(tmp_path / "missing.onnx") is False


@pytest.mark.skipif(not YUNET.is_file(), reason="YuNet model not available")
def test_detector_loads_and_handles_blank_frame():
    detector = face_detection.get_face_detector(YUNET)
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    # No face in a blank frame: must return None instead of raising.
    assert detector.detect_and_align_largest(blank) is None
    assert detector.detect_and_align_all(blank) == []


@pytest.mark.skipif(not YUNET.is_file(), reason="YuNet model not available")
def test_aligned_face_convenience_wrapper():
    detector = face_detection.get_face_detector(YUNET)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert face_detection.aligned_face(blank, detector) is None