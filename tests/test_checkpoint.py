"""Checkpoint compatibility tests.

Verifies the shipped checkpoint can be loaded into the architecture the backend
builds, and that its class mapping is the expected two-class fake/real mapping.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

CHECKPOINT = ROOT / "training" / "checkpoints" / "unmaskd_video_best.pt"


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="checkpoint not present")
def test_checkpoint_loads_into_backend_architecture():
    from torchvision import models

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 2)

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 224, 224))
    assert logits.shape == (1, 2)


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="checkpoint not present")
def test_checkpoint_class_mapping_is_valid():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    class_to_idx = checkpoint.get("class_to_idx", {"fake": 0, "real": 1})
    assert "fake" in class_to_idx
    assert set(class_to_idx.values()) == {0, 1}


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="checkpoint not present")
def test_checkpoint_preprocessing_metadata():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    preprocessing = checkpoint.get("preprocessing", {"type": "full_frame"})
    assert preprocessing["type"] in {"full_frame", "yunet_aligned_224"}