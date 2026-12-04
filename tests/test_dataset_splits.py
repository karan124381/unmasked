"""Dataset split integrity tests for prepare_ffpp.assign_splits / source_ids."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_module(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load_module("prepare_ffpp", "training/prepare_ffpp.py")


def test_source_ids_parses_real_and_fake_names():
    assert prep.source_ids(Path("000_003.mp4"), fake=True) == ("000", "003")
    assert prep.source_ids(Path("000.mp4"), fake=False) == ("000",)
    assert prep.source_ids(Path("000_003_live_1_blur.mp4"), fake=True) == ("000", "003")


def test_source_ids_rejects_unexpected_names():
    with pytest.raises(ValueError):
        prep.source_ids(Path("notanid.mp4"), fake=False)
    with pytest.raises(ValueError):
        prep.source_ids(Path("1_2_3.mp4"), fake=True)


def _items():
    """Build a small FF++-like set.

    Real videos are ``<id>.mp4``; fakes are ``<target>_<source>.mp4`` where the
    source is another real id. Pairs (000,001), (002,003), ... form four
    independent connected components, so a 15/15/70 split is possible.
    """
    pairs = [("000", "001"), ("002", "003"), ("004", "005"), ("006", "007")]
    rows = []
    for target, source in pairs:
        rows.append(((target,), "real", Path(f"{target}.mp4")))
        rows.append(((source,), "real", Path(f"{source}.mp4")))
        for method in ("Deepfakes", "Face2Face"):
            rows.append(((target, source), "fake", Path(f"{target}_{source}.mp4")))
    return rows


def test_splits_are_source_disjoint():
    splits = prep.assign_splits(_items(), seed=42)
    seen: dict[str, str] = {}
    for split, rows in splits.items():
        for ids, _label, _path in rows:
            for source in ids:
                assert source not in seen or seen[source] == split, f"{source} leaked across splits"
                seen[source] = split


def test_all_splits_contain_both_classes():
    splits = prep.assign_splits(_items(), seed=42)
    for split, rows in splits.items():
        labels = {label for _, label, _ in rows}
        assert labels == {"real", "fake"}, f"{split} missing a class"


def test_split_sizes_are_reasonable():
    splits = prep.assign_splits(_items(), seed=42)
    total = sum(len(rows) for rows in splits.values())
    assert total == len(_items())
    assert all(len(rows) > 0 for rows in splits.values())


def test_too_few_groups_raises():
    # A single connected component cannot be split safely.
    with pytest.raises(ValueError):
        prep.assign_splits(_items()[:2], seed=1)


def test_shared_source_merges_groups():
    """A source id reused across targets must collapse into one group."""
    rows = [
        (("000",), "real", Path("000.mp4")),
        (("001",), "real", Path("001.mp4")),
        (("000", "001"), "fake", Path("000_001.mp4")),
    ]
    # One component only -> cannot split.
    with pytest.raises(ValueError):
        prep.assign_splits(rows, seed=1)