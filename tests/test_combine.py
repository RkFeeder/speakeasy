from __future__ import annotations

from pathlib import Path

import pytest

from speakeasy.combine import combine_feature_manifests
from speakeasy.io import read_jsonl, write_jsonl


def make_source(base: Path, name: str, speaker: str, feature_dim: int = 336) -> Path:
    source = base / name
    for split in ("train", "valid", "test"):
        feature_path = base / "features" / split / f"{name}-{split}.npz"
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        feature_path.write_bytes(b"feature")
        write_jsonl(
            source / f"{split}_features.jsonl",
            [
                {
                    "sample_id": f"{name}-{split}",
                    "speaker_id": speaker,
                    "feature_path": str(feature_path),
                    "feature_dim": feature_dim,
                    "split": split,
                }
            ],
        )
    return source


def test_combines_compatible_manifests_and_preserves_splits(tmp_path: Path) -> None:
    first = make_source(tmp_path, "first", "speaker-a")
    second = make_source(tmp_path, "second", "speaker-b")

    report = combine_feature_manifests([first, second], tmp_path / "combined")

    assert report["segments"] == {"train": 2, "valid": 2, "test": 2}
    assert report["feature_dimension"] == 336
    train = read_jsonl(tmp_path / "combined" / "train_features.jsonl")
    assert [record["sample_id"] for record in train] == ["first-train", "second-train"]


def test_rejects_mismatched_feature_dimensions(tmp_path: Path) -> None:
    first = make_source(tmp_path, "first", "speaker-a", feature_dim=336)
    second = make_source(tmp_path, "second", "speaker-b", feature_dim=240)

    with pytest.raises(ValueError, match="Feature dimensions do not match"):
        combine_feature_manifests([first, second], tmp_path / "combined")
