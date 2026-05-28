from pathlib import Path

import numpy as np

from speakeasy.dataset import FeatureDataset, collate_batch
from speakeasy.io import write_jsonl
from speakeasy.text import Vocabulary


def test_dataset_and_batch(tmp_path: Path) -> None:
    feature_path = tmp_path / "sample.npz"
    np.savez_compressed(feature_path, sequence=np.zeros((12, 240), dtype=np.float32))
    manifest = tmp_path / "features.jsonl"
    write_jsonl(manifest, [{"sample_id": "a", "feature_path": str(feature_path), "num_frames": 12, "transcript": "물"}])
    vocabulary = Vocabulary.from_manifest(manifest)
    dataset = FeatureDataset(manifest, vocabulary)
    batch = collate_batch([dataset[0]])
    assert batch["sequences"].shape == (1, 12, 240)
