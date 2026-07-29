from __future__ import annotations

from pathlib import Path

import numpy as np

from speakeasy import extract_features
from speakeasy.features import FeatureOutput
from speakeasy.io import write_jsonl


def test_extract_manifest_uses_fresh_extractor_per_video(tmp_path: Path, monkeypatch) -> None:
    instances: list[FakeExtractor] = []

    class FakeExtractor:
        def __init__(self, *_args, **_kwargs):
            self.calls: list[tuple[Path, float, float]] = []
            instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def extract(self, video_path: Path, start: float, end: float) -> FeatureOutput:
            self.calls.append((video_path, start, end))
            return FeatureOutput(np.ones((4, 6), dtype=np.float32), sampled_frames=4, missing_frames=0)

    monkeypatch.setattr(extract_features, "MouthSequenceExtractor", FakeExtractor)
    manifest = tmp_path / "train.jsonl"
    write_jsonl(
        manifest,
        [
            {"sample_id": "a2", "video_path": "a.mp4", "start_time": 2.0, "end_time": 3.0},
            {"sample_id": "b1", "video_path": "b.mp4", "start_time": 0.0, "end_time": 1.0},
            {"sample_id": "a1", "video_path": "a.mp4", "start_time": 0.0, "end_time": 1.0},
        ],
    )

    report = extract_features.extract_manifest(
        manifest,
        tmp_path / "features",
        tmp_path / "train_features.jsonl",
        tmp_path / "face_landmarker.task",
        target_fps=25.0,
        max_missing_ratio=0.25,
        include_velocity=True,
    )

    assert report == {"input": 3, "accepted": 3, "rejected": 0}
    assert len(instances) == 2
    assert [call[1] for call in instances[0].calls] == [0.0, 2.0]
