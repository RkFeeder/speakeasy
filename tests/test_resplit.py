from __future__ import annotations

from pathlib import Path

import pytest

from speakeasy.io import read_jsonl, write_jsonl
from speakeasy.resplit import resplit_feature_manifests


def _write_source_manifests(path: Path, videos_per_speaker: int = 12) -> None:
    records = []
    for speaker in ("E073", "E074"):
        for video_index in range(videos_per_speaker):
            video = f"{speaker}_{video_index:03}.mp4"
            for segment_index in range(2):
                records.append(
                    {
                        "sample_id": f"{speaker}_{video_index:03}_{segment_index}",
                        "speaker_id": speaker,
                        "video_member": video,
                        "feature_path": f"features/{speaker}_{video_index:03}_{segment_index}.npz",
                        "transcript": "test",
                        "num_frames": 20,
                        "split": "train",
                    }
                )
    write_jsonl(path / "train_features.jsonl", records[:16])
    write_jsonl(path / "valid_features.jsonl", records[16:32])
    write_jsonl(path / "test_features.jsonl", records[32:])


def test_resplit_keeps_whole_videos_and_both_speakers_in_each_split(tmp_path: Path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "mixed"
    _write_source_manifests(source)

    report = resplit_feature_manifests(source, output, seed=42)

    assert report["videos"] == {"train": 16, "valid": 4, "test": 4}
    assert report["segments"] == {"train": 32, "valid": 8, "test": 8}
    assert all(report["speakers"][split] == ["E073", "E074"] for split in ("train", "valid", "test"))
    video_splits: dict[tuple[str, str], set[str]] = {}
    for split in ("train", "valid", "test"):
        for record in read_jsonl(output / f"{split}_features.jsonl"):
            video_splits.setdefault((record["speaker_id"], record["video_member"]), set()).add(split)
    assert all(len(splits) == 1 for splits in video_splits.values())


def test_resplit_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_source_manifests(source)

    first = resplit_feature_manifests(source, tmp_path / "first", seed=7)
    second = resplit_feature_manifests(source, tmp_path / "second", seed=7)

    assert first["speaker_videos"] == second["speaker_videos"]


def test_resplit_rejects_speaker_with_too_few_videos(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_source_manifests(source, videos_per_speaker=2)

    with pytest.raises(ValueError, match="at least three videos"):
        resplit_feature_manifests(source, tmp_path / "mixed")
