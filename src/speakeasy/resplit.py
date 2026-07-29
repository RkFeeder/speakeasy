from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_jsonl


SPLITS = ("train", "valid", "test")


def resplit_feature_manifests(
    input_dir: Path,
    output_dir: Path,
    train_ratio: float = 2 / 3,
    valid_ratio: float = 1 / 6,
    seed: int = 42,
) -> dict[str, Any]:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < valid_ratio < 1.0 or train_ratio + valid_ratio >= 1.0:
        raise ValueError("valid_ratio must be positive and leave room for a test split")

    records: list[dict[str, Any]] = []
    for split in SPLITS:
        path = input_dir / f"{split}_features.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing feature manifest: {path}")
        records.extend(read_jsonl(path))
    if not records:
        raise ValueError("feature manifests contain no records")

    sample_counts = Counter(str(record.get("sample_id", "")) for record in records)
    duplicates = sorted(sample_id for sample_id, count in sample_counts.items() if not sample_id or count > 1)
    if duplicates:
        raise ValueError(f"Feature manifests contain duplicate or empty sample IDs: {duplicates[:5]}")

    videos_by_speaker: dict[str, set[str]] = defaultdict(set)
    for record in records:
        speaker_id = str(record.get("speaker_id", "")).strip()
        video_member = str(record.get("video_member", "")).strip()
        if not speaker_id or not video_member:
            raise ValueError(f"Record {record['sample_id']} is missing speaker_id or video_member")
        videos_by_speaker[speaker_id].add(video_member)

    assignment: dict[tuple[str, str], str] = {}
    speaker_videos: dict[str, dict[str, list[str]]] = {}
    for speaker_id, video_set in sorted(videos_by_speaker.items()):
        videos = sorted(video_set)
        if len(videos) < 3:
            raise ValueError(f"Speaker {speaker_id} needs at least three videos for train/valid/test")
        random.Random(f"{seed}:{speaker_id}").shuffle(videos)
        valid_count = max(1, round(len(videos) * valid_ratio))
        test_count = max(1, len(videos) - round(len(videos) * (train_ratio + valid_ratio)))
        if valid_count + test_count >= len(videos):
            raise ValueError(f"Speaker {speaker_id} does not have enough videos for the requested ratios")
        train_count = len(videos) - valid_count - test_count
        split_videos = {
            "train": videos[:train_count],
            "valid": videos[train_count : train_count + valid_count],
            "test": videos[train_count + valid_count :],
        }
        speaker_videos[speaker_id] = split_videos
        for split, members in split_videos.items():
            for video_member in members:
                assignment[(speaker_id, video_member)] = split

    groups: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for record in records:
        key = (str(record["speaker_id"]), str(record["video_member"]))
        split = assignment[key]
        groups[split].append({**record, "split": split})
    for split in SPLITS:
        groups[split].sort(key=lambda record: str(record["sample_id"]))
        write_jsonl(output_dir / f"{split}_features.jsonl", groups[split])

    report = {
        "strategy": "mixed speakers with whole-video holdouts per speaker",
        "seed": seed,
        "ratios": {"train": train_ratio, "valid": valid_ratio, "test": 1.0 - train_ratio - valid_ratio},
        "segments": {split: len(groups[split]) for split in SPLITS},
        "videos": {
            split: sum(len(speaker_videos[speaker][split]) for speaker in speaker_videos)
            for split in SPLITS
        },
        "speakers": {
            split: sorted({str(record["speaker_id"]) for record in groups[split]})
            for split in SPLITS
        },
        "speaker_videos": speaker_videos,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resplit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Resplit extracted AI Hub features by whole video within each speaker")
    parser.add_argument("--input", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests_mixed"))
    parser.add_argument("--train-ratio", type=float, default=2 / 3)
    parser.add_argument("--valid-ratio", type=float, default=1 / 6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = resplit_feature_manifests(
        args.input,
        args.output,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
