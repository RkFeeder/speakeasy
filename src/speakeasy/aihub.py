from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .io import read_json, write_jsonl
from .text import normalize_text


@dataclass(frozen=True)
class SegmentRecord:
    sample_id: str
    video_path: str
    annotation_path: str
    transcript: str
    start_time: float
    end_time: float
    speaker_id: str
    angle: str
    topic: str
    split: str


def _split_for_speaker(speaker_id: str, train_ratio: float, valid_ratio: float) -> str:
    value = int(hashlib.sha1(speaker_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    if value < train_ratio:
        return "train"
    if value < train_ratio + valid_ratio:
        return "valid"
    return "test"


def _find_video(video_root: Path, video_name: str) -> Path | None:
    candidates = [video_root / video_name, video_root / Path(video_name).name]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = list(video_root.rglob(Path(video_name).name))
    return matches[0] if matches else None


def _safe_float(value: Any) -> float:
    return float(value)


def records_from_annotation(
    annotation_path: Path,
    video_root: Path,
    front_angle_only: bool,
    train_ratio: float,
    valid_ratio: float,
) -> list[SegmentRecord]:
    annotation = read_json(annotation_path)
    video_info = annotation.get("video_info", {})
    video_env = annotation.get("video_env", {})
    speaker_info = annotation.get("speaker_info", {})
    angle = str(video_env.get("angle", ""))
    if front_angle_only and angle and not angle.startswith("A"):
        return []
    video_name = str(video_info.get("video_name", ""))
    video_path = _find_video(video_root, video_name)
    if video_path is None:
        return []
    speaker_id = str(speaker_info.get("speaker_ID", annotation_path.stem))
    split = _split_for_speaker(speaker_id, train_ratio, valid_ratio)
    records: list[SegmentRecord] = []
    for sentence in annotation.get("sentence_info", []):
        transcript = normalize_text(str(sentence.get("sentence_text", "")))
        if not transcript:
            continue
        start = _safe_float(sentence.get("start_time", 0.0))
        end = _safe_float(sentence.get("end_time", 0.0))
        if end <= start:
            continue
        segment_id = str(sentence.get("id", f"{start:.3f}_{end:.3f}"))
        sample_id = f"{annotation_path.stem}_{segment_id}"
        records.append(
            SegmentRecord(
                sample_id=sample_id,
                video_path=str(video_path),
                annotation_path=str(annotation_path),
                transcript=transcript,
                start_time=start,
                end_time=end,
                speaker_id=speaker_id,
                angle=angle,
                topic=str(sentence.get("topic", "")),
                split=split,
            )
        )
    return records


def build_manifests(
    annotation_root: Path,
    video_root: Path,
    output_dir: Path,
    front_angle_only: bool = True,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> dict[str, int]:
    records: list[SegmentRecord] = []
    for annotation_path in sorted(annotation_root.rglob("*.json")):
        records.extend(
            records_from_annotation(
                annotation_path,
                video_root,
                front_angle_only,
                train_ratio,
                valid_ratio,
            )
        )
    groups = {"train": [], "valid": [], "test": []}
    for record in records:
        groups[record.split].append(asdict(record))
    for split, split_records in groups.items():
        write_jsonl(output_dir / f"{split}.jsonl", split_records)
    return {split: len(split_records) for split, split_records in groups.items()}
