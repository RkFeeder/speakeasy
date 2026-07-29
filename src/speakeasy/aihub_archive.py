from __future__ import annotations

import argparse
import bisect
import hashlib
import io
import json
import re
import shutil
import tarfile
from collections import defaultdict
from contextlib import AbstractContextManager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import numpy as np
from tqdm import tqdm

from .aihub import normalize_annotation_payload, records_from_payload
from .features import MouthSequenceExtractor
from .io import read_jsonl, write_jsonl


PART_SUFFIX = re.compile(r"\.part(\d+)$")
SPLITS = ("train", "valid", "test")


class SplitTarView(io.RawIOBase):
    """Seekable view that joins split TAR payloads stored inside an outer TAR."""

    def __init__(self, package_path: Path, parts: list[tarfile.TarInfo]):
        super().__init__()
        self.source = package_path.open("rb")
        self.starts: list[int] = []
        self.offsets: list[int] = []
        self.sizes: list[int] = []
        logical_offset = 0
        for part in parts:
            self.starts.append(logical_offset)
            self.offsets.append(part.offset_data)
            self.sizes.append(part.size)
            logical_offset += part.size
        self.length = logical_offset
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.length
        elif whence != io.SEEK_SET:
            raise ValueError(f"unsupported seek mode: {whence}")
        self.position = max(0, min(offset, self.length))
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.length - self.position
        size = min(size, self.length - self.position)
        output = bytearray()
        while size > 0:
            index = bisect.bisect_right(self.starts, self.position) - 1
            within_part = self.position - self.starts[index]
            amount = min(size, self.sizes[index] - within_part)
            self.source.seek(self.offsets[index] + within_part)
            chunk = self.source.read(amount)
            if not chunk:
                break
            output.extend(chunk)
            self.position += len(chunk)
            size -= len(chunk)
        return bytes(output)

    def close(self) -> None:
        if not self.closed:
            self.source.close()
        super().close()


class NestedSplitTar(AbstractContextManager["NestedSplitTar"]):
    def __init__(self, package_path: Path):
        self.package_path = package_path
        self.outer: tarfile.TarFile | None = None
        self.view: SplitTarView | None = None
        self.inner: tarfile.TarFile | None = None

    def __enter__(self) -> "NestedSplitTar":
        if not self.package_path.exists():
            raise FileNotFoundError(f"AI Hub video package not found: {self.package_path}")
        self.outer = tarfile.open(self.package_path, mode="r:*")
        parts = [member for member in self.outer.getmembers() if member.isfile()]
        if not parts:
            raise ValueError(f"No split TAR parts found in {self.package_path}")
        try:
            parts.sort(key=_part_offset)
        except ValueError as error:
            raise ValueError(f"Unexpected member in AI Hub split package: {error}") from error
        expected_offset = 0
        for part in parts:
            actual_offset = _part_offset(part)
            if actual_offset != expected_offset:
                raise ValueError(f"Missing split TAR data at byte {expected_offset}; found {actual_offset}")
            expected_offset += part.size
        self.view = SplitTarView(self.package_path, parts)
        self.inner = tarfile.open(fileobj=self.view, mode="r:")
        return self

    def __exit__(self, *_: object) -> None:
        if self.inner is not None:
            self.inner.close()
        if self.view is not None:
            self.view.close()
        if self.outer is not None:
            self.outer.close()

    def file_members(self, suffix: str | None = None) -> list[tarfile.TarInfo]:
        if self.inner is None:
            raise RuntimeError("NestedSplitTar must be opened with a context manager")
        members = [member for member in self.inner.getmembers() if member.isfile()]
        if suffix is None:
            return members
        return [member for member in members if member.name.lower().endswith(suffix.lower())]

    def member(self, name: str) -> tarfile.TarInfo:
        if self.inner is None:
            raise RuntimeError("NestedSplitTar must be opened with a context manager")
        return self.inner.getmember(name)

    def extractfile(self, member: tarfile.TarInfo) -> BinaryIO:
        if self.inner is None:
            raise RuntimeError("NestedSplitTar must be opened with a context manager")
        source = self.inner.extractfile(member)
        if source is None:
            raise OSError(f"Cannot read archive member: {member.name}")
        return source


def _part_offset(member: tarfile.TarInfo) -> int:
    match = PART_SUFFIX.search(member.name)
    if match is None:
        raise ValueError(member.name)
    return int(match.group(1))


def inspect_archives(video_package: Path, label_archive: Path) -> dict[str, Any]:
    with NestedSplitTar(video_package) as videos:
        mp4_members = videos.file_members(".mp4")
        wav_members = videos.file_members(".wav")
        outer_parts = len([member for member in videos.outer.getmembers() if member.isfile()]) if videos.outer else 0
    with tarfile.open(label_archive, mode="r:*") as labels:
        json_members = [member for member in labels.getmembers() if member.isfile() and member.name.lower().endswith(".json")]
    video_stems = {PurePosixPath(member.name).stem for member in mp4_members}
    label_stems = {PurePosixPath(member.name).stem for member in json_members}
    return {
        "video_package": str(video_package),
        "label_archive": str(label_archive),
        "split_parts": outer_parts,
        "mp4_files": len(mp4_members),
        "wav_files": len(wav_members),
        "json_files": len(json_members),
        "matched_video_labels": len(video_stems & label_stems),
        "videos_without_labels": sorted(video_stems - label_stems),
        "labels_without_videos": sorted(label_stems - video_stems),
        "mp4_total_bytes": sum(member.size for member in mp4_members),
        "largest_mp4_bytes": max((member.size for member in mp4_members), default=0),
    }


def build_archive_manifests(
    video_package: Path,
    label_archive: Path,
    output_dir: Path,
    front_angle_only: bool = True,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    small_subset_holdout: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with NestedSplitTar(video_package) as videos:
        video_members = videos.file_members(".mp4")
    videos_by_name = _unique_members_by_basename(video_members)
    all_records: list[dict[str, Any]] = []
    unmatched_labels: list[str] = []
    annotation_count = 0
    with tarfile.open(label_archive, mode="r:*") as labels:
        json_members = [member for member in labels.getmembers() if member.isfile() and member.name.lower().endswith(".json")]
        for label_member in tqdm(json_members, desc="labels"):
            source = labels.extractfile(label_member)
            if source is None:
                unmatched_labels.append(label_member.name)
                continue
            with source:
                payload = json.load(source)
            annotation = normalize_annotation_payload(payload)
            video_name = Path(str(annotation["video_info"]["video_name"])).name
            video_member = videos_by_name.get(video_name)
            if video_member is None:
                unmatched_labels.append(label_member.name)
                continue
            annotation_count += 1
            records = records_from_payload(
                payload,
                video_member.name,
                f"{label_archive}!{label_member.name}",
                PurePosixPath(label_member.name).stem,
                front_angle_only,
                train_ratio,
                valid_ratio,
            )
            for record in records:
                item = asdict(record)
                item["video_archive"] = str(video_package)
                item["video_member"] = video_member.name
                all_records.append(item)
    groups, split_strategy = _split_archive_records(
        all_records,
        train_ratio,
        valid_ratio,
        small_subset_holdout,
    )
    for split, records in groups.items():
        write_jsonl(output_dir / f"{split}.jsonl", records)
    report = {
        "annotations": annotation_count,
        "unmatched_labels": unmatched_labels,
        "split_strategy": split_strategy,
        "splits": {split: len(records) for split, records in groups.items()},
        "speakers": {
            split: len({str(record["speaker_id"]) for record in records})
            for split, records in groups.items()
        },
    }
    (output_dir / "archive_manifest.report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _split_archive_records(
    records: list[dict[str, Any]],
    train_ratio: float,
    valid_ratio: float,
    small_subset_holdout: bool,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    speakers = sorted({str(record["speaker_id"]) for record in records})
    if small_subset_holdout and len(speakers) == 2:
        training_speaker, test_speaker = speakers
        training_videos = sorted(
            {str(record["video_member"]) for record in records if str(record["speaker_id"]) == training_speaker},
            key=lambda name: hashlib.sha1(name.encode("utf-8")).hexdigest(),
        )
        validation_fraction = valid_ratio / max(train_ratio + valid_ratio, 1e-9)
        validation_count = max(1, round(len(training_videos) * validation_fraction))
        validation_videos = set(training_videos[:validation_count])
        groups: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
        for record in records:
            if str(record["speaker_id"]) == test_speaker:
                split = "test"
            elif str(record["video_member"]) in validation_videos:
                split = "valid"
            else:
                split = "train"
            item = {**record, "split": split}
            groups[split].append(item)
        return groups, "two-speaker holdout: one unseen test speaker; whole-video validation"

    if small_subset_holdout and 3 <= len(speakers) <= 10:
        ranked_speakers = sorted(
            speakers,
            key=lambda speaker: hashlib.sha1(speaker.encode("utf-8")).hexdigest(),
        )
        validation_speaker = ranked_speakers[-2]
        test_speaker = ranked_speakers[-1]
        groups = {split: [] for split in SPLITS}
        for record in records:
            speaker = str(record["speaker_id"])
            if speaker == test_speaker:
                split = "test"
            elif speaker == validation_speaker:
                split = "valid"
            else:
                split = "train"
            groups[split].append({**record, "split": split})
        return groups, (
            "small-dataset speaker holdout: disjoint train, validation, and test speakers"
        )

    groups = {split: [] for split in SPLITS}
    for record in records:
        groups[str(record["split"])].append(record)
    return groups, "speaker hash"


def extract_archive_features(
    video_package: Path,
    manifest_dir: Path,
    feature_dir: Path,
    temp_dir: Path,
    model_path: Path,
    target_fps: float = 25.0,
    max_missing_ratio: float = 0.25,
    include_velocity: bool = True,
    reserve_bytes: int = 1_073_741_824,
    limit_videos: int | None = None,
    include_appearance: bool = False,
) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {model_path}")
    feature_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    records = _load_manifest_records(manifest_dir)
    if not records:
        raise ValueError(f"No archive manifest records found in {manifest_dir}")
    records_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_video[str(record["video_member"])].append(record)

    accepted: dict[str, dict[str, dict[str, Any]]] = {split: {} for split in SPLITS}
    rejections: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for record in records:
        existing = _existing_feature_record(record, feature_dir)
        if existing is not None:
            accepted[str(record["split"])][str(record["sample_id"])] = existing

    processed_videos = 0
    with NestedSplitTar(video_package) as videos:
        for video_member_name in tqdm(sorted(records_by_video), desc="archive videos"):
            video_records = records_by_video[video_member_name]
            pending = [record for record in video_records if str(record["sample_id"]) not in accepted[str(record["split"])]]
            if not pending:
                continue
            if limit_videos is not None and processed_videos >= limit_videos:
                break
            member = videos.member(video_member_name)
            free_bytes = shutil.disk_usage(temp_dir).free
            required_bytes = member.size + reserve_bytes
            if free_bytes < required_bytes:
                raise OSError(
                    f"Not enough free space in {temp_dir}: need {required_bytes / 1024**3:.2f} GiB "
                    f"for the next temporary video, have {free_bytes / 1024**3:.2f} GiB"
                )
            temp_video = temp_dir / PurePosixPath(video_member_name).name
            try:
                if not temp_video.exists() or temp_video.stat().st_size != member.size:
                    temp_video.unlink(missing_ok=True)
                    with videos.extractfile(member) as source, temp_video.open("wb") as destination:
                        shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
                ordered = sorted(pending, key=lambda item: float(item["start_time"]))
                extractor: MouthSequenceExtractor | None = None
                last_timestamp: float | None = None
                try:
                    for record in ordered:
                        split = str(record["split"])
                        start_time = float(record["start_time"])
                        end_time = float(record["end_time"])
                        if extractor is None or (last_timestamp is not None and start_time <= last_timestamp):
                            if extractor is not None:
                                extractor.__exit__(None, None, None)
                            extractor = MouthSequenceExtractor(
                                model_path,
                                target_fps,
                                max_missing_ratio,
                                include_velocity,
                                include_appearance,
                            )
                            extractor.__enter__()
                        try:
                            result = extractor.extract(
                                temp_video,
                                start_time,
                                end_time,
                            )
                            feature_path = _feature_path(record, feature_dir)
                            feature_path.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(
                                feature_path,
                                sequence=result.sequence,
                                sampled_frames=result.sampled_frames,
                                missing_frames=result.missing_frames,
                            )
                            accepted[split][str(record["sample_id"])] = _feature_record(
                                record,
                                feature_path,
                                result.sampled_frames,
                                result.missing_frames,
                                int(result.sequence.shape[-1]),
                            )
                        except (ValueError, OSError, RuntimeError) as error:
                            rejections[split].append({**record, "error": str(error)})
                        finally:
                            last_timestamp = end_time
                finally:
                    if extractor is not None:
                        extractor.__exit__(None, None, None)
            finally:
                temp_video.unlink(missing_ok=True)
                processed_videos += 1
                _write_feature_progress(manifest_dir, accepted, rejections)

    return {
        "processed_videos": processed_videos,
        "accepted": {split: len(items) for split, items in accepted.items()},
        "rejected_this_run": {split: len(items) for split, items in rejections.items()},
    }


def _unique_members_by_basename(members: list[tarfile.TarInfo]) -> dict[str, tarfile.TarInfo]:
    result: dict[str, tarfile.TarInfo] = {}
    for member in members:
        name = PurePosixPath(member.name).name
        if name in result:
            raise ValueError(f"Duplicate video filename in archive: {name}")
        result[name] = member
    return result


def _load_manifest_records(manifest_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for split in SPLITS:
        path = manifest_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        for record in read_jsonl(path):
            records.append({**record, "split": split})
    return records


def _feature_path(record: dict[str, Any], feature_dir: Path) -> Path:
    return feature_dir / str(record["split"]) / f"{record['sample_id']}.npz"


def _feature_record(
    record: dict[str, Any],
    feature_path: Path,
    sampled_frames: int,
    missing_frames: int,
    feature_dim: int,
) -> dict[str, Any]:
    return {
        **record,
        "feature_path": str(feature_path),
        "num_frames": sampled_frames,
        "missing_frames": missing_frames,
        "feature_dim": feature_dim,
    }


def _existing_feature_record(record: dict[str, Any], feature_dir: Path) -> dict[str, Any] | None:
    feature_path = _feature_path(record, feature_dir)
    if not feature_path.exists():
        return None
    try:
        with np.load(feature_path) as data:
            sequence = data["sequence"]
            sampled_frames = int(data["sampled_frames"]) if "sampled_frames" in data else int(sequence.shape[0])
            missing_frames = int(data["missing_frames"]) if "missing_frames" in data else 0
            feature_dim = int(sequence.shape[-1])
    except (KeyError, OSError, ValueError):
        return None
    return _feature_record(record, feature_path, sampled_frames, missing_frames, feature_dim)


def _write_feature_progress(
    manifest_dir: Path,
    accepted: dict[str, dict[str, dict[str, Any]]],
    rejections: dict[str, list[dict[str, Any]]],
) -> None:
    for split in SPLITS:
        records = sorted(accepted[split].values(), key=lambda item: str(item["sample_id"]))
        output = manifest_dir / f"{split}_features.jsonl"
        write_jsonl(output, records)
        report = {
            "accepted": len(records),
            "rejected_this_run": len(rejections[split]),
            "rejections": rejections[split],
        }
        output.with_suffix(".report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-storage AI Hub nested-TAR processing")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Verify source/label archive pairing")
    _add_archive_arguments(inspect_parser)

    prepare_parser = subparsers.add_parser("prepare", help="Build manifests directly from archives")
    _add_archive_arguments(prepare_parser)
    prepare_parser.add_argument("--output", type=Path, default=Path("data/manifests"))
    prepare_parser.add_argument("--all-angles", action="store_true")
    prepare_parser.add_argument("--train-ratio", type=float, default=0.8)
    prepare_parser.add_argument("--valid-ratio", type=float, default=0.1)
    prepare_parser.add_argument(
        "--speaker-hash-only",
        action="store_true",
        help="Disable the two-speaker holdout fallback used by small subsets",
    )

    extract_parser = subparsers.add_parser("extract", help="Stream one video at a time into MediaPipe")
    extract_parser.add_argument("--video-package", type=Path, required=True)
    extract_parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    extract_parser.add_argument("--feature-dir", type=Path, default=Path("data/features"))
    extract_parser.add_argument("--temp-dir", type=Path, default=Path("data/aihub_temp"))
    extract_parser.add_argument("--model-path", type=Path, default=Path("assets/models/face_landmarker.task"))
    extract_parser.add_argument("--target-fps", type=float, default=25.0)
    extract_parser.add_argument("--max-missing-ratio", type=float, default=0.25)
    extract_parser.add_argument("--no-velocity", action="store_true")
    extract_parser.add_argument("--appearance", action="store_true", help="Add normalized mouth-crop DCT features")
    extract_parser.add_argument("--reserve-gb", type=float, default=1.0)
    extract_parser.add_argument("--limit-videos", type=int)

    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_archives(args.video_package, args.label_archive)
    elif args.command == "prepare":
        result = build_archive_manifests(
            args.video_package,
            args.label_archive,
            args.output,
            not args.all_angles,
            args.train_ratio,
            args.valid_ratio,
            not args.speaker_hash_only,
        )
    else:
        result = extract_archive_features(
            args.video_package,
            args.manifest_dir,
            args.feature_dir,
            args.temp_dir,
            args.model_path,
            args.target_fps,
            args.max_missing_ratio,
            not args.no_velocity,
            int(args.reserve_gb * 1024**3),
            args.limit_videos,
            args.appearance,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _add_archive_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--video-package", type=Path, required=True)
    parser.add_argument("--label-archive", type=Path, required=True)


if __name__ == "__main__":
    main()
