from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np

from speakeasy import aihub_archive
from speakeasy.features import FeatureOutput
from speakeasy.io import read_jsonl


def add_bytes(archive: tarfile.TarFile, name: str, content: bytes) -> None:
    member = tarfile.TarInfo(name)
    member.size = len(content)
    archive.addfile(member, io.BytesIO(content))


def training_219_payload(video_name: str, speaker_id: str) -> bytes:
    payload = [
        {
            "Video_info": {"video_Name": video_name},
            "Video_env": {"Angle": "A"},
            "speaker_info": {"speaker_ID": speaker_id},
            "Sentence_info": [
                {
                    "ID": 1,
                    "topic": "daily",
                    "sentence_text": "물 주세요.",
                    "start_time": 0.1,
                    "end_time": 0.8,
                }
            ],
        }
    ]
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def make_archives(tmp_path: Path) -> tuple[Path, Path]:
    inner_buffer = io.BytesIO()
    with tarfile.open(fileobj=inner_buffer, mode="w") as inner:
        add_bytes(inner, "TS219/group/video_a.mp4", b"video-a")
        add_bytes(inner, "TS219/group/video_b.mp4", b"video-b")
        add_bytes(inner, "TS219/group/video_a.wav", b"audio")
    inner_bytes = inner_buffer.getvalue()

    video_package = tmp_path / "TS219.tar.part0"
    with tarfile.open(video_package, mode="w") as outer:
        offset = 0
        for start in range(0, len(inner_bytes), 1024):
            chunk = inner_bytes[start : start + 1024]
            add_bytes(outer, f"package/TS219.tar.part{offset}", chunk)
            offset += len(chunk)

    label_archive = tmp_path / "TL219.tar.part0"
    with tarfile.open(label_archive, mode="w") as labels:
        add_bytes(labels, "TL219/video_a.json", training_219_payload("video_a.mp4", "speaker-a"))
        add_bytes(labels, "TL219/video_b.json", training_219_payload("video_b.mp4", "speaker-b"))
    return video_package, label_archive


def test_inspect_and_prepare_nested_archives(tmp_path: Path) -> None:
    video_package, label_archive = make_archives(tmp_path)

    inspection = aihub_archive.inspect_archives(video_package, label_archive)
    report = aihub_archive.build_archive_manifests(
        video_package,
        label_archive,
        tmp_path / "manifests",
        train_ratio=1.0,
        valid_ratio=0.0,
        small_subset_holdout=False,
    )

    assert inspection["mp4_files"] == 2
    assert inspection["wav_files"] == 1
    assert inspection["matched_video_labels"] == 2
    assert report["splits"]["train"] == 2
    records = read_jsonl(tmp_path / "manifests" / "train.jsonl")
    assert records[0]["video_member"].endswith(".mp4")
    assert records[0]["transcript"] == "물 주세요"


def test_extracts_one_temporary_video_and_removes_it(tmp_path: Path, monkeypatch) -> None:
    video_package, label_archive = make_archives(tmp_path)
    manifests = tmp_path / "manifests"
    features = tmp_path / "features"
    temporary = tmp_path / "temporary"
    model_path = tmp_path / "face_landmarker.task"
    model_path.write_bytes(b"model")
    aihub_archive.build_archive_manifests(
        video_package,
        label_archive,
        manifests,
        train_ratio=1.0,
        valid_ratio=0.0,
        small_subset_holdout=False,
    )

    class FakeExtractor:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def extract(self, video_path: Path, _start: float, _end: float) -> FeatureOutput:
            assert video_path.exists()
            return FeatureOutput(np.ones((8, 6), dtype=np.float32), 8, 0)

    monkeypatch.setattr(aihub_archive, "MouthSequenceExtractor", FakeExtractor)

    result = aihub_archive.extract_archive_features(
        video_package,
        manifests,
        features,
        temporary,
        model_path,
        reserve_bytes=0,
        limit_videos=1,
    )

    assert result["processed_videos"] == 1
    assert result["accepted"]["train"] == 1
    assert not list(temporary.glob("*.mp4"))
    feature_records = read_jsonl(manifests / "train_features.jsonl")
    assert len(feature_records) == 1
    assert Path(feature_records[0]["feature_path"]).exists()


def test_two_speaker_fallback_keeps_test_speaker_unseen() -> None:
    records = [
        {"sample_id": f"a{index}", "speaker_id": "E073", "video_member": f"a{index}.mp4", "split": "train"}
        for index in range(3)
    ] + [
        {"sample_id": f"b{index}", "speaker_id": "E074", "video_member": f"b{index}.mp4", "split": "train"}
        for index in range(2)
    ]

    groups, strategy = aihub_archive._split_archive_records(records, 0.8, 0.1, True)

    assert groups["train"]
    assert groups["valid"]
    assert {record["speaker_id"] for record in groups["test"]} == {"E074"}
    assert not ({record["video_member"] for record in groups["train"]} & {record["video_member"] for record in groups["valid"]})
    assert strategy.startswith("two-speaker holdout")


def test_five_speaker_fallback_uses_disjoint_holdouts() -> None:
    records = [
        {
            "sample_id": f"{speaker}-{index}",
            "speaker_id": speaker,
            "video_member": f"{speaker}-{index}.mp4",
            "split": "train",
        }
        for speaker in ("C282", "C293", "C294", "C297", "C312")
        for index in range(2)
    ]

    groups, strategy = aihub_archive._split_archive_records(records, 0.8, 0.1, True)

    speaker_groups = [
        {record["speaker_id"] for record in groups[split]}
        for split in ("train", "valid", "test")
    ]
    assert all(speaker_groups)
    assert len(speaker_groups[0]) == 3
    assert len(speaker_groups[1]) == 1
    assert len(speaker_groups[2]) == 1
    assert not (speaker_groups[0] & speaker_groups[1])
    assert not (speaker_groups[0] & speaker_groups[2])
    assert not (speaker_groups[1] & speaker_groups[2])
    assert strategy.startswith("small-dataset speaker holdout")
