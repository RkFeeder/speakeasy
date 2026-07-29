import json
from pathlib import Path

from speakeasy.aihub import build_manifests, normalize_annotation_payload, records_from_payload
from speakeasy.io import read_jsonl


def test_build_manifest_from_official_schema(tmp_path: Path) -> None:
    annotations = tmp_path / "labels"
    videos = tmp_path / "videos"
    output = tmp_path / "manifests"
    annotations.mkdir()
    videos.mkdir()
    (videos / "speaker01.mp4").write_bytes(b"sample")
    payload = {
        "video_info": {"video_name": "speaker01.mp4"},
        "video_env": {"angle": "A"},
        "speaker_info": {"speaker_ID": "speaker01"},
        "sentence_info": [{"id": "0001", "topic": "일상생활", "sentence_text": "물 주세요.", "start_time": 0.2, "end_time": 1.2}],
    }
    (annotations / "sample.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    counts = build_manifests(annotations, videos, output, True, 1.0, 0.0)
    records = read_jsonl(output / "train.jsonl")
    assert counts["train"] == 1
    assert records[0]["transcript"] == "물 주세요"


def test_normalize_training_219_schema() -> None:
    payload = [
        {
            "Video_info": {"video_Name": "lip_sample.mp4"},
            "Video_env": {"Angle": "A"},
            "speaker_info": {"speaker_ID": "E073"},
            "Sentence_info": [
                {
                    "ID": 7,
                    "topic": "sports",
                    "sentence_text": "안녕하세요.",
                    "start_time": 1.0,
                    "end_time": 2.0,
                }
            ],
        }
    ]

    normalized = normalize_annotation_payload(payload)

    assert normalized["video_info"]["video_name"] == "lip_sample.mp4"
    assert normalized["video_env"]["angle"] == "A"
    assert normalized["sentence_info"][0]["id"] == 7


def test_records_skip_unknown_transcript_placeholders() -> None:
    payload = {
        "video_info": {"video_name": "sample.mp4"},
        "video_env": {"angle": "A"},
        "speaker_info": {"speaker_ID": "C282"},
        "sentence_info": [
            {
                "id": 1,
                "sentence_text": "정상 문장입니다.",
                "start_time": 0.0,
                "end_time": 1.0,
            },
            {
                "id": 2,
                "sentence_text": "알 수 없는 X 단어입니다.",
                "start_time": 1.0,
                "end_time": 2.0,
            },
        ],
    }

    records = records_from_payload(payload, "sample.mp4", "sample.json", "sample", True, 0.8, 0.1)

    assert [record.segment_id if hasattr(record, "segment_id") else record.sample_id for record in records] == ["sample_1"]
