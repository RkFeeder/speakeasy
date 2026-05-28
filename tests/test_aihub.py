import json
from pathlib import Path

from speakeasy.aihub import build_manifests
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
