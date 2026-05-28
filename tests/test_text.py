from pathlib import Path

from speakeasy.io import write_jsonl
from speakeasy.text import Vocabulary, normalize_text


def test_normalize_text() -> None:
    assert normalize_text("  물 주세요!  ") == "물 주세요"


def test_vocabulary_ctc_decode(tmp_path: Path) -> None:
    manifest = tmp_path / "train.jsonl"
    write_jsonl(manifest, [{"transcript": "물 주세요"}])
    vocabulary = Vocabulary.from_manifest(manifest)
    sequence = vocabulary.encode("물 주세요").tolist()
    expanded = [value for item in sequence for value in (item, item, vocabulary.blank_id)]
    assert vocabulary.decode_ctc(expanded) == "물 주세요"
