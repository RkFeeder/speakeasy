from pathlib import Path
import json

from speakeasy.io import write_jsonl
from speakeasy.text import JAMO_TOKENIZATION, STANDARD_HANGUL_JAMO, Vocabulary, normalize_text


def test_normalize_text() -> None:
    assert normalize_text("  물 주세요!  ") == "물 주세요"


def test_jamo_vocabulary_round_trip_recomposes_hangul(tmp_path: Path) -> None:
    manifest = tmp_path / "jamo.jsonl"
    write_jsonl(manifest, [{"transcript": "\ubb3c \uc8fc\uc138\uc694"}])
    vocabulary = Vocabulary.from_manifest(manifest, tokenization=JAMO_TOKENIZATION)

    sequence = vocabulary.encode("\ubb3c \uc8fc\uc138\uc694").tolist()
    expanded = [value for item in sequence for value in (item, item, vocabulary.blank_id)]

    assert vocabulary.tokenization == JAMO_TOKENIZATION
    assert vocabulary.decode_ctc(expanded) == "\ubb3c \uc8fc\uc138\uc694"
    assert len(sequence) > len("\ubb3c \uc8fc\uc138\uc694")


def test_old_vocabulary_file_defaults_to_character_tokenization(tmp_path: Path) -> None:
    path = tmp_path / "vocabulary.json"
    path.write_text(
        json.dumps({"tokens": ["<blank>", "<space>", "\ubb3c"]}, ensure_ascii=False),
        encoding="utf-8",
    )

    vocabulary = Vocabulary.load(path)

    assert vocabulary.tokenization == "character"


def test_ctc_required_frames_includes_repeated_neighbor_separator() -> None:
    vocabulary = Vocabulary(["<blank>", "<space>", "a"])

    assert vocabulary.ctc_required_frames("aa") == 3


def test_vocabulary_ctc_decode(tmp_path: Path) -> None:
    manifest = tmp_path / "train.jsonl"
    write_jsonl(manifest, [{"transcript": "물 주세요"}])
    vocabulary = Vocabulary.from_manifest(manifest)
    sequence = vocabulary.encode("물 주세요").tolist()
    expanded = [value for item in sequence for value in (item, item, vocabulary.blank_id)]
    assert vocabulary.decode_ctc(expanded) == "물 주세요"


def test_jamo_vocabulary_contains_complete_modern_hangul_inventory(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"transcript": "가"}\n', encoding="utf-8")

    vocabulary = Vocabulary.from_manifest(manifest, tokenization=JAMO_TOKENIZATION)

    assert set(STANDARD_HANGUL_JAMO).issubset(vocabulary.token_to_id)
    assert "\u11aa" in vocabulary.token_to_id


def test_jamo_decode_removes_uncomposed_fragments() -> None:
    vocabulary = Vocabulary(["<blank>", "<space>", "\u110b"], tokenization=JAMO_TOKENIZATION)

    assert vocabulary.decode_ctc([2]) == ""
