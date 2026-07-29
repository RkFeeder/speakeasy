from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import torch

from .io import read_jsonl


BLANK_TOKEN = "<blank>"
SPACE_TOKEN = "<space>"
CHARACTER_TOKENIZATION = "character"
JAMO_TOKENIZATION = "jamo"
TOKENIZATION_MODES = {CHARACTER_TOKENIZATION, JAMO_TOKENIZATION}
STANDARD_HANGUL_JAMO = tuple(
    chr(codepoint)
    for start, end in ((0x1100, 0x1112), (0x1161, 0x1175), (0x11A8, 0x11C2))
    for codepoint in range(start, end + 1)
)
INCOMPLETE_JAMO_PATTERN = re.compile(r"[\u1100-\u11ff]")


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^0-9a-z가-힣 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text: str, tokenization: str = CHARACTER_TOKENIZATION) -> list[str]:
    if tokenization not in TOKENIZATION_MODES:
        raise ValueError(f"Unsupported tokenization mode: {tokenization}")
    normalized = normalize_text(text)
    if tokenization == JAMO_TOKENIZATION:
        normalized = "".join(
            unicodedata.normalize("NFD", char) if 0xAC00 <= ord(char) <= 0xD7A3 else char
            for char in normalized
        )
    return [SPACE_TOKEN if char == " " else char for char in normalized]


class Vocabulary:
    def __init__(self, tokens: list[str], tokenization: str = CHARACTER_TOKENIZATION):
        if tokenization not in TOKENIZATION_MODES:
            raise ValueError(f"Unsupported tokenization mode: {tokenization}")
        self.tokens = tokens
        self.tokenization = tokenization
        self.token_to_id = {token: index for index, token in enumerate(tokens)}
        self.blank_id = self.token_to_id[BLANK_TOKEN]

    @classmethod
    def from_manifest(
        cls, manifest_path: Path, tokenization: str = CHARACTER_TOKENIZATION
    ) -> "Vocabulary":
        tokens = set(STANDARD_HANGUL_JAMO) if tokenization == JAMO_TOKENIZATION else set()
        for record in read_jsonl(manifest_path):
            tokens.update(token for token in tokenize_text(record["transcript"], tokenization) if token != SPACE_TOKEN)
        return cls([BLANK_TOKEN, SPACE_TOKEN] + sorted(tokens), tokenization)

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["tokens"], payload.get("tokenization", CHARACTER_TOKENIZATION))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"tokenization": self.tokenization, "tokens": self.tokens},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def encode(self, text: str) -> torch.Tensor:
        items = tokenize_text(text, self.tokenization)
        ids = [self.token_to_id[item] for item in items if item in self.token_to_id]
        return torch.tensor(ids, dtype=torch.long)

    def ctc_required_frames(self, text: str) -> int:
        ids = self.encode(text).tolist()
        repeated_neighbors = sum(left == right for left, right in zip(ids, ids[1:]))
        return len(ids) + repeated_neighbors

    def decode_ctc(self, ids: list[int]) -> str:
        decoded: list[str] = []
        previous = None
        for item in ids:
            if item != self.blank_id and item != previous:
                token = self.tokens[item]
                decoded.append(" " if token == SPACE_TOKEN else token)
            previous = item
        text = "".join(decoded).strip()
        if self.tokenization == JAMO_TOKENIZATION:
            text = unicodedata.normalize("NFC", text)
            text = INCOMPLETE_JAMO_PATTERN.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    def greedy_decode(self, log_probs: torch.Tensor) -> list[str]:
        predicted = torch.argmax(log_probs, dim=-1).transpose(0, 1).cpu().tolist()
        return [self.decode_ctc(sequence) for sequence in predicted]

    def __len__(self) -> int:
        return len(self.tokens)
