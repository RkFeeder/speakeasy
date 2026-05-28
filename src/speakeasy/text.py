from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from .io import read_jsonl


BLANK_TOKEN = "<blank>"
SPACE_TOKEN = "<space>"


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^0-9a-z가-힣 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Vocabulary:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.token_to_id = {token: index for index, token in enumerate(tokens)}
        self.blank_id = self.token_to_id[BLANK_TOKEN]

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "Vocabulary":
        chars = set()
        for record in read_jsonl(manifest_path):
            chars.update(normalize_text(record["transcript"]).replace(" ", ""))
        return cls([BLANK_TOKEN, SPACE_TOKEN] + sorted(chars))

    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(json.loads(path.read_text(encoding="utf-8"))["tokens"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tokens": self.tokens}, ensure_ascii=False, indent=2), encoding="utf-8")

    def encode(self, text: str) -> torch.Tensor:
        items = [SPACE_TOKEN if char == " " else char for char in normalize_text(text)]
        ids = [self.token_to_id[item] for item in items if item in self.token_to_id]
        return torch.tensor(ids, dtype=torch.long)

    def decode_ctc(self, ids: list[int]) -> str:
        decoded: list[str] = []
        previous = None
        for item in ids:
            if item != self.blank_id and item != previous:
                token = self.tokens[item]
                decoded.append(" " if token == SPACE_TOKEN else token)
            previous = item
        return "".join(decoded).strip()

    def greedy_decode(self, log_probs: torch.Tensor) -> list[str]:
        predicted = torch.argmax(log_probs, dim=-1).transpose(0, 1).cpu().tolist()
        return [self.decode_ctc(sequence) for sequence in predicted]

    def __len__(self) -> int:
        return len(self.tokens)
