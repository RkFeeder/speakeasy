from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .io import read_jsonl
from .text import Vocabulary


class FeatureDataset(Dataset):
    def __init__(self, manifest_path: Path, vocabulary: Vocabulary):
        self.records = read_jsonl(manifest_path)
        self.vocabulary = vocabulary
        self.records = [
            record
            for record in self.records
            if vocabulary.ctc_required_frames(record["transcript"]) <= int(record["num_frames"])
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        sequence = torch.from_numpy(np.load(record["feature_path"])["sequence"]).float()
        target = self.vocabulary.encode(record["transcript"])
        return {"sequence": sequence, "target": target, "transcript": record["transcript"], "sample_id": record["sample_id"]}


def collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    sequences = [item["sequence"] for item in batch]
    targets = [item["target"] for item in batch]
    return {
        "sequences": pad_sequence(sequences, batch_first=True),
        "input_lengths": torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long),
        "targets": torch.cat(targets),
        "target_lengths": torch.tensor([target.numel() for target in targets], dtype=torch.long),
        "transcripts": [item["transcript"] for item in batch],
        "sample_ids": [item["sample_id"] for item in batch],
    }
