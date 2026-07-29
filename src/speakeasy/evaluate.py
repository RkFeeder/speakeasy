from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import FeatureDataset, collate_batch
from .metrics import evaluate_texts
from .model import VisualSpeechCTC
from .text import Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/test_features.jsonl"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    vocabulary = Vocabulary.load(args.vocabulary)
    dataset = FeatureDataset(args.manifest, vocabulary)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    training = checkpoint["config"]["training"]
    model = VisualSpeechCTC(checkpoint["input_dim"], checkpoint["vocab_size"], int(training["hidden_size"]), int(training["num_layers"]), float(training["dropout"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []
    with torch.no_grad():
        for batch in loader:
            log_probs = model(batch["sequences"].to(device), batch["input_lengths"].to(device))
            references.extend(batch["transcripts"])
            hypotheses.extend(vocabulary.greedy_decode(log_probs))
    output = {"metrics": evaluate_texts(references, hypotheses), "predictions": [{"reference": reference, "hypothesis": hypothesis} for reference, hypothesis in zip(references, hypotheses)]}
    serialized = json.dumps(output, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
        print(json.dumps({"metrics": output["metrics"], "predictions": len(output["predictions"]), "output": str(args.output)}, ensure_ascii=False, indent=2))
    else:
        print(serialized)


if __name__ == "__main__":
    main()
