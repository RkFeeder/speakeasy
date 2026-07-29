from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import FeatureDataset, collate_batch
from .io import seed_everything
from .metrics import evaluate_texts
from .model import VisualSpeechCTC
from .text import Vocabulary


def run_epoch(model: VisualSpeechCTC, loader: DataLoader, criterion: nn.CTCLoss, device: torch.device, optimizer: AdamW | None, gradient_clip: float) -> dict[str, object]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    references: list[str] = []
    hypotheses: list[str] = []
    vocabulary = loader.dataset.vocabulary
    for batch in tqdm(loader, leave=False):
        sequences = batch["sequences"].to(device)
        input_lengths = batch["input_lengths"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)
        with torch.set_grad_enabled(training):
            log_probs = model(sequences, input_lengths)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
        total_loss += float(loss.item())
        references.extend(batch["transcripts"])
        hypotheses.extend(vocabulary.greedy_decode(log_probs.detach()))
    metrics = evaluate_texts(references, hypotheses) if references else {"cer": 0.0, "wer": 0.0}
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training = config["training"]
    seed_everything(int(config["seed"]))
    args.output.mkdir(parents=True, exist_ok=True)
    tokenization = str(config.get("text", {}).get("tokenization", "character"))
    vocabulary = Vocabulary.from_manifest(args.manifests / "train_features.jsonl", tokenization=tokenization)
    vocabulary.save(args.output / "vocabulary.json")
    train_data = FeatureDataset(args.manifests / "train_features.jsonl", vocabulary)
    valid_data = FeatureDataset(args.manifests / "valid_features.jsonl", vocabulary)
    if not train_data:
        raise ValueError("training manifest has no valid samples")
    input_dim = int(train_data[0]["sequence"].shape[-1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        json.dumps(
            {
                "device": str(device),
                "device_name": device_name,
                "train_samples": len(train_data),
                "valid_samples": len(valid_data),
                "vocabulary_size": len(vocabulary),
                "tokenization": vocabulary.tokenization,
                "input_dim": input_dim,
            },
            ensure_ascii=False,
        )
    )
    model = VisualSpeechCTC(input_dim, len(vocabulary), int(training["hidden_size"]), int(training["num_layers"]), float(training["dropout"])).to(device)
    if "blank_bias" in training:
        with torch.no_grad():
            model.projection[-1].bias[vocabulary.blank_id] = float(training["blank_bias"])
    optimizer = AdamW(model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    criterion = nn.CTCLoss(blank=vocabulary.blank_id, zero_infinity=True)
    train_loader = DataLoader(train_data, batch_size=int(training["batch_size"]), shuffle=True, num_workers=int(training["num_workers"]), collate_fn=collate_batch)
    valid_loader = DataLoader(valid_data, batch_size=int(training["batch_size"]), shuffle=False, num_workers=int(training["num_workers"]), collate_fn=collate_batch)
    best_cer = float("inf")
    history: list[dict[str, object]] = []
    for epoch in range(1, int(training["epochs"]) + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer, float(training["gradient_clip"]))
        valid_metrics = run_epoch(model, valid_loader, criterion, device, None, float(training["gradient_clip"])) if len(valid_data) else {"loss": 0.0, "cer": 0.0, "wer": 0.0}
        result = {"epoch": epoch, "train": train_metrics, "valid": valid_metrics}
        history.append(result)
        print(json.dumps(result, ensure_ascii=False))
        if valid_metrics["cer"] <= best_cer:
            best_cer = float(valid_metrics["cer"])
            torch.save({"model": model.state_dict(), "input_dim": input_dim, "vocab_size": len(vocabulary), "config": config}, args.output / "best.pt")
    (args.output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
