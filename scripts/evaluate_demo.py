from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from speakeasy.demo_classifier import TemplateDemoClassifier, extract_video_sequence, load_demo_config


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    required = {"video_path", "phrase_id"}
    missing = required - set(rows[0].keys() if rows else [])
    if missing:
        raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the personalized DTW demo on labeled held-out clips.")
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with video_path,phrase_id columns.")
    parser.add_argument("--output", type=Path, default=Path("outputs/demo_eval_report.json"))
    args = parser.parse_args()

    config = load_demo_config(args.config)
    classifier = TemplateDemoClassifier(config)
    rows = read_manifest(args.manifest)
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    results = []
    correct = 0
    accepted = 0
    for row in rows:
        expected = row["phrase_id"]
        video_path = Path(row["video_path"])
        try:
            sequence = extract_video_sequence(video_path, config)
            prediction = classifier.predict(sequence)
            predicted = prediction.phrase_id if prediction.accepted else "REJECT"
            accepted += int(prediction.accepted)
            correct += int(predicted == expected)
            confusion[expected][predicted] += 1
            results.append({**row, "predicted": predicted, "message": prediction.message, "best_distance": prediction.best_distance, "scores": prediction.phrase_scores, "movement": prediction.movement})
        except Exception as error:
            confusion[expected]["ERROR"] += 1
            results.append({**row, "predicted": "ERROR", "error": str(error)})

    report = {
        "total": len(rows),
        "accepted": accepted,
        "accuracy_counting_rejects": correct / len(rows) if rows else 0.0,
        "confusion": {label: dict(counts) for label, counts in confusion.items()},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ["total", "accepted", "accuracy_counting_rejects", "confusion"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
