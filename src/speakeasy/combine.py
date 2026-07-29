from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_jsonl


SPLITS = ("train", "valid", "test")


def combine_feature_manifests(input_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    if len(input_dirs) < 2:
        raise ValueError("At least two feature-manifest directories are required")

    groups: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    seen_samples: set[str] = set()
    sample_splits: dict[str, str] = {}
    feature_dimensions: Counter[int] = Counter()
    source_counts: dict[str, dict[str, int]] = {}

    for input_dir in input_dirs:
        source_counts[str(input_dir)] = {}
        for split in SPLITS:
            manifest_path = input_dir / f"{split}_features.jsonl"
            if not manifest_path.exists():
                raise FileNotFoundError(f"Missing feature manifest: {manifest_path}")
            records = read_jsonl(manifest_path)
            source_counts[str(input_dir)][split] = len(records)
            for record in records:
                sample_id = str(record.get("sample_id", "")).strip()
                if not sample_id:
                    raise ValueError(f"Record in {manifest_path} has an empty sample_id")
                if sample_id in seen_samples:
                    previous = sample_splits[sample_id]
                    raise ValueError(
                        f"Duplicate sample_id {sample_id!r} in {previous} and {manifest_path}"
                    )
                feature_path = Path(str(record.get("feature_path", "")))
                if not feature_path.exists():
                    raise FileNotFoundError(
                        f"Feature file for {sample_id!r} does not exist: {feature_path}"
                    )
                feature_dim = int(record.get("feature_dim", 0))
                if feature_dim <= 0:
                    raise ValueError(f"Record {sample_id!r} has invalid feature_dim {feature_dim}")
                feature_dimensions[feature_dim] += 1
                seen_samples.add(sample_id)
                sample_splits[sample_id] = str(manifest_path)
                groups[split].append({**record, "split": split})

    if len(feature_dimensions) != 1:
        raise ValueError(f"Feature dimensions do not match: {dict(feature_dimensions)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, records in groups.items():
        records.sort(key=lambda record: str(record["sample_id"]))
        write_jsonl(output_dir / f"{split}_features.jsonl", records)

    report = {
        "strategy": "preserve each source manifest's existing splits",
        "sources": source_counts,
        "feature_dimension": next(iter(feature_dimensions)),
        "segments": {split: len(records) for split, records in groups.items()},
        "speakers": {
            split: sorted({str(record["speaker_id"]) for record in records})
            for split, records in groups.items()
        },
    }
    (output_dir / "combine_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine compatible extracted feature manifests")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = combine_feature_manifests(args.input, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
