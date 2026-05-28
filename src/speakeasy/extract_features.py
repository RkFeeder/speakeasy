from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .features import MouthSequenceExtractor
from .io import read_jsonl, write_jsonl


def extract_manifest(manifest: Path, feature_dir: Path, output_manifest: Path, model_path: Path, target_fps: float, max_missing_ratio: float, include_velocity: bool) -> dict[str, int]:
    feature_dir.mkdir(parents=True, exist_ok=True)
    valid: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    records = read_jsonl(manifest)
    with MouthSequenceExtractor(model_path, target_fps, max_missing_ratio, include_velocity) as extractor:
        for record in tqdm(records, desc=manifest.stem):
            try:
                result = extractor.extract(Path(record["video_path"]), float(record["start_time"]), float(record["end_time"]))
                feature_path = feature_dir / f"{record['sample_id']}.npz"
                np.savez_compressed(feature_path, sequence=result.sequence)
                valid.append({**record, "feature_path": str(feature_path), "num_frames": result.sampled_frames, "missing_frames": result.missing_frames, "feature_dim": int(result.sequence.shape[-1])})
            except (ValueError, OSError, RuntimeError) as error:
                rejected.append({**record, "error": str(error)})
    write_jsonl(output_manifest, valid)
    report = {"input": len(records), "accepted": len(valid), "rejected": len(rejected), "rejections": rejected}
    output_manifest.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"input": len(records), "accepted": len(valid), "rejected": len(rejected)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--feature-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--model-path", type=Path, default=Path("assets/models/face_landmarker.task"))
    parser.add_argument("--target-fps", type=float, default=25.0)
    parser.add_argument("--max-missing-ratio", type=float, default=0.25)
    parser.add_argument("--no-velocity", action="store_true")
    args = parser.parse_args()
    for split in ["train", "valid", "test"]:
        source = args.manifest_dir / f"{split}.jsonl"
        if source.exists():
            extract_manifest(source, args.feature_dir / split, args.manifest_dir / f"{split}_features.jsonl", args.model_path, args.target_fps, args.max_missing_ratio, not args.no_velocity)


if __name__ == "__main__":
    main()
