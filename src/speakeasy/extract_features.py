from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .features import MouthSequenceExtractor
from .io import read_jsonl, write_jsonl


def extract_manifest(manifest: Path, feature_dir: Path, output_manifest: Path, model_path: Path, target_fps: float, max_missing_ratio: float, include_velocity: bool, include_appearance: bool = False) -> dict[str, int]:
    feature_dir.mkdir(parents=True, exist_ok=True)
    valid: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []
    records = read_jsonl(manifest)
    records_by_video: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        records_by_video[str(record["video_path"])].append(record)
    progress = tqdm(total=len(records), desc=manifest.stem)
    for video_records in records_by_video.values():
        ordered_records = sorted(video_records, key=lambda item: float(item["start_time"]))
        # MediaPipe VIDEO timestamps must stay monotonic, so each video gets a fresh extractor.
        with MouthSequenceExtractor(model_path, target_fps, max_missing_ratio, include_velocity, include_appearance) as extractor:
            for record in ordered_records:
                try:
                    result = extractor.extract(Path(record["video_path"]), float(record["start_time"]), float(record["end_time"]))
                    feature_path = feature_dir / f"{record['sample_id']}.npz"
                    np.savez_compressed(feature_path, sequence=result.sequence)
                    valid.append({**record, "feature_path": str(feature_path), "num_frames": result.sampled_frames, "missing_frames": result.missing_frames, "feature_dim": int(result.sequence.shape[-1])})
                except (ValueError, OSError, RuntimeError) as error:
                    rejected.append({**record, "error": str(error)})
                finally:
                    progress.update(1)
    progress.close()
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
    parser.add_argument("--appearance", action="store_true", help="Add normalized mouth-crop DCT features")
    args = parser.parse_args()
    for split in ["train", "valid", "test"]:
        source = args.manifest_dir / f"{split}.jsonl"
        if source.exists():
            extract_manifest(source, args.feature_dir / split, args.manifest_dir / f"{split}_features.jsonl", args.model_path, args.target_fps, args.max_missing_ratio, not args.no_velocity, args.appearance)


if __name__ == "__main__":
    main()
