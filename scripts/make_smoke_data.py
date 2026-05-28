from pathlib import Path

import numpy as np

from speakeasy.io import write_jsonl


root = Path("data/smoke")
manifest_dir = root / "manifests"
feature_dir = root / "features"
feature_dir.mkdir(parents=True, exist_ok=True)
items = {"train": ["물 주세요", "도와주세요", "감사합니다", "물 주세요"], "valid": ["물 주세요"], "test": ["도와주세요"]}
for split, texts in items.items():
    records = []
    for index, text in enumerate(texts):
        path = feature_dir / f"{split}_{index}.npz"
        sequence = np.random.default_rng(index).normal(size=(40, 240)).astype(np.float32)
        np.savez_compressed(path, sequence=sequence)
        records.append({"sample_id": f"{split}_{index}", "feature_path": str(path), "num_frames": 40, "transcript": text})
    write_jsonl(manifest_dir / f"{split}_features.jsonl", records)
print(manifest_dir)
