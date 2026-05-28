from __future__ import annotations

import argparse
import json
from pathlib import Path

from .aihub import build_manifests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/manifests"))
    parser.add_argument("--all-angles", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    args = parser.parse_args()
    counts = build_manifests(args.annotations, args.videos, args.output, not args.all_angles, args.train_ratio, args.valid_ratio)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
