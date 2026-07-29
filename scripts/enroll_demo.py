from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from speakeasy.demo_classifier import extract_video_sequence, load_demo_config, prepare_template, save_template


def expand_video_args(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        text = str(path)
        if any(char in text for char in "*?["):
            expanded.extend(Path(match) for match in sorted(glob.glob(text)))
        else:
            expanded.append(path)
    return expanded


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll personalized closed-vocabulary demo templates.")
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--phrase-id", required=True)
    parser.add_argument("--videos", nargs="+", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=1)
    args = parser.parse_args()

    config = load_demo_config(args.config)
    phrase = next((item for item in config.phrases if item.id == args.phrase_id), None)
    if phrase is None:
        raise SystemExit(f"Unknown phrase id: {args.phrase_id}")
    if not config.landmarker_path.exists():
        raise SystemExit(f"Missing MediaPipe model: {config.landmarker_path}. Run scripts/download_face_landmarker.py first.")

    videos = expand_video_args(args.videos)
    if not videos:
        raise SystemExit("No videos matched --videos. Check the path or wildcard.")

    accepted = []
    rejected = []
    for offset, video_path in enumerate(videos, start=args.start_index):
        try:
            sequence = extract_video_sequence(video_path, config)
            template, movement = prepare_template(sequence, config)
            output_path = phrase.template_dir / f"{args.phrase_id}_{offset:03d}.npz"
            save_template(template, output_path, phrase, video_path, movement)
            accepted.append({"video": str(video_path), "template": str(output_path), "movement": movement})
            print(f"enrolled {video_path} -> {output_path}")
        except Exception as error:
            rejected.append({"video": str(video_path), "error": str(error)})
            print(f"rejected {video_path}: {error}")

    report = {"phrase_id": args.phrase_id, "accepted": accepted, "rejected": rejected}
    phrase.template_dir.mkdir(parents=True, exist_ok=True)
    report_path = phrase.template_dir / "enrollment_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"accepted": len(accepted), "rejected": len(rejected), "report": str(report_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
