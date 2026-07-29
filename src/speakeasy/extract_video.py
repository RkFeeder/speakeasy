from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .features import MouthSequenceExtractor


def video_duration(video_path: Path) -> float:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(str(video_path))
    try:
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if np.isfinite(frames) and frames > 0 and np.isfinite(fps) and 0 < fps <= 240:
            return frames / fps
        fallback_fps = fps if np.isfinite(fps) and 0 < fps <= 240 else 30.0
        decoded_frames = 0
        last_timestamp_ms = 0.0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded_frames += 1
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if np.isfinite(timestamp_ms) and timestamp_ms >= last_timestamp_ms:
                last_timestamp_ms = timestamp_ms
    finally:
        capture.release()
    if decoded_frames <= 0:
        raise ValueError("unable to determine video duration")
    timestamp_duration = last_timestamp_ms / 1000.0 + 1.0 / fallback_fps
    frame_duration = decoded_frames / fallback_fps
    return max(timestamp_duration, frame_duration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/personal/features/personal_video.npz"))
    parser.add_argument("--model-path", type=Path, default=Path("assets/models/face_landmarker.task"))
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--target-fps", type=float, default=25.0)
    parser.add_argument("--max-missing-ratio", type=float, default=0.25)
    parser.add_argument("--no-velocity", action="store_true")
    parser.add_argument("--appearance", action="store_true", help="Add normalized mouth-crop DCT features")
    args = parser.parse_args()
    end = args.end if args.end is not None else video_duration(args.video)
    with MouthSequenceExtractor(args.model_path, args.target_fps, args.max_missing_ratio, not args.no_velocity, args.appearance) as extractor:
        result = extractor.extract(args.video, args.start, end)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, sequence=result.sequence)
    metadata = {
        "video_path": str(args.video),
        "output_path": str(args.output),
        "start_time": args.start,
        "end_time": end,
        "sampled_frames": result.sampled_frames,
        "missing_frames": result.missing_frames,
        "feature_dim": int(result.sequence.shape[-1]),
        "shape": list(result.sequence.shape),
    }
    metadata_path = args.output.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
