from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import yaml

from .features import MouthSequenceExtractor


@dataclass(frozen=True)
class DemoPhrase:
    id: str
    text: str
    template_dir: Path


@dataclass(frozen=True)
class DemoConfig:
    phrases: tuple[DemoPhrase, ...]
    landmarker_path: Path
    target_fps: float
    max_missing_ratio: float
    include_velocity: bool
    trim_energy_threshold: float
    trim_padding_frames: int
    min_active_frames: int
    min_trimmed_frames: int
    min_peak_energy: float
    max_distance: float
    min_second_best_ratio: float
    min_second_best_margin: float
    normalization_epsilon: float


@dataclass(frozen=True)
class Template:
    phrase_id: str
    path: Path
    sequence: np.ndarray


@dataclass(frozen=True)
class Prediction:
    accepted: bool
    phrase_id: str | None
    phrase_text: str | None
    message: str
    quality: str
    best_distance: float | None
    second_best_distance: float | None
    phrase_scores: dict[str, float]
    movement: dict[str, float | int]


def _resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path)


def load_demo_config(path: Path) -> DemoConfig:
    if not path.exists():
        raise FileNotFoundError(f"Demo configuration not found: {path}")
    base_dir = path.parent.parent
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    feature = raw.get("features", {})
    thresholds = raw.get("thresholds", {})
    phrases = tuple(
        DemoPhrase(
            id=str(item["id"]),
            text=str(item["text"]),
            template_dir=_resolve_path(base_dir, item["template_dir"]),
        )
        for item in raw.get("phrases", [])
    )
    if not phrases:
        raise ValueError("Demo configuration must define at least one phrase.")
    return DemoConfig(
        phrases=phrases,
        landmarker_path=_resolve_path(base_dir, feature.get("landmarker_path", "assets/models/face_landmarker.task")),
        target_fps=float(feature.get("target_fps", 25.0)),
        max_missing_ratio=float(feature.get("max_missing_ratio", 0.25)),
        include_velocity=bool(feature.get("include_velocity", True)),
        trim_energy_threshold=float(thresholds.get("trim_energy_threshold", 0.0025)),
        trim_padding_frames=int(thresholds.get("trim_padding_frames", 3)),
        min_active_frames=int(thresholds.get("min_active_frames", 5)),
        min_trimmed_frames=int(thresholds.get("min_trimmed_frames", 8)),
        min_peak_energy=float(thresholds.get("min_peak_energy", 0.006)),
        max_distance=float(thresholds.get("max_distance", 1.6)),
        min_second_best_ratio=float(thresholds.get("min_second_best_ratio", 1.12)),
        min_second_best_margin=float(thresholds.get("min_second_best_margin", 0.08)),
        normalization_epsilon=float(thresholds.get("normalization_epsilon", 1e-6)),
    )


def mouth_motion_energy(sequence: np.ndarray) -> np.ndarray:
    sequence = _as_2d_float(sequence)
    width = 120 if sequence.shape[1] in {120, 240} else sequence.shape[1] // 2 if sequence.shape[1] % 2 == 0 else sequence.shape[1]
    coordinates = sequence[:, :width]
    deltas = np.diff(coordinates, axis=0, prepend=coordinates[:1])
    return np.sqrt(np.mean(deltas * deltas, axis=1))


def trim_inactive_frames(sequence: np.ndarray, config: DemoConfig) -> tuple[np.ndarray, dict[str, float | int]]:
    sequence = _as_2d_float(sequence)
    energy = mouth_motion_energy(sequence)
    active = np.flatnonzero(energy >= config.trim_energy_threshold)
    movement = {
        "frames": int(sequence.shape[0]),
        "active_frames": int(active.size),
        "peak_energy": float(np.max(energy)) if energy.size else 0.0,
        "mean_energy": float(np.mean(energy)) if energy.size else 0.0,
    }
    if active.size == 0:
        return sequence[:0], {**movement, "trimmed_frames": 0}
    start = max(0, int(active[0]) - config.trim_padding_frames)
    end = min(sequence.shape[0], int(active[-1]) + config.trim_padding_frames + 1)
    trimmed = sequence[start:end]
    return trimmed, {**movement, "trimmed_frames": int(trimmed.shape[0])}


def has_sufficient_movement(movement: dict[str, float | int], config: DemoConfig) -> bool:
    return (
        int(movement.get("active_frames", 0)) >= config.min_active_frames
        and int(movement.get("trimmed_frames", 0)) >= config.min_trimmed_frames
        and float(movement.get("peak_energy", 0.0)) >= config.min_peak_energy
    )


def normalize_sequence(sequence: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    sequence = _as_2d_float(sequence)
    if sequence.shape[0] == 0:
        return sequence.copy()
    mean = sequence.mean(axis=0, keepdims=True)
    std = sequence.std(axis=0, keepdims=True)
    return ((sequence - mean) / np.maximum(std, epsilon)).astype(np.float32)


def dtw_distance(left: np.ndarray, right: np.ndarray) -> float:
    left = _as_2d_float(left)
    right = _as_2d_float(right)
    if left.shape[1] != right.shape[1]:
        raise ValueError(f"feature dimensions differ: {left.shape[1]} vs {right.shape[1]}")
    if left.shape[0] == 0 or right.shape[0] == 0:
        return float("inf")
    previous = np.full(right.shape[0] + 1, np.inf, dtype=np.float64)
    current = np.full(right.shape[0] + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0
    for i in range(1, left.shape[0] + 1):
        current[0] = np.inf
        distances = np.linalg.norm(right - left[i - 1], axis=1)
        for j, cost in enumerate(distances, start=1):
            current[j] = float(cost) + min(previous[j], current[j - 1], previous[j - 1])
        previous, current = current, previous
    return float(previous[right.shape[0]] / (left.shape[0] + right.shape[0]))


class TemplateDemoClassifier:
    def __init__(self, config: DemoConfig):
        self.config = config
        self.phrases = {phrase.id: phrase for phrase in config.phrases}
        self.templates = self._load_templates()

    def predict(self, sequence: np.ndarray) -> Prediction:
        trimmed, movement = trim_inactive_frames(sequence, self.config)
        if not has_sufficient_movement(movement, self.config):
            return Prediction(False, None, None, "입 움직임이 충분하지 않습니다", "낮음", None, None, {}, movement)
        if not self.templates:
            raise FileNotFoundError("No demo templates found. Run scripts/enroll_demo.py first.")
        normalized = normalize_sequence(trimmed, self.config.normalization_epsilon)
        phrase_scores: dict[str, float] = {}
        for phrase_id, templates in self.templates.items():
            distances = [dtw_distance(normalized, template.sequence) for template in templates]
            phrase_scores[phrase_id] = float(np.median(distances))
        ranked = sorted(phrase_scores.items(), key=lambda item: item[1])
        best_id, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else float("inf")
        if best_distance > self.config.max_distance:
            return Prediction(False, None, None, "다시 시도해 주세요", "낮음", best_distance, second_distance, phrase_scores, movement)
        ambiguous = (
            np.isfinite(second_distance)
            and second_distance / max(best_distance, self.config.normalization_epsilon) < self.config.min_second_best_ratio
            and second_distance - best_distance < self.config.min_second_best_margin
        )
        if ambiguous:
            return Prediction(False, None, None, "다시 시도해 주세요", "낮음", best_distance, second_distance, phrase_scores, movement)
        return Prediction(True, best_id, self.phrases[best_id].text, "인식되었습니다", _quality_label(best_distance, self.config.max_distance), best_distance, second_distance, phrase_scores, movement)

    def _load_templates(self) -> dict[str, list[Template]]:
        templates: dict[str, list[Template]] = {}
        missing: list[str] = []
        for phrase in self.config.phrases:
            if not phrase.template_dir.exists():
                missing.append(str(phrase.template_dir))
                continue
            phrase_templates = []
            for path in sorted(phrase.template_dir.glob("*.npz")):
                with np.load(path) as data:
                    sequence = data["sequence"]
                phrase_templates.append(Template(phrase.id, path, normalize_sequence(sequence, self.config.normalization_epsilon)))
            if phrase_templates:
                templates[phrase.id] = phrase_templates
            else:
                missing.append(str(phrase.template_dir))
        if missing:
            raise FileNotFoundError("Missing demo templates. Enroll each phrase first: " + ", ".join(missing))
        return templates


def extract_video_sequence(video_path: Path, config: DemoConfig, start_time: float = 0.0, end_time: float | None = None) -> np.ndarray:
    with MouthSequenceExtractor(config.landmarker_path, config.target_fps, config.max_missing_ratio, config.include_velocity) as extractor:
        if start_time == 0.0 and end_time is None:
            return extractor.extract_contiguous(video_path).sequence
        if end_time is None:
            end_time = _video_duration(video_path)
        return extractor.extract(video_path, start_time, end_time).sequence


def make_browser_playable_video(video_path: Path) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise RuntimeError("Webcam preview support is missing. Run: python -m pip install imageio-ffmpeg") from error
    output_path = video_path.with_name(f"{video_path.stem}_playable.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "unknown FFmpeg error"
        raise RuntimeError(f"Could not prepare the webcam preview: {detail}")
    return output_path


def prepare_template(sequence: np.ndarray, config: DemoConfig) -> tuple[np.ndarray, dict[str, float | int]]:
    trimmed, movement = trim_inactive_frames(sequence, config)
    if not has_sufficient_movement(movement, config):
        raise ValueError("insufficient mouth movement for enrollment")
    return normalize_sequence(trimmed, config.normalization_epsilon), movement


def validate_demo_assets(config: DemoConfig, require_templates: bool = True) -> list[str]:
    problems: list[str] = []
    if not config.landmarker_path.exists():
        problems.append(f"Missing MediaPipe model: {config.landmarker_path}")
    for phrase in config.phrases:
        if require_templates and not any(phrase.template_dir.glob("*.npz")):
            problems.append(f"Missing templates for '{phrase.text}': {phrase.template_dir}")
    return problems


def save_template(sequence: np.ndarray, output_path: Path, phrase: DemoPhrase, video_path: Path, movement: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, sequence=sequence, phrase_id=phrase.id, phrase_text=phrase.text, source_video=str(video_path), movement=movement)


def _as_2d_float(sequence: np.ndarray) -> np.ndarray:
    array = np.asarray(sequence, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"expected a 2D feature sequence, got shape {array.shape}")
    return array


def _quality_label(distance: float, threshold: float) -> str:
    ratio = distance / max(threshold, 1e-6)
    if ratio <= 0.55:
        return "좋음"
    if ratio <= 0.8:
        return "보통"
    return "낮음"


def _video_duration(video_path: Path) -> float:
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Cannot open video: {video_path}")
    try:
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if frames <= 0 or fps <= 0:
        raise ValueError(f"Cannot determine video duration: {video_path}")
    return frames / fps
