from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .demo_classifier import mouth_motion_energy
from .extract_video import video_duration
from .features import MouthSequenceExtractor
from .model import VisualSpeechCTC
from .text import Vocabulary


@dataclass(frozen=True)
class SentenceRecognizerConfig:
    checkpoint_path: Path
    vocabulary_path: Path
    landmarker_path: Path
    target_fps: float
    max_missing_ratio: float
    trim_energy_threshold: float
    trim_padding_frames: int
    min_active_frames: int
    min_trimmed_frames: int
    min_peak_energy: float
    max_video_seconds: float
    min_token_probability: float
    max_blank_ratio: float
    quality_good_probability: float
    quality_fair_probability: float


@dataclass(frozen=True)
class SentencePrediction:
    accepted: bool
    text: str | None
    message: str
    quality: str
    token_probability: float | None
    blank_ratio: float | None
    movement: dict[str, float | int]
    device: str


def _resolve_path(base_dir: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def load_sentence_config(path: Path) -> SentenceRecognizerConfig:
    if not path.exists():
        raise FileNotFoundError(f"AI Hub demo configuration not found: {path}")
    base_dir = path.parent.parent
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model = raw.get("model", {})
    features = raw.get("features", {})
    rejection = raw.get("rejection", {})
    return SentenceRecognizerConfig(
        checkpoint_path=_resolve_path(base_dir, model.get("checkpoint_path", "outputs/aihub_baseline/best.pt")),
        vocabulary_path=_resolve_path(base_dir, model.get("vocabulary_path", "outputs/aihub_baseline/vocabulary.json")),
        landmarker_path=_resolve_path(base_dir, features.get("landmarker_path", "assets/models/face_landmarker.task")),
        target_fps=float(features.get("target_fps", 25.0)),
        max_missing_ratio=float(features.get("max_missing_ratio", 0.25)),
        trim_energy_threshold=float(rejection.get("trim_energy_threshold", 0.0025)),
        trim_padding_frames=int(rejection.get("trim_padding_frames", 3)),
        min_active_frames=int(rejection.get("min_active_frames", 5)),
        min_trimmed_frames=int(rejection.get("min_trimmed_frames", 8)),
        min_peak_energy=float(rejection.get("min_peak_energy", 0.006)),
        max_video_seconds=float(rejection.get("max_video_seconds", 12.0)),
        min_token_probability=float(rejection.get("min_token_probability", 0.30)),
        max_blank_ratio=float(rejection.get("max_blank_ratio", 0.98)),
        quality_good_probability=float(rejection.get("quality_good_probability", 0.75)),
        quality_fair_probability=float(rejection.get("quality_fair_probability", 0.50)),
    )


def validate_sentence_assets(config: SentenceRecognizerConfig, require_landmarker: bool = True) -> list[str]:
    problems: list[str] = []
    if not config.checkpoint_path.exists():
        problems.append(f"Missing AI Hub checkpoint: {config.checkpoint_path}")
    if not config.vocabulary_path.exists():
        problems.append(f"Missing AI Hub vocabulary: {config.vocabulary_path}")
    if require_landmarker and not config.landmarker_path.exists():
        problems.append(f"Missing MediaPipe model: {config.landmarker_path}")
    return problems


class AIHubSentenceRecognizer:
    def __init__(self, config: SentenceRecognizerConfig, device: torch.device | None = None):
        self.config = config
        problems = validate_sentence_assets(config, require_landmarker=False)
        if problems:
            raise FileNotFoundError("; ".join(problems))
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocabulary = Vocabulary.load(config.vocabulary_path)
        checkpoint = torch.load(config.checkpoint_path, map_location=self.device, weights_only=True)
        self._validate_checkpoint(checkpoint)
        training = checkpoint["config"]["training"]
        self.input_dim = int(checkpoint["input_dim"])
        self.model = VisualSpeechCTC(
            self.input_dim,
            int(checkpoint["vocab_size"]),
            int(training["hidden_size"]),
            int(training["num_layers"]),
            float(training["dropout"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def predict_video(self, video_path: Path) -> SentencePrediction:
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        duration = video_duration(video_path)
        if duration > self.config.max_video_seconds:
            return SentencePrediction(
                False,
                None,
                f"영상은 {self.config.max_video_seconds:g}초 이하로 녹화해 주세요",
                "판정 보류",
                None,
                None,
                {},
                str(self.device),
            )
        if not self.config.landmarker_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe model: {self.config.landmarker_path}")
        include_appearance = self.input_dim in {216, 336}
        include_velocity = self.input_dim in {240, 336}
        with MouthSequenceExtractor(
            self.config.landmarker_path,
            self.config.target_fps,
            self.config.max_missing_ratio,
            include_velocity=include_velocity,
            include_appearance=include_appearance,
        ) as extractor:
            sequence = extractor.extract(video_path, 0.0, duration).sequence
        return self.predict_sequence(sequence)

    def predict_sequence(self, sequence: np.ndarray) -> SentencePrediction:
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2:
            raise ValueError(f"expected a 2D feature sequence, got shape {sequence.shape}")
        if sequence.shape[1] != self.input_dim:
            raise ValueError(f"checkpoint expects {self.input_dim} features, got {sequence.shape[1]}")

        trimmed, movement = self._trim_sequence(sequence)
        if not self._has_sufficient_movement(movement):
            return SentencePrediction(
                False,
                None,
                "입 움직임이 충분하지 않습니다",
                "판정 보류",
                None,
                None,
                movement,
                str(self.device),
            )

        inputs = torch.from_numpy(trimmed).unsqueeze(0).to(self.device)
        lengths = torch.tensor([trimmed.shape[0]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            log_probs = self.model(inputs, lengths)

        path = torch.argmax(log_probs[:, 0, :], dim=-1)
        text = self.vocabulary.decode_ctc(path.cpu().tolist())
        probabilities = log_probs[:, 0, :].exp()
        selected = probabilities.gather(1, path.unsqueeze(1)).squeeze(1)
        nonblank = path != self.vocabulary.blank_id
        token_probability = float(selected[nonblank].mean().item()) if bool(nonblank.any()) else 0.0
        blank_ratio = float((~nonblank).float().mean().item())
        quality = self._quality_label(token_probability)

        if not text or token_probability < self.config.min_token_probability or blank_ratio > self.config.max_blank_ratio:
            return SentencePrediction(
                False,
                None,
                "문장을 안정적으로 판별하지 못했습니다. 다시 시도해 주세요",
                "판정 보류",
                token_probability,
                blank_ratio,
                movement,
                str(self.device),
            )
        return SentencePrediction(
            True,
            text,
            "인식되었습니다",
            quality,
            token_probability,
            blank_ratio,
            movement,
            str(self.device),
        )

    def _trim_sequence(self, sequence: np.ndarray) -> tuple[np.ndarray, dict[str, float | int]]:
        energy = mouth_motion_energy(sequence)
        active = np.flatnonzero(energy >= self.config.trim_energy_threshold)
        movement: dict[str, float | int] = {
            "frames": int(sequence.shape[0]),
            "active_frames": int(active.size),
            "peak_energy": float(np.max(energy)) if energy.size else 0.0,
            "mean_energy": float(np.mean(energy)) if energy.size else 0.0,
        }
        if active.size == 0:
            return sequence[:0], {**movement, "trimmed_frames": 0}
        start = max(0, int(active[0]) - self.config.trim_padding_frames)
        end = min(sequence.shape[0], int(active[-1]) + self.config.trim_padding_frames + 1)
        trimmed = sequence[start:end]
        return trimmed, {**movement, "trimmed_frames": int(trimmed.shape[0])}

    def _has_sufficient_movement(self, movement: dict[str, float | int]) -> bool:
        return (
            int(movement.get("active_frames", 0)) >= self.config.min_active_frames
            and int(movement.get("trimmed_frames", 0)) >= self.config.min_trimmed_frames
            and float(movement.get("peak_energy", 0.0)) >= self.config.min_peak_energy
        )

    def _quality_label(self, token_probability: float) -> str:
        if token_probability >= self.config.quality_good_probability:
            return "좋음"
        if token_probability >= self.config.quality_fair_probability:
            return "보통"
        return "낮음"

    def _validate_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        required = {"model", "input_dim", "vocab_size", "config"}
        missing = required.difference(checkpoint)
        if missing:
            raise ValueError(f"Invalid checkpoint; missing fields: {', '.join(sorted(missing))}")
        if int(checkpoint["vocab_size"]) != len(self.vocabulary):
            raise ValueError(
                "Checkpoint and vocabulary do not match: "
                f"{checkpoint['vocab_size']} model tokens vs {len(self.vocabulary)} vocabulary tokens"
            )
        training = checkpoint.get("config", {}).get("training", {})
        training_required = {"hidden_size", "num_layers", "dropout"}
        missing_training = training_required.difference(training)
        if missing_training:
            raise ValueError(f"Invalid checkpoint training config: {', '.join(sorted(missing_training))}")
