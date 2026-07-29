from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from speakeasy.model import VisualSpeechCTC
from speakeasy.sentence_recognizer import (
    AIHubSentenceRecognizer,
    SentenceRecognizerConfig,
    validate_sentence_assets,
)


def make_recognizer_config(tmp_path: Path) -> SentenceRecognizerConfig:
    return SentenceRecognizerConfig(
        checkpoint_path=tmp_path / "best.pt",
        vocabulary_path=tmp_path / "vocabulary.json",
        landmarker_path=tmp_path / "face_landmarker.task",
        target_fps=25.0,
        max_missing_ratio=0.25,
        trim_energy_threshold=0.01,
        trim_padding_frames=1,
        min_active_frames=3,
        min_trimmed_frames=5,
        min_peak_energy=0.05,
        max_video_seconds=12.0,
        min_token_probability=0.30,
        max_blank_ratio=0.98,
        quality_good_probability=0.75,
        quality_fair_probability=0.50,
    )


def write_constant_token_checkpoint(config: SentenceRecognizerConfig) -> None:
    tokens = ["<blank>", "<space>", "물"]
    config.vocabulary_path.write_text(
        json.dumps({"tokens": tokens}, ensure_ascii=False),
        encoding="utf-8",
    )
    model = VisualSpeechCTC(input_dim=4, vocab_size=len(tokens), hidden_size=4, num_layers=1, dropout=0.0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.projection[1].bias[2] = 8.0
    torch.save(
        {
            "model": model.state_dict(),
            "input_dim": 4,
            "vocab_size": len(tokens),
            "config": {"training": {"hidden_size": 4, "num_layers": 1, "dropout": 0.0}},
        },
        config.checkpoint_path,
    )


def moving_sequence() -> np.ndarray:
    values = np.asarray([0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0], dtype=np.float32)
    sequence = np.zeros((len(values), 4), dtype=np.float32)
    sequence[:, 0] = values
    sequence[:, 1] = values * 0.5
    return sequence


def test_sentence_recognizer_decodes_synthetic_checkpoint(tmp_path: Path) -> None:
    config = make_recognizer_config(tmp_path)
    write_constant_token_checkpoint(config)
    recognizer = AIHubSentenceRecognizer(config, device=torch.device("cpu"))

    prediction = recognizer.predict_sequence(moving_sequence())

    assert prediction.accepted
    assert prediction.text == "물"
    assert prediction.quality == "좋음"
    assert prediction.token_probability is not None and prediction.token_probability > 0.99


def test_sentence_recognizer_rejects_neutral_sequence(tmp_path: Path) -> None:
    config = make_recognizer_config(tmp_path)
    write_constant_token_checkpoint(config)
    recognizer = AIHubSentenceRecognizer(config, device=torch.device("cpu"))

    prediction = recognizer.predict_sequence(np.zeros((10, 4), dtype=np.float32))

    assert not prediction.accepted
    assert prediction.message == "입 움직임이 충분하지 않습니다"


def test_sentence_asset_validation_lists_actionable_paths(tmp_path: Path) -> None:
    config = make_recognizer_config(tmp_path)
    problems = validate_sentence_assets(config)

    assert any(str(config.checkpoint_path) in problem for problem in problems)
    assert any(str(config.vocabulary_path) in problem for problem in problems)
    assert any(str(config.landmarker_path) in problem for problem in problems)
