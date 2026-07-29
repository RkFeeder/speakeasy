from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .features import MouthSequenceExtractor
from .model import VisualSpeechCTC
from .text import Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--landmarker", type=Path, default=Path("assets/models/face_landmarker.task"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--target-fps", type=float, default=25.0)
    args = parser.parse_args()
    vocabulary = Vocabulary.load(args.vocabulary)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    training = checkpoint["config"]["training"]
    model = VisualSpeechCTC(checkpoint["input_dim"], checkpoint["vocab_size"], int(training["hidden_size"]), int(training["num_layers"]), float(training["dropout"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    include_appearance = int(checkpoint["input_dim"]) in {216, 336}
    include_velocity = int(checkpoint["input_dim"]) in {240, 336}
    with MouthSequenceExtractor(
        args.landmarker,
        target_fps=args.target_fps,
        include_velocity=include_velocity,
        include_appearance=include_appearance,
    ) as extractor:
        sequence = extractor.extract(args.video, args.start, args.end).sequence
    inputs = torch.from_numpy(sequence).unsqueeze(0).to(device)
    lengths = torch.tensor([sequence.shape[0]], dtype=torch.long, device=device)
    with torch.no_grad():
        prediction = vocabulary.greedy_decode(model(inputs, lengths))[0]
    print(prediction)


if __name__ == "__main__":
    main()
