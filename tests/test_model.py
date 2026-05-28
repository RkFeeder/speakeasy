import torch

from speakeasy.model import VisualSpeechCTC


def test_model_output_shape() -> None:
    model = VisualSpeechCTC(input_dim=240, vocab_size=18, hidden_size=32, num_layers=1)
    inputs = torch.randn(2, 12, 240)
    lengths = torch.tensor([12, 8])
    output = model(inputs, lengths)
    assert output.shape == (12, 2, 18)
