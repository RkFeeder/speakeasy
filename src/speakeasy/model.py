from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class VisualSpeechCTC(nn.Module):
    def __init__(self, input_dim: int, vocab_size: int, hidden_size: int = 256, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.input_dim = input_dim
        self.vocab_size = vocab_size
        self.normalization = nn.LayerNorm(input_dim)
        self.encoder = nn.LSTM(input_dim, hidden_size, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0, batch_first=True, bidirectional=True)
        self.projection = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size * 2, vocab_size))

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        normalized = self.normalization(inputs)
        packed = pack_padded_sequence(normalized, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        padded, _ = pad_packed_sequence(encoded, batch_first=True)
        logits = self.projection(padded)
        return torch.log_softmax(logits, dim=-1).transpose(0, 1)
