"""
attention.py — Learnable temporal attention mechanism.

Implements additive (Bahdanau-style) temporal attention:
  - Takes a sequence of hidden states h_1..h_T from BiLSTM
  - Computes scalar attention score for each time step
  - Returns a weighted context vector and the normalized attention weights

The attention weights can be extracted post-training to visualize
WHICH time steps the model relies on most heavily (temporal interpretability).
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """
    Additive (Bahdanau-style) temporal attention over LSTM hidden states.

    For a sequence of hidden states H ∈ R^{T × D}:
      e_t = tanh(W_a · h_t + b_a)           -- energy score (scalar per step)
      α_t = softmax(e)                        -- attention weights
      context = Σ_t α_t · h_t               -- weighted context vector

    Parameters
    ----------
    hidden_dim : dimension of each hidden state (= 2 × lstm_hidden for BiLSTM)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention_layer = nn.Linear(hidden_dim, 1, bias=True)

    def forward(
        self,
        lstm_output: torch.Tensor,          # (B, T, D)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        lstm_output : (batch, seq_len, hidden_dim) — output from BiLSTM

        Returns
        -------
        context    : (batch, hidden_dim) — attention-weighted context vector
        attn_weights : (batch, seq_len) — normalized attention weights
        """
        # Compute energy scores: (B, T, 1) → squeeze → (B, T)
        energy = torch.tanh(self.attention_layer(lstm_output)).squeeze(-1)

        # Normalize over time dimension
        attn_weights = F.softmax(energy, dim=1)      # (B, T)

        # Weighted sum: (B, T, 1) * (B, T, D) → sum over T → (B, D)
        context = torch.bmm(
            attn_weights.unsqueeze(1),               # (B, 1, T)
            lstm_output,                              # (B, T, D)
        ).squeeze(1)                                  # (B, D)

        return context, attn_weights
