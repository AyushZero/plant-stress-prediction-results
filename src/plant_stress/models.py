"""
models.py — All model architectures for the Plant Stress Prediction project.

Models implemented:
  1. BaselineLSTM          — Vanilla unidirectional LSTM
  2. BaselineBiLSTM        — Bidirectional LSTM (no attention)
  3. BiLSTMWithAttention   — BiLSTM + temporal attention
  4. ResidualBiLSTMAttention — Proposed: residual BiLSTM + attention (main model)

All models share a common interface:
  forward(x) → (logits, attn_weights or None)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import TemporalAttention


# ---------------------------------------------------------------------------
# Helper: residual projection
# ---------------------------------------------------------------------------

class ResidualProjection(nn.Module):
    """
    1×1 linear projection for residual connections when input/output dims differ.
    Projects input from in_dim → out_dim along the feature axis.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim)
        return self.proj(x)


# ---------------------------------------------------------------------------
# 1. Baseline LSTM
# ---------------------------------------------------------------------------

class BaselineLSTM(nn.Module):
    """
    Vanilla unidirectional LSTM classifier.
    Uses last hidden state for classification.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        x: torch.Tensor,   # (B, T, F)
    ) -> Tuple[torch.Tensor, None]:
        out, (h_n, _) = self.lstm(x)
        # h_n: (num_layers, B, H) — take last layer
        context = self.dropout(h_n[-1])    # (B, H)
        logits = self.classifier(context)  # (B, num_classes)
        return logits, None


# ---------------------------------------------------------------------------
# 2. Baseline BiLSTM
# ---------------------------------------------------------------------------

class BaselineBiLSTM(nn.Module):
    """
    Bidirectional LSTM classifier.
    Concatenates last hidden states from forward and backward passes.
    No attention mechanism.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, None]:
        out, (h_n, _) = self.lstm(x)
        # h_n: (num_layers * 2, B, H)
        # Concatenate last forward (h_n[-2]) and last backward (h_n[-1])
        context = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # (B, 2H)
        context = self.dropout(context)
        logits = self.classifier(context)
        return logits, None


# ---------------------------------------------------------------------------
# 3. BiLSTM with Temporal Attention
# ---------------------------------------------------------------------------

class BiLSTMWithAttention(nn.Module):
    """
    Bidirectional LSTM with learnable temporal attention.
    Attention over the full sequence output, not just the last hidden state.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lstm_out, _ = self.lstm(x)                    # (B, T, 2H)
        context, attn_weights = self.attention(lstm_out)  # (B, 2H), (B, T)
        context = self.dropout(context)
        logits = self.classifier(context)
        return logits, attn_weights


# ---------------------------------------------------------------------------
# 4. Residual BiLSTM with Temporal Attention (PROPOSED MODEL)
# ---------------------------------------------------------------------------

class ResidualBiLSTMAttention(nn.Module):
    """
    Proposed architecture: Residual Bidirectional LSTM with Temporal Attention.

    Architecture:
      Input (B, T, F)
        → [Input projection] (B, T, 2H)      — project input to BiLSTM output dim
        → [BiLSTM Layer 1]   (B, T, 2H)
        → residual add: BiLSTM1_out + projected_input
        → [BiLSTM Layer 2]   (B, T, 2H)
        → residual add: BiLSTM2_out + BiLSTM1_out
        → [Temporal Attention]
        → context (B, 2H)
        → dropout
        → [Classifier]  (B, num_classes)

    Residual connections are dimensionally compatible because:
      - The input projection maps F → 2H (= BiLSTM output dimension)
      - Each subsequent BiLSTM layer preserves 2H output width
    This allows identity-path gradient flow across stacked recurrent layers.

    Parameters
    ----------
    input_size   : number of input features F
    hidden_size  : LSTM hidden units H (output is 2H for BiLSTM)
    num_layers   : number of BiLSTM layers (each with a residual skip)
    num_classes  : number of target classes
    dropout      : dropout probability (applied between layers and before head)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 6,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        bilstm_dim = hidden_size * 2  # bidirectional doubles the output

        # Project input to BiLSTM output dimension for residual skip
        self.input_proj = nn.Linear(input_size, bilstm_dim, bias=False)

        # Stack individual BiLSTM layers (each single-layer for explicit residuals)
        self.bilstm_layers = nn.ModuleList([
            nn.LSTM(
                input_size=bilstm_dim,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            for _ in range(num_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(bilstm_dim) for _ in range(num_layers)
        ])
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout) for _ in range(num_layers)
        ])

        self.attention = TemporalAttention(bilstm_dim)
        self.out_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(bilstm_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,   # (B, T, F)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns
        -------
        logits       : (B, num_classes)
        attn_weights : (B, T) — temporal attention distribution
        """
        # Project input to BiLSTM feature space for residual compatibility
        h = self.input_proj(x)          # (B, T, 2H)

        # Stacked BiLSTM with residual connections
        for i, (bilstm, ln, drop) in enumerate(
            zip(self.bilstm_layers, self.layer_norms, self.dropouts)
        ):
            residual = h
            out, _ = bilstm(h)          # (B, T, 2H)
            out = drop(out)
            h = ln(out + residual)      # residual add + layer norm

        # Temporal attention over final hidden sequence
        context, attn_weights = self.attention(h)   # (B, 2H), (B, T)
        context = self.out_dropout(context)
        logits = self.classifier(context)            # (B, num_classes)

        return logits, attn_weights


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "lstm": BaselineLSTM,
    "bilstm": BaselineBiLSTM,
    "bilstm_attention": BiLSTMWithAttention,
    "residual_bilstm_attention": ResidualBiLSTMAttention,
}


def build_model(cfg: dict, input_size: int) -> nn.Module:
    """
    Instantiate the model specified in the config.

    Parameters
    ----------
    cfg        : full experiment config dict
    input_size : number of input features (auto-detected from data)
    """
    model_type = cfg["model"]["type"]
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    ModelClass = MODEL_REGISTRY[model_type]
    model = ModelClass(
        input_size=input_size,
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        num_classes=cfg["target"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    from .utils import get_logger
    get_logger(__name__).info(
        f"Model '{model_type}' built — {n_params:,} trainable parameters."
    )
    return model


def get_all_baseline_configs(base_cfg: dict) -> dict:
    """
    Return a mapping of model_name → modified config for each baseline.
    Used to train all comparison models in the experiment loop.
    """
    import copy
    configs = {}
    for model_type in ["lstm", "bilstm", "bilstm_attention", "residual_bilstm_attention"]:
        c = copy.deepcopy(base_cfg)
        c["model"]["type"] = model_type
        configs[model_type] = c
    return configs
