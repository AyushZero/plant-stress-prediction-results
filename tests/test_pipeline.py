"""
tests/test_pipeline.py — Unit tests for the plant stress prediction pipeline.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_stress.utils import set_seed, get_device, DROUGHT_SHORT_NAMES
from plant_stress.sequence_generation import (
    build_sequences, DroughtSequenceDataset, compute_class_weights
)
from plant_stress.models import (
    BaselineLSTM, BaselineBiLSTM, BiLSTMWithAttention,
    ResidualBiLSTMAttention, build_model
)
from plant_stress.evaluation import compute_metrics
from plant_stress.attention import TemporalAttention


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_df():
    """Create a minimal synthetic DataFrame mimicking the drought dataset."""
    import pandas as pd
    set_seed(0)
    n_counties = 5
    n_days = 120
    records = []
    for fips in range(n_counties):
        for d in range(n_days):
            date = pd.Timestamp("2000-01-01") + pd.Timedelta(days=d)
            row = {"fips": fips, "date": date}
            # 18 met features
            for feat in [
                "T2M", "T2M_MAX", "T2M_MIN", "T2MDEW", "T2MWET", "T2M_RANGE",
                "TS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
                "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
                "QV2M", "RH2M", "PRECTOT", "PS",
            ]:
                row[feat] = np.random.randn()
            # Score only every 7 days
            row["score"] = int(np.random.randint(0, 6)) if d % 7 == 0 else float("nan")
            records.append(row)
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def sequences(synthetic_df):
    feat_cols = [
        "T2M", "T2M_MAX", "T2M_MIN", "T2MDEW", "T2MWET", "T2M_RANGE",
        "TS", "WS10M", "WS10M_MAX", "WS10M_MIN", "WS10M_RANGE",
        "WS50M", "WS50M_MAX", "WS50M_MIN", "WS50M_RANGE",
        "QV2M", "RH2M", "PRECTOT", "PS",
    ]
    X, y, fips = build_sequences(
        synthetic_df, feat_cols,
        window_size=16, horizon=7, stride=7
    )
    return X, y, fips, feat_cols


# ─── Sequence generation tests ────────────────────────────────────────────────

class TestSequenceGeneration:
    def test_output_shapes(self, sequences):
        X, y, fips, feat_cols = sequences
        assert X.ndim == 3, "X must be 3D (N, T, F)"
        assert y.ndim == 1, "y must be 1D"
        assert fips.ndim == 1
        assert X.shape[0] == y.shape[0] == fips.shape[0]
        assert X.shape[1] == 16, "Window size must be 16"
        assert X.shape[2] == len(feat_cols)

    def test_no_nan_in_X(self, sequences):
        X, y, fips, _ = sequences
        assert not np.isnan(X).any(), "X must not contain NaN"

    def test_labels_valid(self, sequences):
        X, y, fips, _ = sequences
        assert y.min() >= 0
        assert y.max() <= 5
        assert np.issubdtype(y.dtype, np.integer)

    def test_fips_alignment(self, sequences):
        X, y, fips, feat_cols = sequences
        assert len(fips) == len(y)


class TestDataset:
    def test_dataset_len(self, sequences):
        X, y, _, _ = sequences
        ds = DroughtSequenceDataset(X, y)
        assert len(ds) == len(y)

    def test_dataset_item_types(self, sequences):
        X, y, _, _ = sequences
        ds = DroughtSequenceDataset(X, y)
        x_item, y_item = ds[0]
        assert isinstance(x_item, torch.Tensor)
        assert isinstance(y_item, torch.Tensor)
        assert x_item.dtype == torch.float32
        assert y_item.dtype == torch.int64

    def test_class_weights(self, sequences):
        _, y, _, _ = sequences
        weights = compute_class_weights(y, num_classes=6)
        assert weights.shape == (6,)
        assert (weights >= 0).all()
        assert not torch.isnan(weights).any()


# ─── Model tests ──────────────────────────────────────────────────────────────

BATCH = 4
SEQ_LEN = 16
N_FEAT = 19
N_CLS = 6

@pytest.fixture
def dummy_batch():
    return torch.randn(BATCH, SEQ_LEN, N_FEAT)


class TestAttention:
    def test_shapes(self, dummy_batch):
        attn = TemporalAttention(hidden_dim=64)
        fake_hidden = torch.randn(BATCH, SEQ_LEN, 64)
        context, weights = attn(fake_hidden)
        assert context.shape == (BATCH, 64)
        assert weights.shape == (BATCH, SEQ_LEN)

    def test_weights_sum_to_one(self, dummy_batch):
        attn = TemporalAttention(hidden_dim=64)
        fake_hidden = torch.randn(BATCH, SEQ_LEN, 64)
        _, weights = attn(fake_hidden)
        sums = weights.sum(dim=1)
        assert torch.allclose(sums, torch.ones(BATCH), atol=1e-5)


class TestBaselineLSTM:
    def test_output_shape(self, dummy_batch):
        model = BaselineLSTM(input_size=N_FEAT, hidden_size=32, num_layers=1, num_classes=N_CLS)
        logits, attn = model(dummy_batch)
        assert logits.shape == (BATCH, N_CLS)
        assert attn is None

    def test_no_nan(self, dummy_batch):
        model = BaselineLSTM(input_size=N_FEAT, hidden_size=32, num_layers=1, num_classes=N_CLS)
        logits, _ = model(dummy_batch)
        assert not torch.isnan(logits).any()


class TestBaselineBiLSTM:
    def test_output_shape(self, dummy_batch):
        model = BaselineBiLSTM(input_size=N_FEAT, hidden_size=32, num_layers=1, num_classes=N_CLS)
        logits, attn = model(dummy_batch)
        assert logits.shape == (BATCH, N_CLS)
        assert attn is None


class TestBiLSTMWithAttention:
    def test_output_shape(self, dummy_batch):
        model = BiLSTMWithAttention(input_size=N_FEAT, hidden_size=32, num_layers=1, num_classes=N_CLS)
        logits, attn = model(dummy_batch)
        assert logits.shape == (BATCH, N_CLS)
        assert attn.shape == (BATCH, SEQ_LEN)

    def test_attention_sums_to_one(self, dummy_batch):
        model = BiLSTMWithAttention(input_size=N_FEAT, hidden_size=32, num_layers=1, num_classes=N_CLS)
        _, attn = model(dummy_batch)
        assert torch.allclose(attn.sum(dim=1), torch.ones(BATCH), atol=1e-5)


class TestResidualBiLSTMAttention:
    def test_output_shape(self, dummy_batch):
        model = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        logits, attn = model(dummy_batch)
        assert logits.shape == (BATCH, N_CLS)
        assert attn.shape == (BATCH, SEQ_LEN)

    def test_attention_sums_to_one(self, dummy_batch):
        model = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        _, attn = model(dummy_batch)
        assert torch.allclose(attn.sum(dim=1), torch.ones(BATCH), atol=1e-5)

    def test_no_nan_output(self, dummy_batch):
        model = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        logits, attn = model(dummy_batch)
        assert not torch.isnan(logits).any()
        assert not torch.isnan(attn).any()

    def test_gradient_flow(self, dummy_batch):
        """Ensure gradients flow back through residual connections."""
        model = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        logits, _ = model(dummy_batch)
        loss = logits.sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_serialization(self, dummy_batch, tmp_path):
        """Model can be saved and reloaded with identical output."""
        model = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        model.eval()
        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), path)
        model2 = ResidualBiLSTMAttention(input_size=N_FEAT, hidden_size=32, num_layers=2, num_classes=N_CLS)
        model2.load_state_dict(torch.load(path, map_location="cpu"))
        model2.eval()
        with torch.no_grad():
            out1, _ = model(dummy_batch)
            out2, _ = model2(dummy_batch)
        assert torch.allclose(out1, out2, atol=1e-6)


# ─── Evaluation tests ─────────────────────────────────────────────────────────

class TestEvaluation:
    def test_metrics_keys(self):
        y_true = np.array([0, 1, 2, 3, 4, 5, 0, 1])
        y_pred = np.array([0, 1, 2, 3, 4, 4, 1, 1])
        metrics = compute_metrics(y_true, y_pred, num_classes=6)
        required = {"accuracy", "macro_f1", "weighted_f1", "macro_precision",
                    "macro_recall", "confusion_matrix", "per_class"}
        assert required.issubset(set(metrics.keys()))

    def test_metrics_ranges(self):
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        metrics = compute_metrics(y_true, y_pred, num_classes=6)
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    def test_perfect_classification(self):
        y = np.array([0, 1, 2, 3, 4, 5])
        metrics = compute_metrics(y, y, num_classes=6)
        assert metrics["accuracy"] == 1.0

    def test_confusion_matrix_shape(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 2, 1])
        metrics = compute_metrics(y_true, y_pred, num_classes=6)
        cm = np.array(metrics["confusion_matrix"])
        assert cm.shape == (6, 6)

    def test_ordinal_metrics(self):
        y_true = np.array([0, 1, 2, 3])
        y_pred = np.array([0, 2, 2, 4])  # errors: 0, 1, 0, 1 -> all <= 1
        metrics = compute_metrics(y_true, y_pred, num_classes=6)
        assert metrics["adjacent_accuracy"] == 1.0
        assert metrics["mean_absolute_severity_error"] == 0.5
        assert metrics["extreme_false_alarm_rate"] == 0.0

    def test_attention_shap_congruence(self):
        from plant_stress.explainability import compute_attention_shap_congruence
        N, T, F = 10, 16, 5
        attn = np.random.uniform(0.01, 0.2, size=(N, T))
        attn /= attn.sum(axis=1, keepdims=True)
        shap_vals = [np.random.randn(N, T, F) for _ in range(6)]
        y_pred = np.random.randint(0, 6, size=(N,))
        res = compute_attention_shap_congruence(attn, shap_vals, y_pred)
        assert "mean_aacs" in res
        assert -1.0 <= res["mean_aacs"] <= 1.0

    def test_early_warning_index(self):
        from plant_stress.evaluation import compute_early_warning_index
        probs = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ])
        ewi, entropy = compute_early_warning_index(probs)
        assert np.isclose(ewi[0], 0.0)
        assert np.isclose(ewi[1], 5.0)
        assert np.isclose(entropy[0], 0.0, atol=1e-4)

        metrics = compute_metrics(np.array([0, 5]), np.array([0, 5]), num_classes=6, probs=probs)
        assert "mean_ewi" in metrics
        assert np.isclose(metrics["mean_ewi"], 2.5)



# ─── Reproducibility test ─────────────────────────────────────────────────────

class TestReproducibility:
    def test_same_seed_same_output(self):
        def run():
            set_seed(42)
            model = ResidualBiLSTMAttention(input_size=10, hidden_size=16, num_layers=1, num_classes=6)
            x = torch.randn(2, 8, 10)
            with torch.no_grad():
                out, _ = model(x)
            return out.numpy()

        out1 = run()
        out2 = run()
        assert np.allclose(out1, out2, atol=1e-6), "Same seed must produce same output"
