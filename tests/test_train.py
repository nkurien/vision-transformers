"""Unit tests for training utilities: cross-entropy, cosine schedule, train_one_epoch, validate."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from train import Adam, _cross_entropy, _get_params, cosine_schedule, train_one_epoch, validate
from vit import VisionTransformer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _PerfectModel:
    """Stub model that always predicts the target encoded in x[:, 0, 0, 0]."""

    def __init__(self, num_classes: int = 4):
        self.num_classes = num_classes
        self.seen_samples = 0

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        self.seen_samples += x.shape[0]
        logits = np.full((x.shape[0], self.num_classes), -10.0, dtype=np.float32)
        labels = x[:, 0, 0, 0].astype(np.int64)
        logits[np.arange(x.shape[0]), labels] = 10.0
        return logits


# ---------------------------------------------------------------------------
# _cross_entropy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scale", [1.0, 50.0, 200.0])
def test_cross_entropy_numerically_stable(scale):
    # Arrange — large logits that would underflow naive exp/log
    logits = np.array([[scale, -scale, 0.0], [-scale, scale, 0.0]], dtype=np.float32)
    y = np.array([1, 0], dtype=np.int32)

    # Act
    loss, grad = _cross_entropy(logits, y)

    # Assert
    assert np.isfinite(loss)
    assert np.all(np.isfinite(grad))
    assert grad.dtype == logits.dtype
    np.testing.assert_allclose(grad.sum(axis=-1), 0.0, atol=1e-5)


def test_cross_entropy_gradient_finite_diff():
    # Arrange
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((3, 5))
    y = np.array([0, 3, 4], dtype=np.int32)
    eps = 1e-5

    # Act
    _, grad = _cross_entropy(logits, y)
    num_grad = np.zeros_like(logits)
    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            logits[i, j] += eps
            l_pos, _ = _cross_entropy(logits, y)
            logits[i, j] -= 2 * eps
            l_neg, _ = _cross_entropy(logits, y)
            logits[i, j] += eps
            num_grad[i, j] = (l_pos - l_neg) / (2 * eps)

    # Assert
    np.testing.assert_allclose(grad, num_grad, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# cosine_schedule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("total_epochs,warmup_epochs,lr_max,lr_min", [
    (30, 3, 3e-5, 1e-6),
    (50, 5, 1e-3, 1e-6),
    (10, 0, 1e-3, 1e-5),
])
def test_cosine_schedule_bounds_and_no_double_peak(total_epochs, warmup_epochs, lr_max, lr_min):
    # Arrange / Act
    lrs = [cosine_schedule(e, total_epochs, warmup_epochs, lr_max, lr_min) for e in range(total_epochs)]

    # Assert
    if warmup_epochs > 0:
        assert np.isclose(lrs[0], lr_max / warmup_epochs)
        assert np.isclose(lrs[warmup_epochs - 1], lr_max)
        # First decay epoch must strictly drop below peak (no double peak)
        assert lrs[warmup_epochs] < lr_max
    else:
        assert np.isclose(lrs[0], lr_max)

    # Final epoch reaches lr_min
    assert np.isclose(lrs[-1], lr_min)
    # Monotonic decay after warmup
    decay_start = max(warmup_epochs - 1, 0)
    assert all(lrs[i] >= lrs[i + 1] for i in range(decay_start, total_epochs - 1))


def test_cosine_schedule_clamps_lr_min_when_lr_max_smaller():
    # Arrange / Act
    lr = cosine_schedule(epoch=9, total_epochs=10, warmup_epochs=2, lr_max=1e-7, lr_min=1e-6)

    # Assert
    assert lr <= 1e-7 + 1e-12


# ---------------------------------------------------------------------------
# validate & train_one_epoch — tail batches and small N < batch_size
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_samples,batch_size", [
    (10, 4),   # non-divisible (tail batch of 2)
    (3,  8),   # N < batch_size (single partial batch)
    (8,  4),   # exact multiple
])
def test_validate_evaluates_all_samples(n_samples, batch_size):
    # Arrange
    y = np.arange(n_samples, dtype=np.int32) % 4
    X = np.zeros((n_samples, 1, 2, 2), dtype=np.float32)
    X[:, 0, 0, 0] = y
    model = _PerfectModel(num_classes=4)

    # Act
    loss, acc = validate(model, X, y, batch_size=batch_size)

    # Assert — every sample seen, exact 100% accuracy, near-zero loss
    assert model.seen_samples == n_samples
    assert acc == 1.0
    assert loss < 1e-4


@pytest.mark.parametrize("n_samples,batch_size", [
    (5, 4),    # non-divisible
    (2, 4),    # N < batch_size
])
def test_train_one_epoch_handles_partial_batches(n_samples, batch_size):
    # Arrange
    rng = np.random.default_rng(0)
    model = VisionTransformer(
        img_size=16, patch_size=8, embed_dim=8,
        num_layers=1, num_heads=2, mlp_dim=16, num_classes=3, dropout=0.0,
    )
    X = rng.standard_normal((n_samples, 3, 16, 16)).astype(np.float32)
    y = np.arange(n_samples, dtype=np.int32) % 3
    opt = Adam(_get_params(model), lr=1e-3, weight_decay=0.0)
    head_before = model.head_W.copy()

    # Act
    loss, acc = train_one_epoch(model, X, y, batch_size=batch_size, optimizer=opt, t=0)

    # Assert — ran at least one step, updated weights, valid metrics
    assert np.isfinite(loss) and loss > 0.0
    assert 0.0 <= acc <= 1.0
    assert not np.allclose(model.head_W, head_before)
