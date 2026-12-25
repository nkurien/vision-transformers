"""Tests for VisionTransformer freezing, backward skipping, dropout on frozen blocks, and AdamW decay masks."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from train import Adam, _cross_entropy, _get_params
from transformer import ViTBlock
from vit import VisionTransformer


def _tiny_vit(num_layers: int = 4, dropout: float = 0.0) -> VisionTransformer:
    return VisionTransformer(
        img_size=16, patch_size=8, in_channels=3,
        embed_dim=8, num_layers=num_layers, num_heads=2,
        mlp_dim=16, num_classes=3, dropout=dropout,
    )


# ---------------------------------------------------------------------------
# freeze_layers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("num_layers,until,expected_frozen", [
    (12, -4, 8),
    (12,  8, 8),
    (12,  0, 0),
    (12, 12, 12),
    (4,  -1, 3),
    (4,   2, 2),
])
def test_freeze_layers_block_counts(num_layers, until, expected_frozen):
    # Arrange
    model = _tiny_vit(num_layers=num_layers)

    # Act
    model.freeze_layers(until=until)

    # Assert
    frozen_flags = [b.frozen for b in model.encoder.blocks]
    assert sum(frozen_flags) == expected_frozen
    assert frozen_flags == [i < expected_frozen for i in range(num_layers)]
    assert model.embeddings_frozen == (expected_frozen > 0)


def test_frozen_layers_and_embeddings_unchanged_and_skip_backward():
    # Arrange
    rng = np.random.default_rng(0)
    model = _tiny_vit(num_layers=4)
    model.freeze_layers(until=-2)  # blocks 0, 1 frozen; 2, 3 trainable

    patch_before = model.patch_embed.copy()
    patch_b_before = model.patch_embed_bias.copy()
    cls_before = model.cls_token.copy()
    pos_before = model.pos_embed.copy()
    b0_w1_before = model.encoder.blocks[0].W1.copy()
    b2_w1_before = model.encoder.blocks[2].W1.copy()
    head_before = model.head_W.copy()

    x = rng.standard_normal((2, 3, 16, 16)).astype(np.float32)
    y = np.array([0, 2], dtype=np.int32)
    opt = Adam(_get_params(model), lr=1e-2, weight_decay=0.1)

    # Act
    logits = model.forward(x, training=True)
    _, grad_logits = _cross_entropy(logits, y)
    model.backward(grad_logits)
    opt.params = _get_params(model)
    opt.step(t=1)

    # Assert — frozen weights & embeddings untouched; frozen blocks skipped backward
    np.testing.assert_array_equal(model.patch_embed, patch_before)
    np.testing.assert_array_equal(model.patch_embed_bias, patch_b_before)
    np.testing.assert_array_equal(model.cls_token, cls_before)
    np.testing.assert_array_equal(model.pos_embed, pos_before)
    np.testing.assert_array_equal(model.encoder.blocks[0].W1, b0_w1_before)
    assert not hasattr(model.encoder.blocks[0], "grad_W1")
    assert not hasattr(model.encoder.blocks[1], "grad_W1")

    # Assert — trainable blocks & head updated
    assert not np.allclose(model.encoder.blocks[2].W1, b2_w1_before)
    assert not np.allclose(model.head_W, head_before)


def test_frozen_block_disables_dropout_during_training():
    # Arrange
    rng = np.random.default_rng(1)
    block = ViTBlock(embed_dim=8, num_heads=2, mlp_dim=16, dropout=0.5)
    block.frozen = True
    x = rng.standard_normal((2, 5, 8))

    # Act — two training forward passes through a frozen block must be identical
    out1 = block.forward(x, training=True)
    out2 = block.forward(x, training=True)
    out_eval = block.forward(x, training=False)

    # Assert
    np.testing.assert_array_equal(out1, out2)
    np.testing.assert_array_equal(out1, out_eval)


def test_vit_block_backward_does_not_mutate_grad_output():
    # Arrange
    rng = np.random.default_rng(2)
    block = ViTBlock(embed_dim=8, num_heads=2, mlp_dim=16, dropout=0.0)
    x = rng.standard_normal((2, 5, 8))
    grad_out = rng.standard_normal((2, 5, 8))
    grad_out_orig = grad_out.copy()

    # Act
    block.forward(x, training=False)
    block.backward(grad_out)

    # Assert
    np.testing.assert_array_equal(grad_out, grad_out_orig)


def test_get_params_excludes_1d_and_embeddings_from_weight_decay():
    # Arrange
    model = _tiny_vit(num_layers=2)
    params = _get_params(model)

    # Assert — every 1D param, cls_token, and pos_embed must have apply_decay=False
    for w, _, apply_decay in params:
        if w.ndim == 1 or w is model.cls_token or w is model.pos_embed:
            assert apply_decay is False
        else:
            assert apply_decay is True


def test_vit_preserves_float32_end_to_end():
    # Arrange
    rng = np.random.default_rng(4)
    model = _tiny_vit(num_layers=2, dropout=0.1)
    x = rng.standard_normal((2, 3, 16, 16)).astype(np.float32)
    y = np.array([0, 1], dtype=np.int32)
    opt = Adam(_get_params(model), lr=1e-3, weight_decay=0.1)

    # Act
    logits = model.forward(x, training=True)
    _, grad_logits = _cross_entropy(logits, y)
    model.backward(grad_logits)
    opt.params = _get_params(model)
    opt.step(t=1)

    # Assert — logits, gradients, weights, and Adam moments stay float32
    assert logits.dtype == np.float32
    assert grad_logits.dtype == np.float32
    for i, (w, g, _) in enumerate(opt.params):
        assert w.dtype == np.float32, f"weight {i} promoted to {w.dtype}"
        assert g.dtype == np.float32, f"grad {i} promoted to {g.dtype}"
        assert opt.m[i].dtype == np.float32, f"m[{i}] promoted to {opt.m[i].dtype}"
        assert opt.v[i].dtype == np.float32, f"v[{i}] promoted to {opt.v[i].dtype}"


@pytest.mark.slow
def test_vit_full_numerical_gradients():
    """Central finite-difference gradient check across all 40 parameter tensors in float64."""
    # Arrange — tiny 2-layer ViT (16x16, patch=8, D=8, h=2) in float64 for eps=1e-5 precision
    rng = np.random.default_rng(123)
    eps = 1e-5
    model = VisionTransformer(
        img_size=16, patch_size=8, in_channels=3,
        embed_dim=8, num_layers=2, num_heads=2,
        mlp_dim=16, num_classes=4, dropout=0.0, dtype=np.float64,
    )
    x = rng.standard_normal((2, 3, 16, 16))
    grad_logits = rng.standard_normal((2, 4))

    # Act — analytical backward across every trainable tensor returned by _get_params
    model.forward(x, training=False)
    model.backward(grad_logits)
    params = _get_params(model)
    assert len(params) == 40  # 8 root/embedding/norm/head + 16 per block * 2 blocks

    # Assert — all 40 tensors match central finite differences (note: db_k is identically 0
    # by softmax shift invariance, so atol=1e-8 handles near-zero finite-diff cancellation)
    for idx_p, (param, grad, _) in enumerate(params):
        num_grad = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]
            param[idx] = orig + eps
            l_pos = (model.forward(x, training=False) * grad_logits).sum()
            param[idx] = orig - eps
            l_neg = (model.forward(x, training=False) * grad_logits).sum()
            param[idx] = orig
            num_grad[idx] = (l_pos - l_neg) / (2 * eps)
            it.iternext()
        np.testing.assert_allclose(
            grad, num_grad, rtol=1e-4, atol=1e-8,
            err_msg=f"param[{idx_p}] shape={param.shape}",
        )
