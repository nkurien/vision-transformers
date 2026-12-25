import math
import os
import sys
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Numerically stable softmax cross-entropy loss and its gradient w.r.t. logits."""
    B = logits.shape[0]
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp_s = np.exp(shifted)
    sum_exp = exp_s.sum(axis=-1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    loss = float(-log_probs[np.arange(B), y].mean())
    grad = exp_s / sum_exp
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return loss, grad


def _get_params(model) -> list:
    """Return (weight, grad, apply_decay) tuples for all trainable parameters.

    1D parameters (biases, LayerNorm gamma/beta) and token/positional embeddings
    are excluded from decoupled weight decay (standard ViT / AdamW practice).
    Safe to call before the first backward pass — missing grad attributes fall
    back to zero arrays so Adam can be initialised from this list.
    """
    def p(w, attr, obj=None, decay: bool = True):
        obj = model if obj is None else obj
        return (w, getattr(obj, attr, np.zeros_like(w)), decay)

    pairs = [
        p(model.head_W,      "grad_head_W", decay=True),
        p(model.head_b,      "grad_head_b", decay=False),
        p(model.norm.gamma,  "grad_gamma", model.norm, decay=False),
        p(model.norm.beta,   "grad_beta",  model.norm, decay=False),
    ]

    if not getattr(model, "embeddings_frozen", False):
        pairs += [
            p(model.patch_embed,      "grad_patch_embed",      decay=True),
            p(model.patch_embed_bias, "grad_patch_embed_bias", decay=False),
            p(model.cls_token,        "grad_cls_token",        decay=False),
            p(model.pos_embed,        "grad_pos_encoding",     decay=False),
        ]

    for block in model.encoder.blocks:
        if getattr(block, "frozen", False):
            continue
        a = block.attn
        pairs += [
            p(block.norm1.gamma, "grad_gamma", block.norm1, decay=False),
            p(block.norm1.beta,  "grad_beta",  block.norm1, decay=False),
            p(a.W_q, "grad_W_q", a, decay=True),
            p(a.b_q, "grad_b_q", a, decay=False),
            p(a.W_k, "grad_W_k", a, decay=True),
            p(a.b_k, "grad_b_k", a, decay=False),
            p(a.W_v, "grad_W_v", a, decay=True),
            p(a.b_v, "grad_b_v", a, decay=False),
            p(a.W_o, "grad_W_o", a, decay=True),
            p(a.b_o, "grad_b_o", a, decay=False),
            p(block.norm2.gamma, "grad_gamma", block.norm2, decay=False),
            p(block.norm2.beta,  "grad_beta",  block.norm2, decay=False),
            p(block.W1, "grad_W1", block, decay=True),
            p(block.b1, "grad_b1", block, decay=False),
            p(block.W2, "grad_W2", block, decay=True),
            p(block.b2, "grad_b2", block, decay=False),
        ]

    return pairs


def _build_state_dict(model) -> dict:
    state = {
        "head_W":           model.head_W,
        "head_b":           model.head_b,
        "norm_gamma":       model.norm.gamma,
        "norm_beta":        model.norm.beta,
        "patch_embed":      model.patch_embed,
        "patch_embed_bias": model.patch_embed_bias,
        "cls_token":        model.cls_token,
        "pos_embed":        model.pos_embed,
    }
    for i, block in enumerate(model.encoder.blocks):
        state[f"b{i}_norm1_gamma"] = block.norm1.gamma
        state[f"b{i}_norm1_beta"]  = block.norm1.beta
        state[f"b{i}_W_q"] = block.attn.W_q
        state[f"b{i}_b_q"] = block.attn.b_q
        state[f"b{i}_W_k"] = block.attn.W_k
        state[f"b{i}_b_k"] = block.attn.b_k
        state[f"b{i}_W_v"] = block.attn.W_v
        state[f"b{i}_b_v"] = block.attn.b_v
        state[f"b{i}_W_o"] = block.attn.W_o
        state[f"b{i}_b_o"] = block.attn.b_o
        state[f"b{i}_norm2_gamma"] = block.norm2.gamma
        state[f"b{i}_norm2_beta"]  = block.norm2.beta
        state[f"b{i}_W1"] = block.W1
        state[f"b{i}_b1"] = block.b1
        state[f"b{i}_W2"] = block.W2
        state[f"b{i}_b2"] = block.b2
    return state


def _save_checkpoint(model, epoch: int, prefix: str = "checkpoint", path: str | None = None) -> None:
    dest = path or f"weights/{prefix}_epoch_{epoch}.npy"
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.save(dest, _build_state_dict(model), allow_pickle=True)


def _save_history(history: dict, path: str, meta: dict | None = None) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {"history": history, **meta} if meta is not None else history
    np.save(path, payload, allow_pickle=True)


def load_weights(model, path: str, skip_head: bool = False) -> None:
    """Load a checkpoint or exported pretrained weights into model in-place.

    Accepts any .npy file saved by _save_checkpoint or export_timm_weights.py —
    both use the same key schema.

    Args:
        skip_head: When True, skip head_W and head_b. Use this when fine-tuning
                   on a different number of classes than the pretrained checkpoint.
    """
    state = np.load(path, allow_pickle=True).item()
    model.patch_embed[:]      = state["patch_embed"]
    model.patch_embed_bias[:] = state.get("patch_embed_bias", np.zeros_like(model.patch_embed_bias))
    model.cls_token[:]   = state["cls_token"]
    model.pos_embed[:]   = state["pos_embed"]
    model.norm.gamma[:]  = state["norm_gamma"]
    model.norm.beta[:]   = state["norm_beta"]
    if not skip_head:
        model.head_W[:] = state["head_W"]
        model.head_b[:] = state["head_b"]
    for i, block in enumerate(model.encoder.blocks):
        block.norm1.gamma[:] = state[f"b{i}_norm1_gamma"]
        block.norm1.beta[:]  = state[f"b{i}_norm1_beta"]
        block.attn.W_q[:]    = state[f"b{i}_W_q"]
        block.attn.b_q[:]    = state[f"b{i}_b_q"]
        block.attn.W_k[:]    = state[f"b{i}_W_k"]
        block.attn.b_k[:]    = state[f"b{i}_b_k"]
        block.attn.W_v[:]    = state[f"b{i}_W_v"]
        block.attn.b_v[:]    = state[f"b{i}_b_v"]
        block.attn.W_o[:]    = state[f"b{i}_W_o"]
        block.attn.b_o[:]    = state[f"b{i}_b_o"]
        block.norm2.gamma[:] = state[f"b{i}_norm2_gamma"]
        block.norm2.beta[:]  = state[f"b{i}_norm2_beta"]
        block.W1[:]          = state[f"b{i}_W1"]
        block.b1[:]          = state[f"b{i}_b1"]
        block.W2[:]          = state[f"b{i}_W2"]
        block.b2[:]          = state[f"b{i}_b2"]


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def cosine_schedule(
    epoch: int,
    total_epochs: int,
    warmup_epochs: int,
    lr_max: float,
    lr_min: float = 1e-6,
) -> float:
    """Linear warmup from lr_max/warmup_epochs to lr_max, then cosine decay to lr_min.

    Warmup starts at a nonzero value (lr_max / warmup_epochs) so the first
    epoch produces visible learning. Starting from ~0 (lr_min) made the first
    epoch a no-op with Adam's bias correction amplifying the tiny LR.
    """
    if epoch < warmup_epochs:
        return float(lr_max * (epoch + 1) / max(warmup_epochs, 1))
    effective_min = min(lr_min, lr_max)
    if warmup_epochs == 0:
        progress = epoch / max(total_epochs - 1, 1)
    else:
        decay_epochs = max(total_epochs - warmup_epochs, 1)
        progress = min((epoch - warmup_epochs + 1) / decay_epochs, 1.0)
    return float(
        effective_min + 0.5 * (lr_max - effective_min) * (1.0 + math.cos(math.pi * progress))
    )


# ---------------------------------------------------------------------------
# Adam optimiser
# ---------------------------------------------------------------------------

class Adam:
    """AdamW optimiser — decoupled weight decay.

    Moments track raw gradients only. Decay applied directly to weights as
    `w -= lr * weight_decay * w`, separate from the Adam moment update.

    Args:
        params:       list of (weight, grad) tuples; update .params with fresh
                      grad references after each backward before calling step().
        lr:           Learning rate; can be changed between steps via .lr.
        beta1, beta2: Exponential decay rates for first and second moments.
        eps:          Denominator stability constant.
        weight_decay: Decoupled L2 decay coefficient.
    """

    def __init__(
        self,
        params: list,
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-5,
    ):
        self.params       = params
        self.lr           = lr
        self.beta1        = beta1
        self.beta2        = beta2
        self.eps          = eps
        self.weight_decay = weight_decay
        self.m = [np.zeros_like(entry[0]) for entry in params]
        self.v = [np.zeros_like(entry[0]) for entry in params]

    def step(self, t: int) -> None:
        """Update all weights in-place.

        Args:
            t: Current step (1-indexed); used for bias correction.
        """
        lr_t = self.lr * math.sqrt(1.0 - self.beta2 ** t) / (1.0 - self.beta1 ** t)
        for i, entry in enumerate(self.params):
            if len(entry) == 3:
                w, g, apply_decay = entry
            else:
                w, g = entry
                apply_decay = True
            self.m[i]  = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i]  = self.beta2 * self.v[i] + (1.0 - self.beta2) * g ** 2
            # decoupled weight decay (AdamW): applied directly to weights, not via gradient
            if apply_decay and self.weight_decay:
                w *= 1.0 - self.lr * self.weight_decay
            w -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------

def train_one_epoch(
    model, X: np.ndarray, y: np.ndarray, batch_size: int, optimizer: Adam, t: int,
    augment_fn=None,
) -> tuple[float, float]:
    """One full pass over the training data.

    Args:
        model:      VisionTransformer.
        X:          (N, C, H, W) training images.
        y:          (N,) integer labels.
        batch_size: Mini-batch size.
        optimizer:  Adam instance; .params refreshed after each backward.
        t:          Global step count at epoch start (1-indexed).

    Returns:
        (mean_loss, accuracy) over the epoch.
    """
    N = X.shape[0]
    if N == 0:
        return 0.0, 0.0

    indices = np.random.permutation(N)
    total_loss    = 0.0
    total_correct = 0
    seen          = 0
    num_batches   = 0

    num_steps = (N + batch_size - 1) // batch_size
    pbar = tqdm(range(0, N, batch_size), total=num_steps,
                unit="batch", leave=False)

    for start in pbar:
        idx      = indices[start : start + batch_size]
        xb, yb   = X[idx], y[idx]
        if augment_fn is not None:
            xb = augment_fn(xb)

        logits            = model.forward(xb, training=True)
        loss, grad_logits = _cross_entropy(logits, yb)
        model.backward(grad_logits)

        optimizer.params = _get_params(model)
        optimizer.step(t + num_batches + 1)

        bs = len(yb)
        total_loss    += loss * bs
        total_correct += int((logits.argmax(axis=-1) == yb).sum())
        seen          += bs
        num_batches   += 1

        pbar.set_postfix(loss=f"{total_loss / seen:.4f}",
                         acc=f"{total_correct / seen:.4f}")

    return total_loss / N, total_correct / N


def validate(
    model, X: np.ndarray, y: np.ndarray, batch_size: int,
    val_transform_fn=None,
) -> tuple[float, float]:
    """Evaluate the model without weight updates.

    Args:
        model:      VisionTransformer.
        X:          (N, C, H, W) images.
        y:          (N,) integer labels.
        batch_size: Batch size for inference.

    Returns:
        (mean_loss, accuracy).
    """
    N = X.shape[0]
    if N == 0:
        return 0.0, 0.0

    total_loss    = 0.0
    total_correct = 0

    num_steps = (N + batch_size - 1) // batch_size
    pbar = tqdm(range(0, N, batch_size), total=num_steps,
                unit="batch", leave=False, desc="Validating")

    for start in pbar:
        xb = X[start : start + batch_size]
        yb = y[start : start + batch_size]
        if val_transform_fn is not None:
            xb = val_transform_fn(xb)

        logits   = model.forward(xb, training=False)
        loss, _  = _cross_entropy(logits, yb)

        total_loss    += loss * len(yb)
        total_correct += int((logits.argmax(axis=-1) == yb).sum())

    return total_loss / N, total_correct / N


# ---------------------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------------------

def train(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    epochs:  int,
    lr:      float,
    batch_size: int,
    warmup_epochs: int = 5,
    weight_decay: float = 1e-5,
    checkpoint_prefix: str = "checkpoint",
    augment_fn=None,
    val_transform_fn=None,
    start_epoch: int = 0,
    history_path: str | None = None,
    history_meta: dict | None = None,
    initial_history: dict | None = None,
) -> dict:
    """Train model with cosine LR schedule and early stopping (patience=10).

    Saves a checkpoint after every epoch to weights/{checkpoint_prefix}_epoch_{n}.npy,
    tracks the best model at weights/{checkpoint_prefix}_best.npy, and persists
    history after every epoch when history_path is provided.

    Args:
        model:              VisionTransformer.
        X_train/y_train:    Training images (N, C, H, W) and integer labels (N,).
        X_val/y_val:        Validation images and labels.
        epochs:             Total target epochs (loop runs from start_epoch to epochs).
        lr:                 Peak learning rate (end of warmup).
        batch_size:         Mini-batch size.
        warmup_epochs:      Epochs for linear LR warmup.
        weight_decay:       Decoupled AdamW weight decay for 2D weight matrices.
        checkpoint_prefix:  Filename prefix for saved checkpoints.
        augment_fn:         Callable (batch) → batch, applied to training mini-batches.
        val_transform_fn:   Callable (batch) → batch, applied to validation mini-batches.
        start_epoch:        0-indexed epoch to start/resume from.
        history_path:       Optional .npy path to persist history after every epoch.
        history_meta:       Optional dict merged alongside "history" when saving history_path.
        initial_history:    Optional prior history dict to append to when resuming.

    Returns:
        history: dict of lists — train_loss, train_acc, val_loss, val_acc, lr.
    """
    optimizer = Adam(_get_params(model), lr=lr, weight_decay=weight_decay)
    if initial_history is not None:
        history = {k: list(initial_history.get(k, [])) for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr")}
    else:
        history = dict(train_loss=[], train_acc=[], val_loss=[], val_acc=[], lr=[])

    best_val_loss     = min(history["val_loss"]) if history["val_loss"] else float("inf")
    patience          = 0
    batches_per_epoch = (len(X_train) + batch_size - 1) // batch_size if len(X_train) > 0 else 0
    t                 = start_epoch * batches_per_epoch

    for epoch in range(start_epoch, epochs):
        current_lr   = cosine_schedule(epoch, epochs, warmup_epochs, lr)
        optimizer.lr = current_lr

        train_loss, train_acc = train_one_epoch(
            model, X_train, y_train, batch_size, optimizer, t,
            augment_fn=augment_fn,
        )
        t += batches_per_epoch

        val_loss, val_acc = validate(model, X_val, y_val, batch_size, val_transform_fn=val_transform_fn)

        _save_checkpoint(model, epoch + 1, prefix=checkpoint_prefix)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if history_path is not None:
            _save_history(history, history_path, meta=history_meta)

        print(
            f"Epoch {epoch + 1:3d} | "
            f"loss {train_loss:.4f} | acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | "
            f"lr {current_lr:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience      = 0
            _save_checkpoint(
                model, epoch + 1, prefix=checkpoint_prefix,
                path=f"weights/{checkpoint_prefix}_best.npy",
            )
        else:
            patience += 1
            if patience >= 10:
                print(f"Early stopping at epoch {epoch + 1} (patience=10).")
                break

    return history
