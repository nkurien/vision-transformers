import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from transformer import TransformerEncoder, LayerNorm


class VisionTransformer:
    """Vision Transformer (ViT) for image classification.

    Args:
        img_size:    Input image height/width (square assumed).
        patch_size:  Size of each square patch.
        in_channels: Number of input channels (default 3 for RGB).
        embed_dim:   Token embedding dimension D.
        num_layers:  Number of TransformerEncoder blocks.
        num_heads:   Attention heads per block.
        mlp_dim:     MLP hidden dimension inside each block.
        num_classes: Number of output classes.
        dropout:     Dropout probability.

    forward(x, training=False) → logits (B, num_classes)
        x: (B, C, H, W) float array, pixel values normalised by the caller.
    """

    def __init__(
        self,
        img_size: int,
        patch_size: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        mlp_dim: int,
        num_classes: int,
        in_channels: int = 3,
        dropout: float = 0.0,
        dtype=np.float32,
    ):
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"

        self.patch_size  = patch_size
        self.embed_dim   = embed_dim
        self.in_channels = in_channels
        self.dtype       = dtype

        num_patches = (img_size // patch_size) ** 2
        patch_dim   = patch_size * patch_size * in_channels

        # Patch embedding projection
        scale = math.sqrt(2.0 / (patch_dim + embed_dim))
        self.patch_embed      = (np.random.randn(patch_dim, embed_dim) * scale).astype(dtype)
        self.patch_embed_bias = np.zeros(embed_dim, dtype=dtype)

        # Learnable [CLS] token and positional encoding
        self.cls_token = np.zeros((1, 1, embed_dim), dtype=dtype)
        self.pos_embed = (np.random.randn(1, num_patches + 1, embed_dim) * 0.02).astype(dtype)

        # Transformer encoder
        self.encoder = TransformerEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            dropout=dropout,
            dtype=dtype,
        )

        # Final LayerNorm (applied to CLS token before classification head)
        self.norm = LayerNorm(embed_dim, dtype=dtype)

        # Classification head (linear, on [CLS] output only)
        head_scale    = math.sqrt(2.0 / (embed_dim + num_classes))
        self.head_W   = (np.random.randn(embed_dim, num_classes) * head_scale).astype(dtype)
        self.head_b   = np.zeros(num_classes, dtype=dtype)

        self.embeddings_frozen: bool = False
        self._cache: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        """Run the full ViT forward pass.

        Args:
            x: Input images (B, C, H, W).
            training: Enables dropout when True.

        Returns:
            logits: (B, num_classes)
        """
        B = x.shape[0]

        # 1. Extract and flatten patches: (B, num_patches, patch_dim)
        patches = self._extract_patches(x)

        # 2. Linear patch embedding: (B, num_patches, embed_dim)
        tokens = patches @ self.patch_embed + self.patch_embed_bias

        # 3. Prepend [CLS] token: (B, num_patches+1, embed_dim)
        cls = np.broadcast_to(self.cls_token, (B, 1, self.embed_dim))
        tokens = np.concatenate([cls, tokens], axis=1)

        # 4. Add positional encoding
        tokens = tokens + self.pos_embed

        # 5. Transformer encoder
        tokens = self.encoder.forward(tokens, training=training)

        # 6. Extract [CLS] output, apply final norm, and classify
        cls_out  = tokens[:, 0]                          # (B, embed_dim)
        cls_norm = self.norm.forward(cls_out)            # (B, embed_dim)
        logits   = cls_norm @ self.head_W + self.head_b  # (B, num_classes)

        self._cache = dict(patches=patches, cls_norm=cls_norm)
        return logits

    def freeze_layers(self, until: int) -> None:
        """Freeze early transformer blocks and input embeddings for fine-tuning.

        Args:
            until: If negative (e.g. -4), freeze all blocks except the last abs(until).
                   If non-negative (e.g. 8), freeze the first `until` blocks (0 unfreezes all).
                   When any block is frozen, patch_embed, patch_embed_bias, cls_token, and
                   pos_embed are also frozen so early representations stay aligned with the
                   frozen blocks and backward() can stop at the first trainable block.
        """
        total = len(self.encoder.blocks)
        if until < 0:
            n_frozen = max(total + until, 0)
        else:
            n_frozen = min(until, total)
        for i, block in enumerate(self.encoder.blocks):
            block.frozen = i < n_frozen
        self.embeddings_frozen = n_frozen > 0

    def backward(self, grad_logits: np.ndarray) -> None:
        """Backpropagate from logits to all trainable parameters.

        Args:
            grad_logits: (B, num_classes) — gradient w.r.t. forward logits output.

        Stores on self:
            grad_head_W            (embed_dim, num_classes)
            grad_head_b            (num_classes,)
            grad_cls_token         (1, 1, embed_dim)       — skipped if embeddings_frozen
            grad_pos_encoding      (1, num_patches+1, D)   — skipped if embeddings_frozen
            grad_patch_embed       (patch_dim, embed_dim)  — skipped if embeddings_frozen
            grad_patch_embed_bias  (embed_dim,)            — skipped if embeddings_frozen
        Block / attention weight gradients are stored on their respective modules.
        """
        assert self._cache, "forward() must be called before backward()"
        patches  = self._cache["patches"]   # (B, num_patches, patch_dim)
        cls_norm = self._cache["cls_norm"]  # (B, embed_dim)

        B          = grad_logits.shape[0]
        patch_dim  = patches.shape[2]

        # 1. Classification head: logits = cls_norm @ head_W + head_b
        self.grad_head_W = cls_norm.T @ grad_logits          # (embed_dim, num_classes)
        self.grad_head_b = grad_logits.sum(axis=0)           # (num_classes,)
        grad_cls_norm    = grad_logits @ self.head_W.T       # (B, embed_dim)

        # 1b. Final LayerNorm
        grad_cls_out = self.norm.backward(grad_cls_norm)     # (B, embed_dim)

        # 2. CLS extraction: cls_out = tokens[:, 0]
        #    Route gradient back to position 0; all other positions get zero.
        num_tokens        = self.pos_embed.shape[1]
        grad_tokens       = np.zeros((B, num_tokens, self.embed_dim), dtype=grad_cls_out.dtype)
        grad_tokens[:, 0] = grad_cls_out

        # 3. TransformerEncoder — stop at first trainable block when embeddings are frozen
        if self.embeddings_frozen:
            first_trainable = next(
                (i for i, b in enumerate(self.encoder.blocks) if not getattr(b, "frozen", False)),
                len(self.encoder.blocks),
            )
            self.encoder.backward(grad_tokens, stop_idx=first_trainable)
            return

        grad_tokens = self.encoder.backward(grad_tokens)     # (B, num_tokens, embed_dim)

        # 4. Positional encoding (addition — grad flows straight through)
        #    pos_embed is (1, num_tokens, embed_dim), broadcast over batch.
        self.grad_pos_encoding = grad_tokens.sum(axis=0, keepdims=True)

        # 5. Undo concatenation of [CLS] and patch tokens
        grad_cls_broadcast  = grad_tokens[:, :1, :]          # (B, 1, embed_dim)
        grad_patch_tokens   = grad_tokens[:, 1:, :]          # (B, num_patches, embed_dim)

        # 6. Patch embedding: patch_tokens = patches @ patch_embed + patch_embed_bias
        self.grad_patch_embed = (
            patches.reshape(-1, patch_dim).T
            @ grad_patch_tokens.reshape(-1, self.embed_dim)  # (patch_dim, embed_dim)
        )
        self.grad_patch_embed_bias = grad_patch_tokens.reshape(-1, self.embed_dim).sum(axis=0)

        # 7. [CLS] token: broadcast (1,1,D) → (B,1,D), so sum over batch
        self.grad_cls_token = grad_cls_broadcast.sum(axis=0, keepdims=True)  # (1,1,embed_dim)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_patches(self, x: np.ndarray) -> np.ndarray:
        """Rearrange image pixels into a sequence of flattened patches.

        Args:
            x: (B, C, H, W)

        Returns:
            patches: (B, num_patches, patch_size*patch_size*C)
        """
        B, C, H, W = x.shape
        P  = self.patch_size
        h  = H // P
        w  = W // P
        x  = x.reshape(B, C, h, P, w, P)
        x  = x.transpose(0, 2, 4, 1, 3, 5)   # (B, h, w, C, P, P)
        return x.reshape(B, h * w, P * P * C)
