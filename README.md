# Vision Transformer from Scratch

Pure NumPy implementation of multi-head self-attention and Vision Transformers (ViT). No PyTorch, no TensorFlow. The end goal is a dog breed classifier on Stanford Dogs (120 classes) using transfer learning from timm pre-trained weights.

## Status

| Phase | Goal | Status |
|-------|------|--------|
| 1 | MultiHeadAttention + backprop | ✅ Done (`notebooks/01_SelfAttention.ipynb`) |
| 2 | ViT on MNIST (≥95% val acc) | ✅ Done — 98.58% val acc @ epoch 37 (`notebooks/02_ViTonMNIST.ipynb`) |
| 3 | Fine-tune on Stanford Dogs (≥75%) | 🔧 In progress — 5-epoch run underway (~1.3h/epoch in float32 + lazy loading; `notebooks/03_FinetuningDogs.ipynb`) |
| 4 | Attention visualisation | ✅ Module & notebook ready (`src/visualize.py`, `notebooks/04_AttentionVisualization.ipynb`) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For Phase 3 fine-tuning, also install `timm` and `torch` to export pre-trained weights (one-time, not a runtime dependency):

```bash
pip install timm torch
```

## Training

```bash
# MNIST baseline (downloads dataset automatically)
python scripts/train_mnist.py

# Optional overrides
python scripts/train_mnist.py --epochs 10 --batch-size 128
```

Checkpoints are saved to `weights/checkpoint_epoch_{n}.npy` after every epoch. Training history is saved to `weights/mnist_history.npy` on completion.

### Stanford Dogs fine-tuning

```bash
# 1. Export pretrained ViT-Base weights from timm (one-time)
python scripts/export_timm_weights.py --model vit_base_patch16_224 --output weights/ --validate

# 2. Download Stanford Dogs to data/dogs/Images/ (see references below)

# 3. Fine-tune
python scripts/train_dogs.py \
    --config configs/vit_base.yaml \
    --pretrained weights/vit_base_patch16_224_pretrained.npy

# Resume from a checkpoint or evaluate only
python scripts/train_dogs.py \
    --config configs/vit_base.yaml \
    --resume weights/dogs_checkpoint_epoch_3.npy
python scripts/train_dogs.py \
    --config configs/vit_base.yaml \
    --resume weights/dogs_checkpoint_best.npy --eval-only

# Smoke test with a small slice of data
python scripts/train_dogs.py \
    --config configs/vit_base.yaml \
    --pretrained weights/vit_base_patch16_224_pretrained.npy \
    --epochs 2 --batch-size 16 --max-per-class 5 \
    --checkpoint-prefix smoke_dogs --history-path weights/smoke_dogs_history.npy
```

Dogs checkpoints are saved to `weights/dogs_checkpoint_epoch_{n}.npy` (plus `weights/dogs_checkpoint_best.npy` on val_loss improvement, ~328 MB in float32). History and class names are persisted after every epoch to `weights/dogs_history.npy`.

**CPU runtime:** ~18 min/epoch for ViT-Small at 96×96; ~1.3 h/epoch for ViT-Base at 224×224 (float32 with frozen-block backward skip). Early stopping triggers after 10 epochs of no val_loss improvement.

**MNIST results:** 98.58% val accuracy at epoch 37 (train acc 98.78%). Training loss continued to decrease past ~epoch 20 while val loss plateaued around 0.07, indicating the model has saturated the task rather than catastrophically overfit — val accuracy kept improving.

## Testing

```bash
pytest tests/ -v -m "not slow"                        # fast (~2s)
pytest tests/test_attention.py -k "gradient"          # numerical gradient check (~30s)
```

## Architecture

Everything, forward pass, backward pass, weight updates, is implemented in NumPy.

**ViT-Small** (MNIST baseline): `embed_dim=192, layers=6, heads=3, mlp_dim=768, img_size=96, patch_size=16`

**ViT-Base** (Dogs fine-tuning): `embed_dim=768, layers=12, heads=12, mlp_dim=3072, img_size=224, patch_size=16`

Key implementation choices:
- Pre-norm transformer blocks (LayerNorm -> sublayer -> residual)
- Learnable positional encoding and [CLS] token
- Numerically stable softmax backward
- LayerNorm backward via the Ba et al. (2016) closed-form expression
- AdamW (decoupled weight decay) with cosine LR schedule and linear warmup

## Stanford Dogs — Phase 3 notes

The dataset has ~171 images per class, which is tight. A few things that matter at this scale:

- **Weight transfer** — exports ViT-Base weights from timm, splits the fused QKV matrix `(3D, D)` into separate W_q/W_k/W_v, saves to `.npy`. Run `python scripts/export_timm_weights.py --validate` to confirm preprocessing + forward pass match timm on a real dog image (cosine similarity `0.99997`, exact top-1 match).
- **Preprocessing** — matches timm's `vit_base_patch16_224` (`mean=std=0.5`, bicubic aspect-preserving resize to 248, center crop to 224), configured in `configs/vit_base.yaml`.
- **Freezing** — first 8 of 12 blocks plus input embeddings (`patch_embed`, `cls_token`, `pos_embed`) frozen via `model.freeze_layers(until=-4)`, disabling dropout on frozen blocks and skipping backward through them.
- **Augmentation** — per-batch reflect-pad random crop + horizontal flip (`augment_batch`) applied in the training loop.
- **AdamW** — decoupled weight decay applied to 2D weight matrices only (biases, LayerNorm params, and token/positional embeddings excluded).

Expected val accuracy with this setup: ~80-85% without augmentation, ~85-90% with. The ≥75% target is conservative.

## References

- Dosovitskiy et al. (2021) [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- Vaswani et al. (2017) [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- timm [rwightman/pytorch-image-models](https://github.com/rwightman/pytorch-image-models)
