# Vision Transformer from Scratch

A Vision Transformer (ViT) written from scratch in pure NumPy. No PyTorch, no TensorFlow, no autograd. Built to understand every forward pass and gradient, and put to work classifying cute dogs across 120 breeds.

**Live demo:** [whichdog.nathankurien.com](https://whichdog.nathankurien.com) (runs this exact pure-NumPy model on Google Cloud Run with live attention maps).

## Results

- **MNIST (from scratch, ViT-Small):** `98.58%` val accuracy (epoch 37)
- **Stanford Dogs (120 breeds, ViT-Base fine-tuned):** `87.62%` top-1 val accuracy (`val_loss = 0.3857`, epoch 2), ~250 ms per photo on CPU, with live attention rollout heatmaps
- **Parity with PyTorch/`timm`:** `0.99997` logit cosine similarity on real images (`0.0` preprocessing diff) after exporting pretrained `vit_base_patch16_224` weights to `.npy`
- **Gradient checks:** all 23 parameter tensors pass central finite differences (`max rel error < 3e-7`)

## Under the hood

Every layer (patch projection, pre-norm transformer blocks, GELU, LayerNorm, multi-head self-attention, AdamW, and attention rollout) is hand-derived in `float32` NumPy.

**Self-attention and softmax backward** (`src/attention.py`):

$$
A = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right), \qquad \frac{\partial \mathcal{L}}{\partial S_i} = A_i \left(\frac{\partial \mathcal{L}}{\partial A_i} - \sum_j A_j \frac{\partial \mathcal{L}}{\partial A_j}\right)
$$

**Closed-form LayerNorm backward** (`src/transformer.py`, Ba et al., 2016):

$$
\frac{\partial \mathcal{L}}{\partial x} = \frac{1}{\sigma}\left(\hat{g} - \overline{\hat{g}} - \hat{x}\,\overline{\hat{g} \odot \hat{x}}\right), \qquad \hat{g} = \gamma \odot \frac{\partial \mathcal{L}}{\partial y}
$$

**Decoupled AdamW** (`src/train.py`, applied to 2D weight matrices only; biases, LayerNorm scales, and token/positional embeddings excluded):

$$
\theta_t = (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

**Attention rollout** (`src/visualize.py`, Abnar & Zuidema, 2020) to see where the `[CLS]` token looked across all 12 layers:

$$
\tilde{A}^{(l)} = \mathrm{row\_norm}\left(\frac{1}{2}A^{(l)} + \frac{1}{2}I\right), \qquad R = \prod_{l=L}^{1}\tilde{A}^{(l)}
$$

### Transfer learning details (Stanford Dogs)

Training ViT-Base from scratch on ~171 images per breed won't converge, so pretrained `vit_base_patch16_224` weights are exported once from `timm` (splitting the fused `(3D, D)` QKV projection into separate `W_q, W_k, W_v` matrices and transposing linear layers). During fine-tuning, input embeddings (`patch_embed`, `cls_token`, `pos_embed`) and the first 8 of 12 blocks are frozen, which disables dropout inside them and short-circuits `backward()` at block 8. Combined with end-to-end `float32` and lazy per-batch JPEG loading (`<10 MB` RAM), epochs drop from ~5 hours to ~1.3 hours on CPU.

| Model | Image | Patches | Embed | Layers | Heads | MLP |
|---|---|---|---|---|---|---|
| ViT-Small (MNIST) | 96×96 | 36 (16×16) | 192 | 6 | 3 | 768 |
| ViT-Base (Dogs) | 224×224 | 196 (16×16) | 768 | 12 | 12 | 3072 |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Tests:**
```bash
pytest tests/ -v
```

**Train MNIST:**
```bash
python scripts/train_mnist.py
```

**Fine-tune on Stanford Dogs** (`timm` + `torch` only needed once for weight export):
```bash
python scripts/export_timm_weights.py --model vit_base_patch16_224 --output weights/ --validate
python scripts/train_dogs.py --config configs/vit_base.yaml --pretrained weights/vit_base_patch16_224_pretrained.npy
```

**Try it on your own dog photos** (pure-NumPy FastAPI app + upload UI):
```bash
pip install -r app/requirements.txt
uvicorn app.main:app --reload --port 8080
```
See `docs/DEPLOY_CLOUD_RUN.md` for deploying the container to Google Cloud Run.

## Layout

- `src/`: `attention.py`, `transformer.py`, `vit.py`, `train.py`, `preprocessing.py`, `visualize.py`
- `scripts/`: `export_timm_weights.py`, `train_mnist.py`, `train_dogs.py`
- `app/`: FastAPI inference service + upload UI (`Dockerfile` at repo root)
- `notebooks/`: walkthroughs for attention, MNIST, Dogs fine-tuning, and attention visualisation
- `tests/`: unit, gradient, export, preprocessing, visualisation, and API tests

## References

- Dosovitskiy et al. (2021), [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Abnar & Zuidema (2020), [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928)
- Ba et al. (2016), [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [`timm`](https://github.com/rwightman/pytorch-image-models), [Stanford Dogs Dataset](http://vision.stanford.edu/adit/ImageSets/)
