"""Fine-tune ViT-Base on Stanford Dogs using pre-trained ImageNet weights.

Usage:
    python scripts/train_dogs.py \\
        --config configs/vit_base.yaml \\
        --pretrained weights/vit_base_patch16_224_pretrained.npy

    # Resume from a fine-tuned checkpoint:
    python scripts/train_dogs.py \\
        --config configs/vit_base.yaml \\
        --resume weights/dogs_checkpoint_epoch_3.npy

    # Evaluate a checkpoint without training:
    python scripts/train_dogs.py \\
        --config configs/vit_base.yaml \\
        --resume weights/dogs_checkpoint_best.npy --eval-only

    # Smoke test with a small slice of data:
    python scripts/train_dogs.py \\
        --config configs/vit_base.yaml \\
        --pretrained weights/vit_base_patch16_224_pretrained.npy \\
        --epochs 2 --batch-size 8 --max-per-class 10 \\
        --checkpoint-prefix smoke_dogs --history-path weights/smoke_dogs_history.npy
"""

import argparse
import os
import re
import sys
from functools import partial

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import augment_batch, load_dogs_lazy
from train import load_weights, train, validate
from vit import VisionTransformer


def _infer_start_epoch(checkpoint_path: str) -> int:
    match = re.search(r"_epoch_(\d+)\.npy$", os.path.basename(checkpoint_path))
    return int(match.group(1)) if match else 0


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Fine-tune ViT on Stanford Dogs")
    parser.add_argument("--config",            required=True,  help="Path to YAML config")
    parser.add_argument("--pretrained",        default=None,   help="Path to pretrained .npy weights (head skipped)")
    parser.add_argument("--resume",            default=None,   help="Path to Dogs checkpoint .npy to resume/eval (loads head)")
    parser.add_argument("--start-epoch",       type=int, default=None, help="0-indexed epoch to resume from (inferred from --resume filename if omitted)")
    parser.add_argument("--eval-only",         action="store_true",    help="Evaluate checkpoint on validation set and exit")
    parser.add_argument("--data-dir",          default="data/dogs/Images")
    parser.add_argument("--epochs",            type=int, default=None, help="Override config epochs")
    parser.add_argument("--batch-size",        type=int, default=None, help="Override config batch_size")
    parser.add_argument("--max-per-class",     type=int, default=None,
                        help="Cap images per class (useful for smoke tests)")
    parser.add_argument("--checkpoint-prefix", default="dogs_checkpoint",
                        help="Filename prefix for saved checkpoints under weights/")
    parser.add_argument("--history-path",      default="weights/dogs_history.npy",
                        help="Path to persist training history after every epoch")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.pretrained is None and args.resume is None:
        sys.exit("Provide either --pretrained (start fine-tuning) or --resume (continue/evaluate).")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mcfg = cfg["model"]
    pcfg = cfg.get("preprocessing", {})
    tcfg = cfg["training"]

    epochs     = args.epochs     if args.epochs     is not None else tcfg["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else tcfg["batch_size"]

    print("Indexing Stanford Dogs (lazy per-batch loading)...")
    X_train, y_train, X_val, y_val, class_names = load_dogs_lazy(
        data_dir=args.data_dir,
        img_size=mcfg["img_size"],
        max_per_class=args.max_per_class,
        mean=pcfg.get("mean", (0.5, 0.5, 0.5)),
        std=pcfg.get("std", (0.5, 0.5, 0.5)),
        crop_pct=pcfg.get("crop_pct", 0.9),
    )
    num_classes = len(class_names)
    print(f"  {num_classes} classes | train: {len(X_train)}  val: {len(X_val)}")

    model = VisionTransformer(
        img_size=mcfg["img_size"],
        patch_size=mcfg["patch_size"],
        embed_dim=mcfg["embed_dim"],
        num_layers=mcfg["num_layers"],
        num_heads=mcfg["num_heads"],
        mlp_dim=mcfg["mlp_dim"],
        num_classes=num_classes,
        dropout=mcfg["dropout"],
    )

    initial_history = None
    start_epoch = 0
    if args.resume is not None:
        print(f"Resuming weights from {args.resume} (including head)...")
        load_weights(model, args.resume, skip_head=False)
        start_epoch = args.start_epoch if args.start_epoch is not None else _infer_start_epoch(args.resume)
        if os.path.exists(args.history_path) and not args.eval_only:
            saved = np.load(args.history_path, allow_pickle=True).item()
            if isinstance(saved, dict) and "history" in saved:
                initial_history = saved["history"]
    else:
        print(f"Loading pretrained weights from {args.pretrained} (head skipped)...")
        load_weights(model, args.pretrained, skip_head=True)

    if args.eval_only:
        val_loss, val_acc = validate(model, X_val, y_val, batch_size=batch_size)
        print(f"Validation | loss {val_loss:.4f} | acc {val_acc:.4f}")
        return {"val_loss": val_loss, "val_acc": val_acc}

    freeze_until = tcfg["freeze_until"]
    model.freeze_layers(until=freeze_until)
    n_frozen = sum(getattr(b, "frozen", False) for b in model.encoder.blocks)
    print(f"Frozen {n_frozen}/{len(model.encoder.blocks)} transformer blocks (embeddings frozen: {model.embeddings_frozen})")

    print(
        f"Training epochs {start_epoch + 1}..{epochs}  |  batch {batch_size}  |  "
        f"lr {tcfg['lr']:.1e}  |  wd {tcfg['weight_decay']}"
    )
    history = train(
        model,
        X_train, y_train,
        X_val,   y_val,
        epochs=epochs,
        lr=tcfg["lr"],
        batch_size=batch_size,
        warmup_epochs=tcfg["warmup_epochs"],
        weight_decay=tcfg["weight_decay"],
        checkpoint_prefix=args.checkpoint_prefix,
        augment_fn=partial(augment_batch, crop_size=mcfg["img_size"], pad=16),
        start_epoch=start_epoch,
        history_path=args.history_path,
        history_meta={"class_names": class_names},
        initial_history=initial_history,
    )

    if history["val_acc"]:
        best_val_acc = max(history["val_acc"])
        print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"History saved to {args.history_path}")
    return history


if __name__ == "__main__":
    main()
