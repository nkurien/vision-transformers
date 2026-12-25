import gzip
import math
import os
import struct
import urllib.request

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# MNIST
# ---------------------------------------------------------------------------

_MNIST_BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
_MNIST_FILES = {
    "train-images": "train-images-idx3-ubyte.gz",
    "train-labels": "train-labels-idx1-ubyte.gz",
}


def _download(url: str, dest: str) -> None:
    print(f"Downloading {os.path.basename(dest)} ...", flush=True)
    urllib.request.urlretrieve(url, dest)


def _parse_images(data: bytes) -> np.ndarray:
    """Parse IDX3 image bytes → uint8 array (N, H, W)."""
    magic, n, h, w = struct.unpack_from(">IIII", data, 0)
    if magic != 0x00000803:
        raise ValueError(f"Bad IDX3 magic: {magic:#010x}")
    return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, h, w)


def _parse_labels(data: bytes) -> np.ndarray:
    """Parse IDX1 label bytes → uint8 array (N,)."""
    magic, n = struct.unpack_from(">II", data, 0)
    if magic != 0x00000801:
        raise ValueError(f"Bad IDX1 magic: {magic:#010x}")
    return np.frombuffer(data, dtype=np.uint8, offset=8)


def _resize_nearest(images: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Nearest-neighbour resize (N, H, W) → (N, th, tw) in one vectorised op."""
    _, h, w = images.shape
    row_idx = (np.arange(th) * h / th).astype(np.intp)
    col_idx = (np.arange(tw) * w / tw).astype(np.intp)
    return images[:, row_idx[:, None], col_idx[None, :]]


def load_mnist(
    data_dir: str = "data/mnist",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load (and download if necessary) MNIST, resized to 96×96.

    Returns:
        X_train: (50000, 1, 96, 96) float32 in [-1, 1]
        y_train: (50000,)           int32
        X_val:   (10000, 1, 96, 96) float32 in [-1, 1]
        y_val:   (10000,)           int32

    The last 10k samples of the 60k training set are used as validation.
    """
    os.makedirs(data_dir, exist_ok=True)

    paths = {}
    for key, fname in _MNIST_FILES.items():
        dest = os.path.join(data_dir, fname)
        if not os.path.exists(dest):
            _download(_MNIST_BASE + fname, dest)
        paths[key] = dest

    with gzip.open(paths["train-images"], "rb") as f:
        images = _parse_images(f.read())   # (60000, 28, 28) uint8

    with gzip.open(paths["train-labels"], "rb") as f:
        labels = _parse_labels(f.read())   # (60000,) uint8

    # Normalise to [-1, 1]
    images = images.astype(np.float32) / 127.5 - 1.0

    # Nearest-neighbour resize 28×28 → 96×96
    images = _resize_nearest(images, 96, 96)   # (60000, 96, 96)

    # Add channel dim → (N, 1, 96, 96)
    images = images[:, np.newaxis, :, :]

    # Train / val split — last 10k as validation
    X_train = images[:50_000]
    y_train = labels[:50_000].astype(np.int32)
    X_val   = images[50_000:]
    y_val   = labels[50_000:].astype(np.int32)

    return X_train, y_train, X_val, y_val


# ---------------------------------------------------------------------------
# Stanford Dogs
# ---------------------------------------------------------------------------

# Default ViT-Base (timm augreg_in21k_ft_in1k) channel statistics — maps [0, 1] → [-1, 1]
_VIT_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_VIT_STD  = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def _load_image(
    path: str,
    img_size: int,
    mean: tuple[float, float, float] | np.ndarray = _VIT_MEAN,
    std: tuple[float, float, float] | np.ndarray = _VIT_STD,
    crop_pct: float = 0.9,
) -> np.ndarray:
    """Load an image matching timm ViT preprocessing: bicubic resize + center crop + normalise.

    Resizes the shortest edge to floor(img_size / crop_pct) preserving aspect ratio
    (e.g. 248 for img_size=224, crop_pct=0.9), center-crops to (img_size, img_size),
    scales pixels to [0, 1], and normalises with (mean, std).

    Returns:
        (3, img_size, img_size) float32 array.
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size

    if crop_pct < 1.0:
        resize_size = max(int(math.floor(img_size / crop_pct)), img_size)
    else:
        resize_size = img_size

    if w <= h:
        new_w = resize_size
        new_h = max(int(resize_size * h / w), img_size)
    else:
        new_h = resize_size
        new_w = max(int(resize_size * w / h), img_size)

    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = int(round((new_w - img_size) / 2.0))
    top  = int(round((new_h - img_size) / 2.0))
    img  = img.crop((left, top, left + img_size, top + img_size))

    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr  = np.asarray(std,  dtype=np.float32)
    x = np.asarray(img, dtype=np.float32) / 255.0             # (H, W, 3) in [0, 1]
    x = (x - mean_arr) / std_arr
    return x.transpose(2, 0, 1)                               # (3, H, W)


def _split_dogs_paths(
    data_dir: str,
    val_fraction: float = 0.2,
    seed: int = 0,
    max_per_class: int | None = None,
) -> tuple[list[str], np.ndarray, list[str], np.ndarray, list[str]]:
    """Scan data_dir/{breed}/*.jpg and return deterministic per-class train/val splits."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dogs data not found at '{data_dir}'. "
            "Download from http://vision.stanford.edu/adit/ImageSets/ and extract there."
        )

    class_names = sorted(
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    )
    if not class_names:
        raise ValueError(f"No subdirectories found in '{data_dir}'.")

    rng = np.random.default_rng(seed)
    train_paths, y_train_list = [], []
    val_paths,   y_val_list   = [], []

    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls)
        paths = sorted(
            os.path.join(cls_dir, f)
            for f in os.listdir(cls_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not paths:
            continue

        rng.shuffle(paths)
        if max_per_class is not None:
            paths = paths[:max_per_class]

        if val_fraction > 0 and len(paths) > 1:
            n_val = max(1, int(len(paths) * val_fraction))
        else:
            n_val = 0

        val_paths.extend(paths[:n_val])
        y_val_list.extend([label] * n_val)
        train_paths.extend(paths[n_val:])
        y_train_list.extend([label] * (len(paths) - n_val))

    return (
        train_paths,
        np.array(y_train_list, dtype=np.int32),
        val_paths,
        np.array(y_val_list, dtype=np.int32),
        class_names,
    )


class LazyImageDataset:
    """Array-like image dataset that decodes and preprocesses mini-batches on demand.

    Avoids holding the full ~12 GB float32 Stanford Dogs tensor in RAM on 16 GB machines
    while keeping the same indexing interface (`.shape`, `len()`, slice/fancy indexing)
    expected by `train_one_epoch` and `validate`.
    """

    def __init__(
        self,
        paths: list[str],
        img_size: int = 224,
        mean: tuple[float, float, float] | np.ndarray = _VIT_MEAN,
        std: tuple[float, float, float] | np.ndarray = _VIT_STD,
        crop_pct: float = 0.9,
    ):
        self.paths    = list(paths)
        self.img_size = img_size
        self.mean     = mean
        self.std      = std
        self.crop_pct = crop_pct
        self.dtype    = np.float32

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (len(self.paths), 3, self.img_size, self.img_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx) -> np.ndarray:
        if isinstance(idx, (int, np.integer)):
            return _load_image(
                self.paths[int(idx)], self.img_size,
                mean=self.mean, std=self.std, crop_pct=self.crop_pct,
            )
        if isinstance(idx, slice):
            selected = self.paths[idx]
        else:
            selected = [self.paths[int(i)] for i in idx]
        if not selected:
            return np.empty((0, 3, self.img_size, self.img_size), dtype=np.float32)
        out = np.empty((len(selected), 3, self.img_size, self.img_size), dtype=np.float32)
        for i, p in enumerate(selected):
            out[i] = _load_image(
                p, self.img_size,
                mean=self.mean, std=self.std, crop_pct=self.crop_pct,
            )
        return out


def load_dogs_lazy(
    data_dir: str = "data/dogs/Images",
    img_size: int = 224,
    val_fraction: float = 0.2,
    seed: int = 0,
    max_per_class: int | None = None,
    mean: tuple[float, float, float] | np.ndarray = _VIT_MEAN,
    std: tuple[float, float, float] | np.ndarray = _VIT_STD,
    crop_pct: float = 0.9,
) -> tuple[LazyImageDataset, np.ndarray, LazyImageDataset, np.ndarray, list[str]]:
    """Return lazy-loaded train/val datasets for Stanford Dogs using <10 MB RAM."""
    train_paths, y_train, val_paths, y_val, class_names = _split_dogs_paths(
        data_dir=data_dir,
        val_fraction=val_fraction,
        seed=seed,
        max_per_class=max_per_class,
    )
    X_train = LazyImageDataset(train_paths, img_size=img_size, mean=mean, std=std, crop_pct=crop_pct)
    X_val   = LazyImageDataset(val_paths,   img_size=img_size, mean=mean, std=std, crop_pct=crop_pct)
    return X_train, y_train, X_val, y_val, class_names


def load_dogs(
    data_dir: str = "data/dogs/Images",
    img_size: int = 224,
    val_fraction: float = 0.2,
    seed: int = 0,
    max_per_class: int | None = None,
    mean: tuple[float, float, float] | np.ndarray = _VIT_MEAN,
    std: tuple[float, float, float] | np.ndarray = _VIT_STD,
    crop_pct: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load Stanford Dogs from a folder-per-breed directory tree into memory.

    Expected layout: data_dir/{breed_folder}/{image}.jpg
    For full-dataset training on 16 GB machines, prefer `load_dogs_lazy`.
    """
    train_paths, y_train, val_paths, y_val, class_names = _split_dogs_paths(
        data_dir=data_dir,
        val_fraction=val_fraction,
        seed=seed,
        max_per_class=max_per_class,
    )
    X_train = np.empty((len(train_paths), 3, img_size, img_size), dtype=np.float32)
    for i, p in enumerate(train_paths):
        X_train[i] = _load_image(p, img_size, mean=mean, std=std, crop_pct=crop_pct)

    X_val = np.empty((len(val_paths), 3, img_size, img_size), dtype=np.float32)
    for i, p in enumerate(val_paths):
        X_val[i] = _load_image(p, img_size, mean=mean, std=std, crop_pct=crop_pct)

    return X_train, y_train, X_val, y_val, class_names



# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------


def augment_batch(x: np.ndarray, crop_size: int, pad: int = 0) -> np.ndarray:
    """Random crop + random horizontal flip for a training mini-batch.

    Args:
        x:         (B, C, H, W) images — H and W must be >= crop_size.
        crop_size: Target spatial size (e.g. 224 for ViT-Base).
        pad:       Pixels of reflect-padding added on each side before cropping.
                   Use when images are already at crop_size to get spatial jitter
                   without loading larger images into memory.

    Returns:
        (B, C, crop_size, crop_size) augmented batch.
    """
    B, C, H, W = x.shape
    if pad > 0:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='reflect')
        H += 2 * pad
        W += 2 * pad
    out = np.empty((B, C, crop_size, crop_size), dtype=x.dtype)
    for i in range(B):
        top  = np.random.randint(0, H - crop_size + 1)
        left = np.random.randint(0, W - crop_size + 1)
        crop = x[i, :, top:top + crop_size, left:left + crop_size]
        if np.random.rand() < 0.5:
            crop = crop[:, :, ::-1]
        out[i] = crop
    return out


def center_crop(x: np.ndarray, crop_size: int) -> np.ndarray:
    """Deterministic center crop for validation / inference.

    Args:
        x:         (B, C, H, W) images.
        crop_size: Target spatial size.

    Returns:
        (B, C, crop_size, crop_size)
    """
    _, _, H, W = x.shape
    top  = (H - crop_size) // 2
    left = (W - crop_size) // 2
    return x[:, :, top:top + crop_size, left:left + crop_size].copy()


# ---------------------------------------------------------------------------
# Patch extraction
# ---------------------------------------------------------------------------

def extract_patches(x: np.ndarray, patch_size: int) -> np.ndarray:
    """Extract non-overlapping patches from a batch of images.

    Args:
        x:          (N, C, H, W) — H and W must be divisible by patch_size.
        patch_size: Side length of each square patch.

    Returns:
        patches: (N, num_patches, patch_dim)
                 where num_patches = (H/P)*(W/P) and patch_dim = P*P*C,
                 ordered in raster scan (row-major, left-to-right, top-to-bottom).
    """
    N, C, H, W = x.shape
    P = patch_size
    assert H % P == 0 and W % P == 0, "H and W must be divisible by patch_size"
    h, w = H // P, W // P
    x = x.reshape(N, C, h, P, w, P)
    x = x.transpose(0, 2, 4, 1, 3, 5)   # (N, h, w, C, P, P)
    return x.reshape(N, h * w, P * P * C)
