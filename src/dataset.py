from __future__ import annotations
import logging
import re
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight as _compute_cw


def compute_class_weights(labels: list[int], n_classes: int) -> dict[int, float]:
    """Balanced inverse-frequency weights for model.fit(class_weight=...)."""
    labels_arr = np.array(labels)
    classes = np.arange(n_classes)
    weights = _compute_cw("balanced", classes=classes, y=labels_arr)
    return {int(i): float(w) for i, w in enumerate(weights)}


def load_splits(
    splits_dir: Path,
    cache_dir: Path,
    classes: list[str],
    logger: logging.Logger | None = None,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Return (train, dev, test) lists of (npy_path, class_idx) tuples.

    Split .txt lines may be 'raw/<class>/<stem>.wav', bare 'stem.wav', or 'stem'.
    Maps to cache_dir/<class>/<stem>.npy; skips missing cache files with a warning.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    splits_dir = Path(splits_dir)
    cache_dir = Path(cache_dir)
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    train_s, dev_s, test_s = [], [], []
    total_listed = {"train": 0, "dev": 0, "test": 0}
    total_missing = {"train": 0, "dev": 0, "test": 0}
    for cls in classes:
        possible_dirs = [splits_dir / cls, splits_dir / (cls + "_")]
        cls_dir = next((d for d in possible_dirs if d.exists()), None)
        if cls_dir is None:
            logger.warning(f"Splits dir not found for '{cls}' (tried: {possible_dirs})")
            continue
        idx = class_to_idx[cls]
        for split_name, target in [("train", train_s), ("dev", dev_s), ("test", test_s)]:
            txt = cls_dir / f"{split_name}.txt"
            if not txt.exists():
                logger.warning(f"Missing: {txt}")
                continue
            lines = txt.read_text(encoding="utf-8").strip().splitlines()
            total_listed[split_name] += len(lines)
            n_missing = 0
            for line in lines:
                stem = Path(line.strip()).stem
                npy_path = cache_dir / cls / (stem + ".npy")
                if npy_path.exists():
                    target.append((npy_path, idx))
                else:
                    n_missing += 1
            total_missing[split_name] += n_missing
            if n_missing:
                logger.warning(f"{cls}/{split_name}: {n_missing} entries not in cache")

    loaded = {"train": len(train_s), "dev": len(dev_s), "test": len(test_s)}
    logger.info(f"Splits loaded — train: {loaded['train']}, dev: {loaded['dev']}, test: {loaded['test']}")
    for sp in ("train", "dev", "test"):
        if total_listed[sp]:
            pct = 100.0 * total_missing[sp] / total_listed[sp]
            logger.info(
                f"  {sp}: {loaded[sp]}/{total_listed[sp]} loaded "
                f"({total_missing[sp]} missing from cache, {pct:.2f}%)"
            )
    return train_s, dev_s, test_s


_AUG_SUFFIX_RE = re.compile(r"_aug\d+$")


def add_train_augmentations(
    train_s: list[tuple[Path, int]],
    cache_dir: Path,
    classes: list[str],
    logger: logging.Logger | None = None,
) -> list[tuple[Path, int]]:
    """Append `<stem>_aug<NN>.npy` files to the train set (no dev/test leakage).

    Only augmentations whose original stem belongs to train_s are added —
    this guarantees the dev/test split stays untouched even if augmented
    .npy files happen to live in the same cache directory.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    cache_dir = Path(cache_dir)

    train_stems_by_cls: dict[str, set[str]] = {}
    for npy_path, lbl in train_s:
        cls = classes[lbl]
        train_stems_by_cls.setdefault(cls, set()).add(npy_path.stem)

    extended = list(train_s)
    n_added_per_cls: dict[str, int] = {}
    for cls, stems in train_stems_by_cls.items():
        cls_dir = cache_dir / cls
        if not cls_dir.exists():
            continue
        cls_idx = classes.index(cls)
        for aug_path in cls_dir.glob("*_aug*.npy"):
            orig_stem = _AUG_SUFFIX_RE.sub("", aug_path.stem)
            if orig_stem in stems:
                extended.append((aug_path, cls_idx))
                n_added_per_cls[cls] = n_added_per_cls.get(cls, 0) + 1

    total = sum(n_added_per_cls.values())
    if total:
        logger.info(f"Added {total} training augmentations (train only):")
        for cls in classes:
            n = n_added_per_cls.get(cls, 0)
            if n > 0:
                logger.info(f"  {cls}: +{n}")
    return extended


def _load_npy_fn(npy_path: bytes, label: int):
    feat = np.load(npy_path.decode("utf-8")).astype(np.float32)
    return feat, np.int64(label)


def make_dataset(
    samples: list[tuple[Path, int]],
    batch_size: int,
    augment_fn=None,
    shuffle: bool = True,
    seed: int = 42,
) -> tf.data.Dataset:
    """Return batched tf.data.Dataset yielding ((batch, 98, 39, 1), (batch,)) tensors.

    augment_fn: optional callable (feat_tensor (98,39)) -> feat_tensor applied per sample.
    """
    paths = [str(p) for p, _ in samples]
    labels = [l for _, l in samples]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def load_and_prep(path, label):
        feat, lbl = tf.numpy_function(_load_npy_fn, [path, label], [tf.float32, tf.int64])
        feat.set_shape([98, 39])
        lbl.set_shape([])
        if augment_fn is not None:
            feat = augment_fn(feat)
        return tf.expand_dims(feat, axis=-1), lbl  # (98, 39, 1)

    ds = ds.map(load_and_prep, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
