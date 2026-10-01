"""Train DS-CNN on Ukrainian KWS dataset.

Usage:
    python src/train.py --augment      # with data augmentation
    python src/train.py --no-augment   # baseline, no augmentation
    python src/train.py --augment --seed 43   # repeat run: overrides training.seed,
                                              # run name becomes with_aug_s43
"""
from __future__ import annotations
import argparse
import random
import logging
from pathlib import Path
import yaml
import numpy as np
import tensorflow as tf
from src.features import cache_features
from src.dataset import load_splits, make_dataset, compute_class_weights, add_train_augmentations
from src.model import build_dscnn
from src.augment import augment_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("train")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def resolve_run_name(augment: bool, seed_override: int | None) -> str:
    """with_aug / no_aug, suffixed _s<seed> only when the seed is overridden."""
    name = "with_aug" if augment else "no_aug"
    if seed_override is not None:
        name += f"_s{seed_override}"
    return name


def resolve_seed(cfg: dict, seed_override: int | None) -> int:
    return int(cfg["training"]["seed"] if seed_override is None else seed_override)


def build_train_samples(
    train_s: list, augment: bool, cache_dir: Path, classes: list[str], logger=None,
) -> list:
    """Audio-domain augmentations belong to the with_aug regime only (the
    original no_aug run predates the _aug cache and trained on originals)."""
    if augment:
        return add_train_augmentations(train_s, cache_dir, classes, logger=logger)
    return list(train_s)


def train(cfg: dict, augment: bool, seed_override: int | None = None) -> None:
    seed = resolve_seed(cfg, seed_override)
    set_seeds(seed)

    corpus_root = cfg["corpus_root"]
    dataset_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", corpus_root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", corpus_root))
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", corpus_root))
    cache_dir = Path(cfg["cache_dir"])
    results_dir = Path(cfg["results_dir"])
    classes = cfg["classes"]
    batch_size = cfg["training"]["batch_size"]
    epochs = cfg["training"]["epochs"]
    lr = cfg["training"]["learning_rate"]
    patience = cfg["training"]["early_stopping_patience"]

    run_name = resolve_run_name(augment, seed_override)
    ckpt_dir = results_dir / "checkpoints" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)

    log.info(f"Run: {run_name} (seed={seed})")
    cache_features(dataset_dir, cache_dir, classes, cfg, logger=log, fallback_dir=raw_dir)

    train_s, dev_s, _ = load_splits(splits_dir, cache_dir, classes, logger=log)
    train_s = build_train_samples(train_s, augment, cache_dir, classes, logger=log)
    train_labels = [l for _, l in train_s]
    class_weights = compute_class_weights(train_labels, n_classes=len(classes))

    aug_fn = (lambda feat: augment_pipeline(feat, cfg)) if augment else None
    train_ds = make_dataset(train_s, batch_size=batch_size, augment_fn=aug_fn, shuffle=True, seed=seed)
    dev_ds = make_dataset(dev_s, batch_size=batch_size, augment_fn=None, shuffle=False)

    mcfg = cfg["model"]
    model = build_dscnn(
        input_shape=(cfg["mfcc"]["n_frames"], cfg["mfcc"]["n_features"], 1),
        n_classes=len(classes),
        filters=mcfg["filters"],
        n_blocks=mcfg["n_dscnn_blocks"],
        dropout=mcfg["dropout"],
    )
    model.summary(print_fn=log.info)

    steps_per_epoch = max(1, len(train_s) // batch_size)
    total_steps = steps_per_epoch * epochs
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr, decay_steps=total_steps, alpha=1e-6,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr_schedule),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_dir / "best_model.keras"), monitor="val_loss", save_best_only=True, verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(results_dir / f"training_log_{run_name}.csv")),
    ]

    log.info("Starting training...")
    model.fit(
        train_ds,
        validation_data=dev_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )
    log.info(f"Saved to {ckpt_dir}/best_model.keras")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--augment", action="store_true")
    group.add_argument("--no-augment", action="store_true")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override training.seed; run name gets an _s<seed> suffix",
    )
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    train(cfg, augment=args.augment, seed_override=args.seed)
