"""Evaluate a trained model on the clean test set.

Usage:
    python src/evaluate.py --model results/checkpoints/with_aug/best_model.keras
    python src/evaluate.py --model results/checkpoints/no_aug/best_model.keras

Writes results/tables/eval_clean_<run>.json and, unless --no-predictions,
results/tables/eval_clean_<run>_predictions.npz (per-clip predictions used by
src/aggregate_seeds.py for the McNemar test).
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import yaml
import tensorflow as tf
from sklearn.metrics import f1_score, confusion_matrix
from src.dataset import load_splits, make_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("evaluate")


def compute_far_frr(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-class FAR and FRR.

    FAR_k = FP / (FP + TN)  — fraction of non-k samples predicted as k
    FRR_k = FN / (FN + TP)  — fraction of k samples missed
    """
    far = np.zeros(n_classes)
    frr = np.zeros(n_classes)
    for k in range(n_classes):
        tp = np.sum((y_pred == k) & (y_true == k))
        fp = np.sum((y_pred == k) & (y_true != k))
        fn = np.sum((y_pred != k) & (y_true == k))
        tn = np.sum((y_pred != k) & (y_true != k))
        far[k] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        frr[k] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return far, frr


def predict_model(
    model: tf.keras.Model,
    test_samples: list[tuple[Path, int]],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over `test_samples` (in list order). Returns (y_true, y_pred, probs)."""
    test_ds = make_dataset(test_samples, batch_size=batch_size, shuffle=False)
    y_true_list, prob_list = [], []
    for x, y in test_ds:
        prob_list.append(model(x, training=False).numpy())
        y_true_list.append(y.numpy())
    probs = np.concatenate(prob_list).astype(np.float32)
    y_true = np.concatenate(y_true_list).astype(np.int64)
    y_pred = probs.argmax(axis=-1).astype(np.int64)
    return y_true, y_pred, probs


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    """Accuracy, macro F1, per-class FAR/FRR (mean over all classes) and confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(classes)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n)))
    far, frr = compute_far_frr(y_true, y_pred, n)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "far_mean": float(far.mean()),
        "frr_mean": float(frr.mean()),
        "per_class_far": {classes[k]: float(far[k]) for k in range(n)},
        "per_class_frr": {classes[k]: float(frr[k]) for k in range(n)},
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model(
    model: tf.keras.Model,
    test_samples: list[tuple[Path, int]],
    classes: list[str],
    batch_size: int = 64,
) -> dict:
    """Compute accuracy, macro F1, per-class FAR/FRR, confusion matrix."""
    y_true, y_pred, _ = predict_model(model, test_samples, batch_size=batch_size)
    return metrics_from_predictions(y_true, y_pred, classes)


def save_predictions(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    stems: list[str],
    classes: list[str],
) -> None:
    """Persist per-clip predictions (no pickling, so the file stays portable)."""
    np.savez_compressed(
        path,
        y_true=np.asarray(y_true, dtype=np.int64),
        y_pred=np.asarray(y_pred, dtype=np.int64),
        probs=np.asarray(probs, dtype=np.float32),
        stems=np.array(list(stems)),
        classes=np.array(list(classes)),
    )


def load_predictions(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--no-predictions", action="store_true",
                        help="Do not write the per-clip predictions .npz")
    args = parser.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))

    root = cfg["corpus_root"]
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = cfg["classes"]
    results_dir = Path(cfg["results_dir"])

    _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)
    model = tf.keras.models.load_model(args.model)
    y_true, y_pred, probs = predict_model(model, test_s, batch_size=cfg["training"]["batch_size"])
    results = metrics_from_predictions(y_true, y_pred, classes)

    run_name = Path(args.model).parent.name
    out_path = results_dir / "tables" / f"eval_clean_{run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_predictions:
        pred_path = results_dir / "tables" / f"eval_clean_{run_name}_predictions.npz"
        save_predictions(pred_path, y_true, y_pred, probs, [p.stem for p, _ in test_s], classes)
        log.info(f"Predictions saved to {pred_path}")

    print(f"\nClean evaluation — {run_name}:")
    print(f"  Accuracy  : {results['accuracy']:.4f}")
    print(f"  Macro F1  : {results['macro_f1']:.4f}")
    print(f"  FAR (mean): {results['far_mean']:.4f}")
    print(f"  FRR (mean): {results['frr_mean']:.4f}")
    print(f"\nSaved to {out_path}")
