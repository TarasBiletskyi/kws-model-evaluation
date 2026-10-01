"""Noise robustness evaluation: Gaussian noise added to raw WAV audio.

Noise is applied to raw WAV (not cached features) for realism. Optimised to
load each WAV once and apply all SNR levels to it (5-7x speedup).

Usage:
    python -m src.noise_eval --model results/checkpoints/with_aug/best_model.keras
    python -m src.noise_eval --model results/checkpoints/no_aug/best_model.keras --seed 42
"""
from __future__ import annotations
import argparse
import csv
import json
import logging
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import yaml
import tensorflow as tf
from src.features import extract_mfcc
from src.dataset import load_splits

# Make stdout UTF-8 so Cyrillic class names print on Windows (cp1252 default).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("noise_eval")

# Reference signal power for silent/near-silent clips. ~-30 dBFS RMS.
# Without this, SNR is mathematically undefined for digital silence,
# so we use a fixed reference so the absolute noise level stays consistent.
SILENT_REF_POWER = 1e-3


def add_gaussian_noise(
    audio: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add Gaussian noise to achieve target SNR. Silent clips use fixed reference power."""
    if rng is None:
        rng = np.random.default_rng()
    signal_power = float(np.mean(audio.astype(np.float64) ** 2))
    if signal_power < 1e-8:
        signal_power = SILENT_REF_POWER
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.standard_normal(len(audio)).astype(np.float32) * float(np.sqrt(noise_power))
    return (audio + noise).clip(-1.0, 1.0)


def measure_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """Measure actual SNR of noisy relative to clean in dB."""
    sig_pow = float(np.mean(clean.astype(np.float64) ** 2))
    noise = noisy.astype(np.float64) - clean.astype(np.float64)
    noise_pow = float(np.mean(noise ** 2))
    if noise_pow < 1e-12:
        return float("inf")
    return 10.0 * np.log10(sig_pow / noise_pow)


def eval_noise_robustness(
    model: tf.keras.Model,
    test_samples: list[tuple[Path, int]],
    snr_levels: list[float],
    cfg: dict,
    cleaned_dir: Path,
    seed: int = 42,
) -> tuple[dict, dict, dict]:
    """Evaluate at each SNR level and clean. Returns (accuracies, pred_class_counts, n_seen).

    accuracies: {snr: float}
    pred_class_counts: {snr: {class_idx: count}} — distribution of model predictions
    n_seen: {snr: int} — actual sample count per level (skips missing WAVs)

    Loads each WAV once and applies all noise levels to it (avoids 6x disk re-reads).
    """
    cache_dir = Path(cfg["cache_dir"])
    corpus_root = cfg["corpus_root"]
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", corpus_root))
    n_classes = len(cfg["classes"])
    rng = np.random.default_rng(seed)

    def npy_to_wav(npy_path: Path) -> Path:
        rel = npy_path.relative_to(cache_dir)
        cls_name = rel.parent.name
        wav_name = rel.stem + ".wav"
        cleaned_path = cleaned_dir / cls_name / wav_name
        if cleaned_path.exists():
            return cleaned_path
        return raw_dir / cls_name / wav_name  # fallback for _silence, _unknown_

    all_levels: list[float | str] = list(snr_levels) + ["clean"]
    y_true_per_level: dict = {snr: [] for snr in all_levels}
    y_pred_per_level: dict = {snr: [] for snr in all_levels}

    skipped = 0
    for i, (npy_path, label) in enumerate(test_samples):
        wav_path = npy_to_wav(npy_path)
        if not wav_path.exists():
            skipped += 1
            continue
        audio, _ = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        for snr in all_levels:
            if snr == "clean":
                audio_in = audio
            else:
                audio_in = add_gaussian_noise(audio, float(snr), rng=rng)
            feat = extract_mfcc(audio_in, cfg)
            feat_batch = feat[np.newaxis, :, :, np.newaxis]
            probs = model(tf.constant(feat_batch), training=False).numpy()
            y_pred_per_level[snr].append(int(probs.argmax()))
            y_true_per_level[snr].append(int(label))

        if (i + 1) % 100 == 0:
            log.info(f"Processed {i + 1}/{len(test_samples)} samples")

    if skipped:
        log.warning(f"Skipped {skipped} samples with missing WAVs")

    accuracies: dict = {}
    pred_distributions: dict = {}
    n_seen: dict = {}
    for snr in all_levels:
        y_true = np.array(y_true_per_level[snr])
        y_pred = np.array(y_pred_per_level[snr])
        acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
        accuracies[snr] = acc
        # predicted-class distribution: which classes does the model output?
        counts = np.bincount(y_pred, minlength=n_classes)
        pred_distributions[snr] = {int(k): int(v) for k, v in enumerate(counts)}
        n_seen[snr] = int(len(y_true))
        top_class = int(np.argmax(counts))
        top_share = counts[top_class] / max(1, counts.sum())
        log.info(
            f"SNR={str(snr):>6}: acc={acc:.4f}  n={len(y_true)}  "
            f"top_pred=class[{top_class}] ({top_share:.1%} of predictions)"
        )

    return accuracies, pred_distributions, n_seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for noise generation")
    args = parser.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))

    root = cfg["corpus_root"]
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cleaned_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = cfg["classes"]
    results_dir = Path(cfg["results_dir"])
    snr_levels = cfg["noise_eval"]["snr_levels_db"]

    _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)
    model = tf.keras.models.load_model(args.model)
    accuracies, pred_distributions, n_seen = eval_noise_robustness(
        model, test_s, snr_levels, cfg, cleaned_dir, seed=args.seed,
    )

    run_name = Path(args.model).parent.name

    # CSV: backwards-compatible flat table (run, snr_db, accuracy)
    csv_path = results_dir / "tables" / f"noise_eval_{run_name}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "snr_db", "accuracy", "n_samples", "seed"])
        for snr, acc in accuracies.items():
            writer.writerow([run_name, snr, f"{acc:.6f}", n_seen[snr], args.seed])

    # JSON: full per-SNR predicted-class distribution + accuracies
    json_path = results_dir / "tables" / f"noise_eval_{run_name}.json"
    json_payload = {
        "run": run_name,
        "seed": args.seed,
        "classes": classes,
        "accuracies": {str(k): v for k, v in accuracies.items()},
        "n_samples": {str(k): v for k, v in n_seen.items()},
        "pred_distributions": {
            str(snr): {classes[k]: v for k, v in dist.items() if v > 0}
            for snr, dist in pred_distributions.items()
        },
    }
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nNoise eval — {run_name} (seed={args.seed}):")
    for snr, acc in accuracies.items():
        dist = pred_distributions[snr]
        top_k = int(max(dist, key=dist.get))
        top_share = dist[top_k] / max(1, sum(dist.values()))
        print(f"  SNR={str(snr):>6}: acc={acc:.4f}  top_pred={classes[top_k]!r} ({top_share:.1%})")
    print(f"\nSaved CSV  -> {csv_path}")
    print(f"Saved JSON -> {json_path}")
