"""Diagnose the collapse under additive noise: whole-clip noise vs speech-region noise.

Keyword clips are the aligned word centred in one second of digital silence.
`noise_eval.py` adds Gaussian noise to the whole clip, so the silent padding is
filled with noise too, which makes the clip resemble the `_silence` class.
This script evaluates each model under two conditions at every SNR level:

  whole_clip    — exactly what noise_eval.py does (same seed, same noise draws)
  speech_region — the same noise, but only inside the non-silent region; the
                  padding stays digitally silent

and also reports how much of each clip is speech, the effective SNR over the
speech region (the nominal SNR is defined over the whole clip, padding included)
and the fraction of samples clipped at ±1.0.

Usage:
    python -m src.noise_padding_diag                      # all six checkpoints
    python -m src.noise_padding_diag --models results/checkpoints/with_aug/best_model.keras --limit 50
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
import tensorflow as tf
import yaml

from src.dataset import load_splits
from src.features import extract_mfcc
from src.noise_eval import SILENT_REF_POWER, add_gaussian_noise

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("noise_padding_diag")

DEFAULT_RUNS = ["with_aug", "no_aug", "with_aug_s43", "no_aug_s43", "with_aug_s44", "no_aug_s44"]


def speech_region_mask(
    audio: np.ndarray,
    win: int = 400,
    hop: int = 160,
    rel_thresh: float = 0.05,
    abs_floor: float = 1e-4,
) -> np.ndarray:
    """Boolean mask of the non-silent region: frames whose RMS exceeds
    max(abs_floor, rel_thresh * loudest frame RMS). Digital silence gives an
    all-True mask so that such clips fall back to the whole-clip condition."""
    audio = np.asarray(audio, dtype=np.float32)
    n = len(audio)
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return mask
    if n <= win:
        starts = [0]
    else:
        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)
    rms = np.array([np.sqrt(np.mean(audio[s:s + win].astype(np.float64) ** 2)) for s in starts])
    thr = max(abs_floor, rel_thresh * float(rms.max()))
    for s, r in zip(starts, rms):
        if r > thr:
            mask[s:s + win] = True
    if not mask.any():
        mask[:] = True
    return mask


def add_noise_in_region(
    audio: np.ndarray, snr_db: float, mask: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Gaussian noise at `snr_db` relative to the power of `audio[mask]`, added
    only where `mask` is True. Draws len(audio) normals so that a generator seeded
    like the one in noise_eval.add_gaussian_noise produces the same noise vector."""
    audio = np.asarray(audio, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    region = audio[mask].astype(np.float64)
    signal_power = float(np.mean(region ** 2)) if region.size else 0.0
    if signal_power < 1e-8:
        signal_power = SILENT_REF_POWER
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.standard_normal(len(audio)).astype(np.float32) * float(np.sqrt(noise_power))
    return (audio + noise * mask.astype(np.float32)).clip(-1.0, 1.0)


def region_power_offset_db(audio: np.ndarray, mask: np.ndarray) -> float:
    """10·log10(P_region / P_whole): how much higher the SNR over the speech
    region is than the nominal whole-clip SNR."""
    a = np.asarray(audio, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    p_whole = float(np.mean(a ** 2))
    p_region = float(np.mean(a[m] ** 2)) if m.any() else p_whole
    if p_whole <= 0.0 or p_region <= 0.0:
        return 0.0
    return float(10.0 * np.log10(p_region / p_whole))


def _resolve_wav(npy_path: Path, cache_dir: Path, cleaned_dir: Path, raw_dir: Path) -> Path:
    rel = npy_path.relative_to(cache_dir)
    wav_name = rel.stem + ".wav"
    cleaned = cleaned_dir / rel.parent.name / wav_name
    return cleaned if cleaned.exists() else raw_dir / rel.parent.name / wav_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=None,
                        help="Checkpoint paths (default: the six results/checkpoints/*/best_model.keras)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N test clips (smoke test)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out-prefix", default=None,
                        help="Output path prefix (default: <results_dir>/tables/noise_padding_diag)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    root = cfg["corpus_root"]
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cleaned_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    results_dir = Path(cfg["results_dir"])
    classes: list[str] = cfg["classes"]
    sil_idx = classes.index("_silence")
    snr_levels = [float(s) for s in cfg["noise_eval"]["snr_levels_db"]]
    clip_samples = int(cfg["audio"]["clip_samples"])

    model_paths = args.models or [
        str(p) for r in DEFAULT_RUNS
        for p in [results_dir / "checkpoints" / r / "best_model.keras"] if p.exists()
    ]
    if not model_paths:
        raise SystemExit("No checkpoints found")

    _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)
    if args.limit:
        test_s = test_s[: args.limit]
    n = len(test_s)
    n_frames, n_feat = cfg["mfcc"]["n_frames"], cfg["mfcc"]["n_features"]

    conditions: list[tuple[str, float | None]] = [("clean", None)]
    for snr in snr_levels:
        conditions += [("whole_clip", snr), ("speech_region", snr)]
    feats = {c: np.empty((n, n_frames, n_feat), dtype=np.float32) for c in conditions}
    y_true = np.empty(n, dtype=np.int64)
    speech_fraction = np.empty(n)
    region_offset_db = np.empty(n)
    clipped = {snr: np.empty(n) for snr in snr_levels}
    n_fallback = 0

    rng_whole = np.random.default_rng(args.seed)
    rng_region = np.random.default_rng(args.seed)
    log.info(f"Extracting features for {n} clips × {len(conditions)} conditions...")
    for i, (npy_path, label) in enumerate(test_s):
        audio, _ = sf.read(_resolve_wav(npy_path, cache_dir, cleaned_dir, raw_dir),
                           dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) < clip_samples:
            audio = np.pad(audio, (0, clip_samples - len(audio)))
        audio = audio[:clip_samples].astype(np.float32)

        mask = speech_region_mask(audio)
        if mask.all():
            n_fallback += 1
        speech_fraction[i] = float(mask.mean())
        region_offset_db[i] = region_power_offset_db(audio, mask)
        y_true[i] = label
        feats[("clean", None)][i] = extract_mfcc(audio, cfg)
        for snr in snr_levels:
            noisy_whole = add_gaussian_noise(audio, snr, rng=rng_whole)
            noisy_region = add_noise_in_region(audio, snr, mask, rng_region)
            clipped[snr][i] = float(np.mean(np.abs(noisy_whole) >= 1.0))
            feats[("whole_clip", snr)][i] = extract_mfcc(noisy_whole, cfg)
            feats[("speech_region", snr)][i] = extract_mfcc(noisy_region, cfg)
        if (i + 1) % 200 == 0:
            log.info(f"  {i + 1}/{n} clips")

    keyword_mask = ~np.isin(y_true, [sil_idx, classes.index("_unknown_")])
    rows: list[dict] = []
    consistency: dict[str, dict] = {}
    for model_path in model_paths:
        run = Path(model_path).parent.name
        log.info(f"Scoring {run}...")
        model = tf.keras.models.load_model(model_path)
        acc_whole: dict[str, float] = {}
        for cond, snr in conditions:
            probs = model.predict(feats[(cond, snr)][..., None], batch_size=args.batch_size, verbose=0)
            pred = probs.argmax(axis=-1)
            acc = float((pred == y_true).mean())
            row = {
                "model": run,
                "condition": cond,
                "snr_db": "" if snr is None else int(snr),
                "n": n,
                "accuracy": acc,
                "keyword_accuracy": float((pred[keyword_mask] == y_true[keyword_mask]).mean()),
                "pred_silence_share": float((pred == sil_idx).mean()),
                "mean_speech_fraction": float(speech_fraction.mean()),
                "mean_effective_region_snr_db": "" if snr is None else float(snr + region_offset_db.mean()),
                "clipped_sample_fraction": "" if (snr is None or cond != "whole_clip") else float(clipped[snr].mean()),
            }
            rows.append(row)
            if cond == "whole_clip":
                acc_whole[str(int(snr))] = acc
            elif cond == "clean":
                acc_whole["clean"] = acc
        ref_path = results_dir / "tables" / f"noise_eval_{run}.json"
        if ref_path.exists() and not args.limit:
            ref = json.loads(ref_path.read_text(encoding="utf-8"))["accuracies"]
            diffs = {k: abs(acc_whole[k] - float(ref[k])) for k in acc_whole if k in ref}
            consistency[run] = {"max_abs_diff_vs_noise_eval": max(diffs.values()), "per_level": diffs}

    prefix = Path(args.out_prefix) if args.out_prefix else results_dir / "tables" / "noise_padding_diag"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(prefix.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "seed": args.seed,
        "n_clips": n,
        "snr_levels_db": snr_levels,
        "mask": {"win": 400, "hop": 160, "rel_thresh": 0.05, "abs_floor": 1e-4,
                 "n_clips_all_true_fallback": int(n_fallback)},
        "mean_speech_fraction": float(speech_fraction.mean()),
        "median_speech_fraction": float(np.median(speech_fraction)),
        "mean_region_power_offset_db": float(region_offset_db.mean()),
        "rows": rows,
        "consistency_vs_noise_eval": consistency,
    }
    prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Written: {prefix.with_suffix('.csv')} and .json")
    for row in rows:
        if row["condition"] != "clean" and row["snr_db"] == 20:
            log.info(f"{row['model']:14s} {row['condition']:14s} 20 dB acc={row['accuracy']:.4f} "
                     f"silence_share={row['pred_silence_share']:.3f}")


if __name__ == "__main__":
    main()
