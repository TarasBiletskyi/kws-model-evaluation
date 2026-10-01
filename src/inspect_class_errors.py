"""Extract misclassified test clips for any class — for manual listening.

Generalised version of inspect_silence_errors.py. Loads a trained model,
runs predictions on all test clips of the requested class, identifies
misclassifications, copies the source WAVs to
results/misclassified_<class>/pred_<predicted_class>/<orig_name>.wav,
and writes a top-3 prediction summary to REPORT.csv.

Usage:
    python -m src.inspect_class_errors --model results/checkpoints/with_aug/best_model.keras --class ось
    python -m src.inspect_class_errors --model results/checkpoints/no_aug/best_model.keras --class _silence
"""
from __future__ import annotations
import argparse
import csv
import logging
import shutil
import sys
from pathlib import Path
import numpy as np
import yaml
import tensorflow as tf
from src.dataset import load_splits
from src.features import load_cached

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("inspect")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--class", dest="cls", required=True,
                        help="Class label to inspect (e.g. 'ось', '_silence')")
    parser.add_argument("--out", default=None,
                        help="Output dir (default: results/misclassified_<class>)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    root = cfg["corpus_root"]
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cleaned_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = cfg["classes"]
    if args.cls not in classes:
        print(f"ERROR: class {args.cls!r} not in config classes: {classes}")
        sys.exit(1)
    target_idx = classes.index(args.cls)

    out_dir = Path(args.out) if args.out else Path(f"results/misclassified_{args.cls}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)
    target_test = [(p, l) for p, l in test_s if l == target_idx]
    log.info(f"Found {len(target_test)} test clips for class {args.cls!r}")

    model = tf.keras.models.load_model(args.model)

    def npy_to_wav(npy_path: Path) -> Path:
        rel = npy_path.relative_to(cache_dir)
        cls_name = rel.parent.name
        wav_name = rel.stem + ".wav"
        cleaned_path = cleaned_dir / cls_name / wav_name
        if cleaned_path.exists():
            return cleaned_path
        return raw_dir / cls_name / wav_name

    misclassified = []
    for npy_path, label in target_test:
        feat = load_cached(npy_path)
        x = feat[np.newaxis, :, :, np.newaxis].astype(np.float32)
        probs = model(tf.constant(x), training=False).numpy()[0]
        pred = int(probs.argmax())
        if pred == target_idx:
            continue
        wav_path = npy_to_wav(npy_path)
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [(classes[i], float(probs[i])) for i in top3_idx]
        target_conf = float(probs[target_idx])
        misclassified.append({
            "wav_path": wav_path,
            "npy_path": npy_path,
            "pred_class": classes[pred],
            "pred_conf": float(probs[pred]),
            "target_conf": target_conf,
            "top3": top3,
        })

    log.info(
        f"Misclassified: {len(misclassified)}/{len(target_test)} "
        f"({100*len(misclassified)/max(1, len(target_test)):.1f}%)"
    )

    if not misclassified:
        print(f"No misclassifications for class {args.cls!r} — done.")
        sys.exit(0)

    report_rows = []
    for i, m in enumerate(misclassified):
        pred_dir = out_dir / f"pred_{m['pred_class']}"
        pred_dir.mkdir(exist_ok=True)
        dst = pred_dir / m["wav_path"].name
        if m["wav_path"].exists():
            shutil.copy2(m["wav_path"], dst)
        else:
            log.warning(f"WAV missing: {m['wav_path']}")
        report_rows.append({
            "idx": i + 1,
            "filename": m["wav_path"].name,
            "predicted_class": m["pred_class"],
            "pred_confidence": f"{m['pred_conf']:.4f}",
            f"{args.cls}_confidence": f"{m['target_conf']:.4f}",
            "top1": f"{m['top3'][0][0]} ({m['top3'][0][1]:.3f})",
            "top2": f"{m['top3'][1][0]} ({m['top3'][1][1]:.3f})",
            "top3": f"{m['top3'][2][0]} ({m['top3'][2][1]:.3f})",
            "wav_src": str(m["wav_path"]),
        })

    report_path = out_dir / "REPORT.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"\nMisclassified {args.cls!r} clips ({len(misclassified)}):\n")
    for r in report_rows:
        print(f"  {r['idx']:2}. {r['filename']}")
        print(f"      predicted: {r['predicted_class']} ({r['pred_confidence']}), "
              f"{args.cls}: {r[f'{args.cls}_confidence']}")
        print(f"      top3: {r['top1']} | {r['top2']} | {r['top3']}")
    print(f"\nClips copied to: {out_dir.resolve()}")
    print(f"Report:          {report_path.resolve()}")
