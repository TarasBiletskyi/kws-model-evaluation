"""Generate figures and paper tables.

Usage:
    python src/plots.py
"""
from __future__ import annotations
import csv
import json
import logging
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

# Make stdout UTF-8 so Cyrillic class names print on Windows (cp1252 default).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("plots")


def plot_snr_curve(
    results_aug: dict,
    results_no_aug: dict,
    output_path: Path,
) -> None:
    """Figure 1: accuracy vs SNR for with/without augmentation."""
    snr_levels = [0, 5, 10, 15, 20]

    def get_accs(res):
        return [res.get(float(s), res.get(s, 0.0)) for s in snr_levels]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(snr_levels, get_accs(results_aug), "b-o", label="With augmentation", linewidth=2)
    ax.plot(snr_levels, get_accs(results_no_aug), "r--s", label="No augmentation", linewidth=2)

    for label, res, color in [("aug", results_aug, "blue"), ("no aug", results_no_aug, "red")]:
        clean_acc = res.get("clean", None)
        if clean_acc is not None:
            ax.axhline(clean_acc, color=color, linestyle=":", alpha=0.5,
                       label=f"Clean ({label}): {clean_acc:.3f}")

    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("DS-CNN Noise Robustness — Ukrainian KWS", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xticks(snr_levels)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    log.info(f"Saved: {output_path}")
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], classes: list[str], output_path: Path) -> None:
    """Normalized confusion matrix heatmap."""
    cm_arr = np.array(cm, dtype=float)
    cm_norm = cm_arr / (cm_arr.sum(axis=1, keepdims=True) + 1e-8)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=classes, yticklabels=classes, ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Normalized Confusion Matrix — DS-CNN (Ukrainian KWS)", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    log.info(f"Saved: {output_path}")
    plt.close(fig)


def load_noise_csv(path: Path) -> dict:
    results = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            snr = row["snr_db"]
            try:
                snr = float(snr)
            except ValueError:
                pass
            results[snr] = float(row["accuracy"])
    return results


if __name__ == "__main__":
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    classes = cfg["classes"]
    results_dir = Path(cfg["results_dir"])

    noise_aug = load_noise_csv(results_dir / "tables" / "noise_eval_with_aug.csv")
    noise_no = load_noise_csv(results_dir / "tables" / "noise_eval_no_aug.csv")

    plot_snr_curve(noise_aug, noise_no, results_dir / "figures" / "snr_curve.png")
    plot_snr_curve(noise_aug, noise_no, results_dir / "figures" / "snr_curve.pdf")

    eval_path = results_dir / "tables" / "eval_clean_with_aug.json"
    if eval_path.exists():
        d = json.loads(eval_path.read_text(encoding="utf-8"))
        plot_confusion_matrix(d["confusion_matrix"], classes,
                              results_dir / "figures" / "confusion_matrix.png")

    print("\n=== Table 1: Model Metrics ===")
    print(f"{'Model':<25} {'Acc':>8} {'F1':>8} {'FAR':>8} {'FRR':>8} {'File KB':>9}")
    print("-" * 65)
    for run in ["with_aug", "no_aug"]:
        ef = results_dir / "tables" / f"eval_clean_{run}.json"
        qf = results_dir / "tables" / f"quantization_{run}.json"
        q = json.loads(qf.read_text(encoding="utf-8")) if qf.exists() else None
        if ef.exists():
            e = json.loads(ef.read_text(encoding="utf-8"))
            fp32_size = f"{q['fp32']['file_kb']:.1f}" if q and "file_kb" in q.get("fp32", {}) else "---"
            print(f"fp32 ({run:<8})        {e['accuracy']:>8.4f} {e['macro_f1']:>8.4f} "
                  f"{e['far_mean']:>8.4f} {e['frr_mean']:>8.4f} {fp32_size:>9}")
        if q:
            print(f"int8 ({run:<8})        {q['int8']['accuracy']:>8.4f} {q['int8']['macro_f1']:>8.4f} "
                  f"{'N/A':>8} {'N/A':>8} {q['int8']['size_kb']:>9.1f}")

    print("\n=== Table 2: Accuracy vs SNR ===")
    print(f"{'SNR (dB)':<12} {'w/ aug':>10} {'no aug':>10}")
    print("-" * 34)
    for snr in [0, 5, 10, 15, 20, "clean"]:
        key = float(snr) if snr != "clean" else "clean"
        a = noise_aug.get(key, "N/A")
        b = noise_no.get(key, "N/A")
        fa = f"{a:.4f}" if isinstance(a, float) else a
        fb = f"{b:.4f}" if isinstance(b, float) else b
        print(f"{str(snr):<12} {fa:>10} {fb:>10}")
