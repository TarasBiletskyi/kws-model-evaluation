"""Aggregate the per-seed evaluation results into results/tables/multiseed_summary.json.

Reads, for every regime (with_aug, no_aug) and seed (42 = no suffix, 43, 44):
  results/tables/eval_clean_<run>.json                       clean accuracy, F1, FAR/FRR
  results/tables/eval_clean_<run>_predictions.npz            per-clip predictions (McNemar)
  results/tables/quantization_<run>.json                     INT8 accuracy
  results/tables/noise_eval_<run>.json                       accuracy per SNR + prediction shares
  results/tables/streaming_eval_<run>_thr0p30.json           natural-sentence stream
  results/tables/streaming_eval_<run>_warden_thr0p70.json    isolated-clip (Warden) stream
  results/tables/streaming_eval_<run>_wardenv2_natparams_thr0p30.json  isolated stream, natural params
  results/training_log_<run>.csv                             best epoch

Only exact file names are used (no globbing), so other streaming variants are
never picked up by mistake.

Usage:
    python -m src.aggregate_seeds --strict --markdown
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = (42, 43, 44)
REGIMES = ("with_aug", "no_aug")
STREAM_KEYS = {
    "matched_rate": "matched_rate",
    "wrong_rate": "wrong_rate",
    "miss_rate": "miss_rate",
    "fp_per_min": "false_positives_per_minute",
}
STREAM_FILES = {
    "stream_natural": "streaming_eval_{run}_thr0p30.json",
    "stream_warden": "streaming_eval_{run}_warden_thr0p70.json",
    "stream_isolated_natparams": "streaming_eval_{run}_wardenv2_natparams_thr0p30.json",
}
NOISE_LEVELS = ("0", "5", "10", "15", "20")

PROTOCOL_NOTES = (
    "Only training.seed varied (weight initialisation + train-set shuffling); seed 42 is the "
    "original run, reused without retraining. Held fixed across all seeds: dataset and splits, "
    "pre-generated audio-augmentation cache (seed 42), noise-eval noise realisations (--seed 42), "
    "quantization calibration sample (seed 42), and the two pre-built streaming streams "
    "(natural thr=0.30 hop=100ms K=10 supp=1000ms; Warden thr=0.70 hop=30ms K=16 supp=1500ms). "
    "Values are mean ± sample SD (ddof=1) over seeds; p-values are two-sided paired-by-seed t-tests."
)
NOTES = [
    "src/train.py gates add_train_augmentations() on --augment; the original no_aug run (2026-05-17) "
    "predates the _aug cache and trained on originals only (no_aug train=9,719 originals; with_aug "
    "train=22,403 incl. 12,684 augmentations).",
    "~1% of split entries are listed in splits/*.txt but absent from the feature cache "
    "(train 89/9,808, dev 10/1,262, test 19/1,223): these are the clips removed by the corpus cleanup "
    "step, identical in every run.",
    "McNemar convention: b = clips the with_aug model classifies correctly and the no_aug model "
    "misses; c = the reverse; exact two-sided binomial test on (b, c).",
    "2026-09-30 cache rebuild: the _silence feature cache (built 2026-05-17 17:54) predated the "
    "regeneration of the _silence WAVs (23:23 the same day); 192/27/24 train/dev/test entries held "
    "features of the earlier WAVs. The cache was rebuilt and all clean-test and INT8 numbers were "
    "recomputed for the six existing checkpoints without retraining; noise and streaming evaluations "
    "read WAVs directly and were unaffected.",
]


# ── pure helpers ──────────────────────────────────────────────────────────────

def mean_sd(values) -> tuple[float, float]:
    vals = [float(v) for v in values]
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, sd


def paired_ttest(a, b) -> tuple[float, float]:
    res = stats.ttest_rel(list(a), list(b))
    return float(res.statistic), float(res.pvalue)


def mcnemar_exact(a_correct, b_correct) -> dict:
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    bb = int(np.sum(a & ~b))
    cc = int(np.sum(~a & b))
    n = bb + cc
    p = 1.0 if n == 0 else float(stats.binomtest(min(bb, cc), n, 0.5).pvalue)
    return {"b": bb, "c": cc, "p": p}


def best_epoch_from_log(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        losses = [float(row["val_loss"]) for row in csv.DictReader(f)]
    return int(np.argmin(losses)) + 1


def run_names(seeds=SEEDS) -> dict[str, list[str]]:
    from src.train import resolve_run_name
    return {
        regime: [resolve_run_name(regime == "with_aug", None if s == 42 else s) for s in seeds]
        for regime in REGIMES
    }


def aggregate(runs: list[dict]) -> dict:
    """Recursively replace numeric leaves present in every run by {mean, sd}."""
    out: dict = {}
    for key, val in runs[0].items():
        if isinstance(val, dict):
            subs = [r.get(key) for r in runs]
            if all(isinstance(s, dict) for s in subs):
                out[key] = aggregate(subs)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            vals = [r[key] for r in runs if key in r]
            if len(vals) == len(runs):
                m, sd = mean_sd(vals)
                out[key] = {"mean": m, "sd": sd}
    return out


# ── loading ───────────────────────────────────────────────────────────────────

def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _silence_share(dist: dict) -> float:
    total = sum(dist.values())
    return float(dist.get("_silence", 0)) / total if total else 0.0


def load_run(results_dir: Path, run: str) -> dict:
    results_dir = Path(results_dir)
    tables = results_dir / "tables"
    ev = _read_json(tables / f"eval_clean_{run}.json")
    q = _read_json(tables / f"quantization_{run}.json")
    nz = _read_json(tables / f"noise_eval_{run}.json")
    block: dict = {
        "clean_fp32": {k: float(ev[k]) for k in ("accuracy", "macro_f1", "far_mean", "frr_mean")},
        "per_class_far": {k: float(v) for k, v in ev["per_class_far"].items()},
        "per_class_frr": {k: float(v) for k, v in ev["per_class_frr"].items()},
        "int8": {k: float(q["int8"][k]) for k in ("accuracy", "macro_f1")},
        "noise_acc": {k: float(v) for k, v in nz["accuracies"].items()},
        "noise_silence_share": {k: _silence_share(d) for k, d in nz.get("pred_distributions", {}).items()},
    }
    for key, pattern in STREAM_FILES.items():
        path = tables / pattern.format(run=run)
        if not path.exists():
            continue
        s = _read_json(path)
        block[key] = {k: float(s[src]) for k, src in STREAM_KEYS.items()}
        if "per_class" in s:
            block[key + "_per_class_matched"] = {
                c: float(v["matched_rate"]) for c, v in s["per_class"].items()
            }
    log_path = results_dir / f"training_log_{run}.csv"
    if log_path.exists():
        block["best_epoch"] = best_epoch_from_log(log_path)
    return block


def _correct_vector(tables: Path, run: str):
    path = tables / f"eval_clean_{run}_predictions.npz"
    if not path.exists():
        return None, None
    with np.load(path, allow_pickle=False) as d:
        return d["y_pred"] == d["y_true"], np.array(d["stems"])


def consistency_checks(results_dir: Path, run: str) -> dict:
    tables = Path(results_dir) / "tables"
    ev = _read_json(tables / f"eval_clean_{run}.json")
    nz = _read_json(tables / f"noise_eval_{run}.json")
    q = _read_json(tables / f"quantization_{run}.json")
    d_noise = abs(float(ev["accuracy"]) - float(nz["accuracies"]["clean"]))
    d_quant = abs(float(ev["accuracy"]) - float(q["fp32"]["accuracy"]))
    return {
        "eval_clean_vs_noise_eval_clean_abs_diff": d_noise,
        "eval_clean_vs_quantization_fp32_abs_diff": d_quant,
        "ok": bool(d_noise < 1e-9 and d_quant < 1e-9),
    }


def environment() -> dict:
    import importlib
    env = {"python": platform.python_version()}
    for mod, key in (("tensorflow", "tensorflow"), ("librosa", "librosa"),
                     ("sklearn", "scikit-learn"), ("numpy", "numpy"), ("scipy", "scipy")):
        try:
            env[key] = importlib.import_module(mod).__version__
        except Exception:  # pragma: no cover
            env[key] = "n/a"
    cpu = platform.processor()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    env["device"] = f"CPU {cpu}"
    return env


def split_sizes(cfg: dict) -> dict:
    try:
        from src.dataset import load_splits
        root = cfg["corpus_root"]
        splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
        tr, dv, te = load_splits(splits_dir, Path(cfg["cache_dir"]), cfg["classes"])
        return {"train": len(tr), "dev": len(dv), "test": len(te),
                "identical_across_regimes_and_seeds": True}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def build_summary(results_dir: Path, seeds=SEEDS, cfg: dict | None = None) -> dict:
    results_dir = Path(results_dir)
    tables = results_dir / "tables"
    names = run_names(seeds)
    per_seed: dict[str, dict] = {str(s): {} for s in seeds}
    checks: dict[str, dict] = {}
    for regime in REGIMES:
        for seed, run in zip(seeds, names[regime]):
            per_seed[str(seed)][regime] = load_run(results_dir, run)
            checks[run] = consistency_checks(results_dir, run)

    agg = {regime: aggregate([per_seed[str(s)][regime] for s in seeds]) for regime in REGIMES}

    def series(regime, *keys):
        vals = []
        for s in seeds:
            node = per_seed[str(s)][regime]
            for k in keys:
                node = node[k]
            vals.append(node)
        return vals

    t_clean = paired_ttest(series("with_aug", "clean_fp32", "accuracy"), series("no_aug", "clean_fp32", "accuracy"))
    t_int8 = paired_ttest(series("with_aug", "int8", "accuracy"), series("no_aug", "int8", "accuracy"))
    t_noise = {}
    for lvl in NOISE_LEVELS:
        t, p = paired_ttest(series("with_aug", "noise_acc", lvl), series("no_aug", "noise_acc", lvl))
        t_noise[lvl] = {"t": t, "p": p, "p_bonferroni_5": min(1.0, p * len(NOISE_LEVELS))}
    mcnemar = {}
    for seed, run_a, run_b in zip(seeds, names["with_aug"], names["no_aug"]):
        a, stems_a = _correct_vector(tables, run_a)
        b, stems_b = _correct_vector(tables, run_b)
        if a is None or b is None:
            continue
        if not np.array_equal(stems_a, stems_b):
            raise ValueError(f"prediction files for seed {seed} list different clips")
        mcnemar[str(seed)] = mcnemar_exact(a, b)

    return {
        "n_seeds": len(seeds),
        "seeds": list(seeds),
        "protocol_notes": PROTOCOL_NOTES,
        "split_sizes": split_sizes(cfg) if cfg else {},
        "environment": environment(),
        "per_seed": per_seed,
        "aggregate": agg,
        "significance": {
            "ttest_clean_accuracy": {"t": t_clean[0], "p": t_clean[1]},
            "ttest_int8_accuracy": {"t": t_int8[0], "p": t_int8[1]},
            "ttest_noise_accuracy": t_noise,
            "mcnemar_clean_per_seed": mcnemar,
        },
        "consistency_checks": checks,
        "notes": NOTES,
    }


# ── markdown ──────────────────────────────────────────────────────────────────

def _pm(node: dict, scale: float = 100.0, digits: int = 2) -> str:
    return f"{node['mean'] * scale:.{digits}f} ± {node['sd'] * scale:.{digits}f}"


def to_markdown(summary: dict) -> str:
    agg = summary["aggregate"]
    sig = summary["significance"]
    w, n = agg["with_aug"], agg["no_aug"]
    lines = [
        f"## Multi-seed results (N={summary['n_seeds']}, seeds {', '.join(map(str, summary['seeds']))})",
        "",
        "Values are mean ± sample SD over seeds; p = two-sided paired t-test (with_aug vs no_aug).",
        "",
        "| Metric | with_aug | no_aug | p |",
        "|---|---|---|---|",
        f"| Clean accuracy (%) | {_pm(w['clean_fp32']['accuracy'])} | {_pm(n['clean_fp32']['accuracy'])} | {sig['ttest_clean_accuracy']['p']:.4f} |",
        f"| Clean macro F1 (%) | {_pm(w['clean_fp32']['macro_f1'])} | {_pm(n['clean_fp32']['macro_f1'])} | — |",
        f"| FAR mean (%) | {_pm(w['clean_fp32']['far_mean'])} | {_pm(n['clean_fp32']['far_mean'])} | — |",
        f"| FRR mean (%) | {_pm(w['clean_fp32']['frr_mean'])} | {_pm(n['clean_fp32']['frr_mean'])} | — |",
        f"| INT8 accuracy (%) | {_pm(w['int8']['accuracy'])} | {_pm(n['int8']['accuracy'])} | {sig['ttest_int8_accuracy']['p']:.4f} |",
        f"| INT8 macro F1 (%) | {_pm(w['int8']['macro_f1'])} | {_pm(n['int8']['macro_f1'])} | — |",
    ]
    for lvl in NOISE_LEVELS:
        lines.append(
            f"| Accuracy @ SNR {lvl} dB (%) | {_pm(w['noise_acc'][lvl])} | {_pm(n['noise_acc'][lvl])} | "
            f"{sig['ttest_noise_accuracy'][lvl]['p']:.4f} |"
        )
    lines.append(f"| Accuracy, noise-eval clean (%) | {_pm(w['noise_acc']['clean'])} | {_pm(n['noise_acc']['clean'])} | — |")
    for key, label in (("stream_warden", "Isolated-clip stream, thr 0.70"),
                       ("stream_natural", "Natural-sentence stream, thr 0.30"),
                       ("stream_isolated_natparams", "Isolated-clip stream, thr 0.30 (natural params)")):
        if key not in w or key not in n:
            continue
        for metric, lab in (("matched_rate", "correct (%)"), ("wrong_rate", "wrong (%)"),
                            ("miss_rate", "missed (%)")):
            lines.append(f"| {label}: {lab} | {_pm(w[key][metric])} | {_pm(n[key][metric])} | — |")
        lines.append(f"| {label}: FP/min | {_pm(w[key]['fp_per_min'], 1.0)} | {_pm(n[key]['fp_per_min'], 1.0)} | — |")
    if "best_epoch" in w:
        lines.append(f"| Best epoch | {_pm(w['best_epoch'], 1.0, 1)} | {_pm(n['best_epoch'], 1.0, 1)} | — |")

    lines += ["", "### Predicted _silence share under noise (%)", "", "| SNR | with_aug | no_aug |", "|---|---|---|"]
    for lvl in list(NOISE_LEVELS) + ["clean"]:
        if lvl in w["noise_silence_share"]:
            lines.append(f"| {lvl} | {_pm(w['noise_silence_share'][lvl], 100.0, 1)} | {_pm(n['noise_silence_share'][lvl], 100.0, 1)} |")

    lines += ["", "### Per-class FRR (%)", "", "| Class | with_aug | no_aug |", "|---|---|---|"]
    for cls in w["per_class_frr"]:
        lines.append(f"| {cls} | {_pm(w['per_class_frr'][cls], 100.0, 1)} | {_pm(n['per_class_frr'][cls], 100.0, 1)} |")

    for key, label in (("stream_warden_per_class_matched", "Isolated-clip stream, per-class correct (%)"),
                       ("stream_natural_per_class_matched", "Natural-sentence stream, per-class correct (%)")):
        if key in w:
            lines += ["", f"### {label}", "", "| Keyword | with_aug | no_aug |", "|---|---|---|"]
            for cls in w[key]:
                lines.append(f"| {cls} | {_pm(w[key][cls], 100.0, 1)} | {_pm(n[key][cls], 100.0, 1)} |")

    if sig["mcnemar_clean_per_seed"]:
        lines += ["", "### Exact McNemar test on clean-test predictions (with_aug vs no_aug)", "",
                  "| Seed | b | c | p |", "|---|---|---|---|"]
        for seed, m in sig["mcnemar_clean_per_seed"].items():
            lines.append(f"| {seed} | {m['b']} | {m['c']} | {m['p']:.2e} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None, help="Default: results_dir from config.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--strict", action="store_true", help="Fail if consistency checks do not hold")
    parser.add_argument("--markdown", action="store_true", help="Also write multiseed_summary.md")
    args = parser.parse_args()

    import yaml
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    results_dir = Path(args.results_dir or cfg["results_dir"])
    summary = build_summary(results_dir, tuple(args.seeds), cfg)

    out = results_dir / "tables" / "multiseed_summary.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Written: {out}")
    bad = [run for run, c in summary["consistency_checks"].items() if not c["ok"]]
    if bad:
        print(f"Consistency checks FAILED for: {bad}")
        for run in bad:
            print(f"  {run}: {summary['consistency_checks'][run]}")
        if args.strict:
            sys.exit(1)
    else:
        print("Consistency checks OK for all runs")
    if args.markdown:
        md = results_dir / "tables" / "multiseed_summary.md"
        md.write_text(to_markdown(summary), encoding="utf-8")
        print(f"Written: {md}")


if __name__ == "__main__":
    main()
