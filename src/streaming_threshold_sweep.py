"""Score the saved test streams at a range of detection thresholds (2026-12-11).

The article reports the natural-sentence stream at a detection threshold of 0.30. That threshold was selected after inspecting the
averaged probabilities on the same test stream, and no development stream exists. This script shows how much the result depends on
that choice. It scores the six published runs (seeds 42-44, with_aug and no_aug) at several thresholds on both saved streams.

Every row is scored the way the published tables are. The per-window probabilities and `raw_events` come from
`streaming_rescore_centre.py`; `apply_detection_logic` and `score_detections` come from `streaming_eval.py`. Where a published table
exists for a threshold, the script compares its own counts with that table.

    python -m src.streaming_threshold_sweep     # about 1 min with cache/stream_probs/; about 6 min more without it

Writes results/tables/streaming_threshold_sweep.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.streaming_eval import GTEvent, apply_detection_logic, score_detections
from src.streaming_rescore_centre import CACHE, CLASSES, RUNS, SR, cfg, raw_events, window_probs

SWEEPS = [  # name, stream, hop ms, average ms, suppression ms, thresholds, {threshold: suffix of the published table}
    ("natural_sentences", "stream", 100, 1000, 1000,
     (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.85), {0.30: "_thr0p30"}),
    ("isolated_clips", "warden_stream_v2", 30, 500, 1500,
     (0.30, 0.50, 0.70, 0.80, 0.90, 0.94, 0.99), {0.70: "_warden_thr0p70"}),
]
LABELS = {"natural_sentences": "Natural-sentence stream", "isolated_clips": "Isolated-clip stream"}
GROUPS = ("with_aug", "no_aug")
COUNTS = ("matched", "wrong", "missed", "false_positives")
RATES = ("matched_rate", "wrong_rate", "miss_rate", "false_positives_per_minute")
OUT = Path("results/tables/streaming_threshold_sweep")


def load_gt(stream_name: str) -> list[GTEvent]:
    """Read the events of a saved stream without loading its WAV; the cache already holds the stream length."""
    data = json.loads(Path(f"results/stream/{stream_name}_gt.json").read_text(encoding="utf-8"))
    return [GTEvent(e["start_ms"], e["end_ms"], e["center_ms"], e["label"]) for e in data]


def mean_sd(values: list[float]) -> list[float]:
    return [float(np.mean(values)), float(np.std(values, ddof=1))]


def summarize(rows: list[dict]) -> dict:
    """Mean and sample SD over the seeds for every sweep, model group and threshold."""
    out: dict = {}
    for name, *_, thresholds, _ in SWEEPS:
        for grp in GROUPS:
            for thr in thresholds:
                rs = [x for x in rows if x["sweep"] == name and x["run"].startswith(grp) and x["threshold"] == thr]
                cell = {k: mean_sd([x[k] for x in rs]) for k in RATES + ("n_detections",)}
                out.setdefault(name, {}).setdefault(grp, {})[f"{thr:.2f}"] = cell
    return out


def published_check(rows: list[dict], name: str) -> str:
    """One sentence on how the rows that have a published table compare with it."""
    rs = [x for x in rows if x["sweep"] == name and "published" in x]
    same = sum(x["reproduces_published"] for x in rs)
    text = f"At threshold {rs[0]['threshold']:.2f} the counts equal the published tables for {same} of {len(rs)} runs"
    if same < len(rs):
        worst = max(abs(x["published"][k] - x[k]) for x in rs for k in COUNTS)
        text += f"; the other runs differ by at most {worst} detections"
    return text + "."


def markdown(rows: list[dict], summary: dict, meta: dict) -> str:
    pct = lambda v: f"{100 * v[0]:.1f} ± {100 * v[1]:.1f}"
    fpm = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
    lines = ["# Streaming results at different detection thresholds (2026-12-11)", "",
             "Mean ± SD over seeds 42, 43 and 44. Produced by `python -m src.streaming_threshold_sweep` from the saved streams. "
             "Only the threshold changes within a table; the scoring is that of `streaming_eval.py` "
             f"(end of the window against the event center, ±{meta['tolerance_ms']} ms).", "",
             "The article reports the natural-sentence stream at 0.30. That threshold was selected on this same test stream, "
             "so the 0.30 row is an optimistic estimate. The other rows show how the result changes with the threshold."]
    for name, _, hop, avg, supp, thresholds, _ in SWEEPS:
        m = meta["sweeps"][name]
        lines += ["", f"## {LABELS[name]}", "",
                  f"{m['n_gt_events']} keyword events, {m['duration_min']:.1f} min; hop {hop} ms, average over {avg} ms, "
                  f"suppression {supp} ms. {published_check(rows, name)}", "",
                  "| Threshold | Correct % | Wrong % | Missed % | FP/min | Detections | no_aug: correct % | no_aug: FP/min |",
                  "|---|---|---|---|---|---|---|---|"]
        for thr in thresholds:
            a, b = (summary[name][grp][f"{thr:.2f}"] for grp in GROUPS)
            lines.append(f"| {thr:.2f} | {pct(a['matched_rate'])} | {pct(a['wrong_rate'])} | {pct(a['miss_rate'])} | "
                         f"{fpm(a['false_positives_per_minute'])} | {a['n_detections'][0]:.1f} | {pct(b['matched_rate'])} | "
                         f"{fpm(b['false_positives_per_minute'])} |")
    lines += ["", "The columns without a prefix are the model with augmentation (with_aug). "
                  "Detections is the mean number of detections per run."]
    return "\n".join(lines) + "\n"


def main() -> None:
    models: dict = {}
    if not all((CACHE / f"{stream}_hop{hop}.npz").is_file() for _, stream, hop, *_ in SWEEPS):
        import tensorflow as tf
        models = {r: tf.keras.models.load_model(f"results/checkpoints/{r}/best_model.keras") for r in RUNS}

    rows: list[dict] = []
    meta: dict = {"tolerance_ms": cfg["streaming_eval"]["time_tolerance_ms"], "sweeps": {}}
    for name, stream_name, hop, avg, supp, thresholds, published in SWEEPS:
        d = window_probs(stream_name, hop, models)
        gt = load_gt(stream_name)
        n_samples = int(d["n_samples"])
        meta["sweeps"][name] = {"stream": f"results/stream/{stream_name}.wav", "hop_ms": hop, "avg_window_ms": avg,
                                "suppression_ms": supp, "n_gt_events": len(gt), "duration_min": n_samples / SR / 60.0}
        for r in RUNS:
            events = raw_events(d[r], d["cursor_ms"], max(1, avg // hop))
            for thr in thresholds:
                m = score_detections(apply_detection_logic(events, CLASSES, thr, supp), gt, n_samples, SR, cfg)
                row = {"sweep": name, "run": r, "threshold": thr, "n_detections": m["n_detections"],
                       **{k: m[k] for k in COUNTS + RATES}}
                if thr in published:
                    pub_path = Path(f"results/tables/streaming_eval_{r}{published[thr]}.json")
                    pub = json.loads(pub_path.read_text(encoding="utf-8"))
                    row["published_file"] = pub_path.name
                    row["published"] = {k: pub[k] for k in COUNTS}
                    row["reproduces_published"] = all(pub[k] == m[k] for k in COUNTS)
                rows.append(row)
            print(f"{name} {r}: " + ", ".join(f"{x['threshold']:.2f} -> {100 * x['matched_rate']:.1f} %"
                                              for x in rows[-len(thresholds):]), flush=True)

    summary = summarize(rows)
    out = {"date": "2026-12-11", **meta,
           "note": "Only the threshold changes within a sweep. The 0.30 threshold of the natural-sentence stream was selected on "
                   "that same test stream, so its row is an optimistic estimate.",
           "summary_mean_sd_over_seeds": summary, "runs": rows}
    OUT.with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    OUT.with_suffix(".md").write_text(markdown(rows, summary, meta), encoding="utf-8")
    print(f"written {OUT}.{{json,md}}")


if __name__ == "__main__":
    main()
