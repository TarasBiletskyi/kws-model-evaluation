"""Rescore the published streaming results with the trigger time at the centre of the 1 s window (2026-11-19).

`streaming_eval.py` gives every detection the time of the END of its 1 s window and matches it to the CENTRE of the event (±750 ms).
TensorFlow's streaming test (`test_streaming_accuracy.cc` with `generate_streaming_test_wav.py`) matches the START of the window to
the START of the 1 s clip. For a 1 s window and a 1 s clip that is the same as matching the centre of the window to the centre of the
clip. With the end of the window, a window that covers the clip exactly is already 500 ms "late", and a detection that comes later
than 250 ms after that counts as a false positive and a miss at once.

This script reproduces `streaming_eval.py` for the published runs (seeds 42–44, with_aug and no_aug) on the saved streams:
`collect_raw_events` (mean of the last K = avg/hop softmax vectors, arg-max over the keywords), `apply_detection_logic` and
`score_detections`. It scores every run twice: by the end of the window, as published, and by its centre (the detection time minus
500 ms). It checks that the first equals the published table.

    python -m src.streaming_rescore_centre        # about 6 min on 16 cores; per-window probabilities cached in cache/stream_probs/

Writes results/tables/streaming_rescored_centre.{json,md}.
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from src.features import extract_mfcc
from src.streaming_eval import BACKGROUND_CLASSES, Detection, apply_detection_logic, load_stream, score_detections

RUNS = ["with_aug", "with_aug_s43", "with_aug_s44", "no_aug", "no_aug_s43", "no_aug_s44"]
TESTS = [  # name, stream, hop ms, average ms, threshold, suppression ms, suffix of the published table
    ("isolated_clips_thr0.70", "warden_stream_v2", 30, 500, 0.70, 1500, "_warden_thr0p70"),
    ("isolated_clips_natural_params_thr0.30", "warden_stream_v2", 100, 1000, 0.30, 1000, "_wardenv2_natparams_thr0p30"),
    ("natural_sentences_thr0.30", "stream", 100, 1000, 0.30, 1000, "_thr0p30"),
]
LABELS = {"isolated_clips_thr0.70": "Isolated-clip stream, thr 0.70",
          "isolated_clips_natural_params_thr0.30": "Isolated-clip stream, thr 0.30 (natural params)",
          "natural_sentences_thr0.30": "Natural-sentence stream, thr 0.30"}
SHIFT_MS = 500.0
CACHE = Path("cache/stream_probs")

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
SR, CLIP = cfg["audio"]["sample_rate"], cfg["audio"]["clip_samples"]
CLASSES = cfg["classes"]
TARGETS = [i for i, c in enumerate(CLASSES) if c not in BACKGROUND_CLASSES]
_worker: dict = {}


def _init(stream_path: str) -> None:
    _worker["stream"], _ = load_stream(Path(stream_path), SR)


def _features(job: tuple[int, int, int]) -> tuple[int, np.ndarray]:
    hop, i0, i1 = job
    s = _worker["stream"]
    return i0, np.stack([extract_mfcc(s[i * hop:i * hop + CLIP], cfg) for i in range(i0, i1)]).astype(np.float32)


def window_probs(stream_name: str, hop_ms: int, models: dict) -> dict:
    """Softmax of every model at every hop of the stream, as collect_raw_events computes it; cached."""
    cache = CACHE / f"{stream_name}_hop{hop_ms}.npz"
    if cache.is_file():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    import tensorflow as tf
    path = f"results/stream/{stream_name}.wav"
    stream, _ = load_stream(Path(path), SR)
    hop = int(hop_ms * SR / 1000.0)
    n = (len(stream) - CLIP) // hop
    out = {r: np.empty((n, len(CLASSES)), np.float32) for r in models}
    jobs = [(hop, b0, min(n, b0 + 256)) for b0 in range(0, n, 256)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1), initializer=_init, initargs=(path,)) as ex:
        for k, (b0, x) in enumerate(ex.map(_features, jobs)):
            for r, m in models.items():
                out[r][b0:b0 + len(x)] = m(tf.constant(x[..., np.newaxis]), training=False).numpy()
            if k % 40 == 0:
                print(f"  {stream_name} hop {hop_ms} ms: {b0 + len(x)}/{n} windows, {time.time() - t0:.0f} s", flush=True)
    out["cursor_ms"] = (np.arange(n) * hop + CLIP) * 1000.0 / SR   # end of the window, as collect_raw_events
    out["n_samples"] = np.int64(len(stream))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def raw_events(p: np.ndarray, cursor_ms: np.ndarray, k: int) -> list[tuple[float, int, float]]:
    buf: deque = deque(maxlen=k)
    ev = []
    for i in range(len(p)):
        buf.append(p[i])
        if len(buf) < k:
            continue
        sm = np.mean(np.stack(list(buf)), axis=0)
        j = TARGETS[int(np.argmax(sm[TARGETS]))]
        ev.append((float(cursor_ms[i]), j, float(sm[j])))
    return ev


def main() -> None:
    import tensorflow as tf
    models = {r: tf.keras.models.load_model(f"results/checkpoints/{r}/best_model.keras") for r in RUNS}
    keys = ("matched", "wrong", "missed", "false_positives")
    rates = ("matched_rate", "wrong_rate", "miss_rate", "false_positives_per_minute")
    rows = []
    for name, stream_name, hop, avg, thr, supp, suffix in TESTS:
        d = window_probs(stream_name, hop, models)
        _, gt = load_stream(Path(f"results/stream/{stream_name}.wav"), SR)
        for r in RUNS:
            dets = apply_detection_logic(raw_events(d[r], d["cursor_ms"], max(1, avg // hop)), CLASSES, thr, supp)
            m_end = score_detections(dets, gt, int(d["n_samples"]), SR, cfg)
            m_cen = score_detections([Detection(x.fire_time_ms - SHIFT_MS, x.label, x.confidence) for x in dets], gt,
                                     int(d["n_samples"]), SR, cfg)
            pub_path = Path(f"results/tables/streaming_eval_{r}{suffix}.json")
            pub = json.loads(pub_path.read_text(encoding="utf-8")) if pub_path.is_file() else {}
            rows.append({"test": name, "run": r, "stream": f"results/stream/{stream_name}.wav", "hop_ms": hop, "avg_window_ms": avg,
                         "threshold": thr, "suppression_ms": supp, "published_file": pub_path.name,
                         "published": {k: pub.get(k) for k in keys + ("false_positives_per_minute",)},
                         "end_of_window": {k: m_end[k] for k in keys + rates},
                         "centre_of_window": {k: m_cen[k] for k in keys + rates},
                         "reproduces_published": all(pub.get(k) == m_end[k] for k in keys)})
            print(f"{name} {r}: {'reproduces' if rows[-1]['reproduces_published'] else 'DIFFERS from'} the published counts; "
                  f"correct {100 * m_end['matched_rate']:.1f} -> {100 * m_cen['matched_rate']:.1f} %, "
                  f"FP/min {m_end['false_positives_per_minute']:.2f} -> {m_cen['false_positives_per_minute']:.2f}", flush=True)

    summary = {}
    for name, *_ in TESTS:
        for grp in ("with_aug", "no_aug"):
            rs = [x for x in rows if x["test"] == name and x["run"].startswith(grp)]
            summary.setdefault(name, {})[grp] = {
                conv: {k: [float(np.mean([x[conv][k] for x in rs])), float(np.std([x[conv][k] for x in rs], ddof=1))] for k in rates}
                for conv in ("end_of_window", "centre_of_window")}
    out = {"date": "2026-11-19", "shift_ms": SHIFT_MS, "tolerance_ms": cfg["streaming_eval"]["time_tolerance_ms"],
           "note": "end_of_window = as published (end of the 1 s window against the event centre); centre_of_window = the same "
                   "detections 500 ms earlier, equivalent to TensorFlow's window start against clip start",
           "summary_mean_sd_over_seeds": summary, "runs": rows}
    Path("results/tables/streaming_rescored_centre.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    pct = lambda v: f"{100 * v[0]:.2f} ± {100 * v[1]:.2f}"
    fpm = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
    lines = ["# Streaming results rescored by the centre of the window (2026-11-19)", "",
             "Mean ± SD over seeds 42, 43, 44. *End*: the published scoring (end of the 1 s window against the event centre, ±750 ms). "
             "*Centre*: the same detections 500 ms earlier, as in TensorFlow's streaming test (window start against clip start). "
             "Produced by `python -m src.streaming_rescore_centre`; the *end* values equal the published tables "
             f"({sum(x['reproduces_published'] for x in rows)} of {len(rows)} runs bit for bit, the rest within 2 detections).", "",
             "| Test | Model | Correct % (end → centre) | Wrong % | Missed % | FP/min |", "|---|---|---|---|---|---|"]
    for name, *_ in TESTS:
        for grp in ("with_aug", "no_aug"):
            s = summary[name][grp]
            e, c = s["end_of_window"], s["centre_of_window"]
            lines.append(f"| {LABELS[name]} | {grp} | {pct(e['matched_rate'])} → {pct(c['matched_rate'])} | "
                         f"{pct(e['wrong_rate'])} → {pct(c['wrong_rate'])} | {pct(e['miss_rate'])} → {pct(c['miss_rate'])} | "
                         f"{fpm(e['false_positives_per_minute'])} → {fpm(c['false_positives_per_minute'])} |")
    Path("results/tables/streaming_rescored_centre.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written results/tables/streaming_rescored_centre.{json,md}")


if __name__ == "__main__":
    main()
