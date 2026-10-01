"""Convert the table printed by `streaming_eval.py --sweep` into a CSV.

The sweep prints rows like:

  thr  correctly  wrongly    miss   FP/min  n_det
 0.70      0.621    0.098   0.281     1.30    123

Usage:
    python -m src.sweep_log_to_csv --log results/logs/warden_sweep.log \
        --out results/tables/streaming_sweep_with_aug_warden.csv \
        --run with_aug --stream results/stream/warden_stream_v2.wav
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

ROW_RE = re.compile(
    r"^\s*(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d+\.\d+)\s+(\d+)\s*$"
)
FIELDS = ["threshold", "matched_rate", "wrong_rate", "miss_rate",
          "false_positives_per_minute", "n_detections"]


def parse_sweep_log(lines) -> list[dict]:
    rows = []
    for line in lines:
        m = ROW_RE.match(line)
        if not m:
            continue
        rows.append({
            "threshold": float(m.group(1)),
            "matched_rate": float(m.group(2)),
            "wrong_rate": float(m.group(3)),
            "miss_rate": float(m.group(4)),
            "false_positives_per_minute": float(m.group(5)),
            "n_detections": int(m.group(6)),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run", default="")
    parser.add_argument("--stream", default="")
    args = parser.parse_args()

    rows = parse_sweep_log(Path(args.log).read_text(encoding="utf-8", errors="replace").splitlines())
    if not rows:
        raise SystemExit(f"No sweep rows found in {args.log}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", "stream_source"] + FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({"run": args.run, "stream_source": args.stream, **row})
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
