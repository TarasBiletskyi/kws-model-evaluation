"""Tests for src/sweep_log_to_csv.py — converts a printed --sweep table into rows."""
from __future__ import annotations

from src.sweep_log_to_csv import parse_sweep_log

LOG = """INFO: Loading model: results/checkpoints/with_aug/best_model.keras

  thr  correctly  wrongly    miss   FP/min  n_det
--------------------------------------------------
 0.60      0.647    0.150   0.203     1.49    137
 0.70      0.621    0.098   0.281     1.30    123
INFO: Loaded stream: results\\stream\\warden_stream_v2.wav  (602s, 153 GT events)
"""


def test_parse_sweep_log_extracts_numeric_rows():
    rows = parse_sweep_log(LOG.splitlines())
    assert len(rows) == 2
    assert rows[1] == {
        "threshold": 0.70,
        "matched_rate": 0.621,
        "wrong_rate": 0.098,
        "miss_rate": 0.281,
        "false_positives_per_minute": 1.30,
        "n_detections": 123,
    }


def test_parse_sweep_log_ignores_non_table_lines():
    assert parse_sweep_log(["INFO: nothing", "  thr  correctly"]) == []
