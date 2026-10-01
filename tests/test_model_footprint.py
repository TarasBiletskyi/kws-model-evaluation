"""Tests for src/model_footprint.py — analytic MACs / activation sizes of the DS-CNN."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.model import build_dscnn
from src.model_footprint import layer_costs, summarize_costs, tflite_footprint


def test_layer_costs_sum_to_known_totals():
    model = build_dscnn()
    costs = layer_costs(model)
    summary = summarize_costs(costs)
    assert summary["params_total"] == 30_415
    assert summary["macs_total"] == 25_402_560
    assert summary["max_activation_bytes_int8"] == 49 * 20 * 64


def test_first_conv_cost():
    model = build_dscnn()
    costs = layer_costs(model)
    conv = next(c for c in costs if c["type"] == "Conv2D")
    assert conv["macs"] == 49 * 20 * 64 * 10 * 4
    assert conv["output_shape"] == [49, 20, 64]


TFLITE = Path("results/tflite/with_aug_int8.tflite")


@pytest.mark.skipif(not TFLITE.exists(), reason="quantized model not present")
def test_tflite_footprint_reads_real_model():
    fp = tflite_footprint(TFLITE)
    assert fp["file_bytes"] == TFLITE.stat().st_size
    assert fp["largest_activation_bytes"] == 49 * 20 * 64
    assert fp["peak_two_tensor_bytes"] == 2 * 49 * 20 * 64
    assert 25_000 < fp["constant_bytes"] < 35_000
