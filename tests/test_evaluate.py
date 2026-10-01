"""Tests for the pure metric/prediction helpers in src/evaluate.py."""
from __future__ import annotations

import numpy as np

from src.evaluate import load_predictions, metrics_from_predictions, save_predictions


def test_metrics_from_predictions_basic_counts():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = metrics_from_predictions(y_true, y_pred, ["a", "b"])
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == [[1, 1], [0, 2]]
    assert m["per_class_frr"] == {"a": 0.5, "b": 0.0}
    assert m["per_class_far"] == {"a": 0.0, "b": 0.5}
    assert abs(m["far_mean"] - 0.25) < 1e-12
    assert abs(m["frr_mean"] - 0.25) < 1e-12
    assert 0.0 < m["macro_f1"] < 1.0


def test_predictions_round_trip(tmp_path):
    y_true = np.array([0, 1, 2], dtype=np.int64)
    y_pred = np.array([0, 2, 2], dtype=np.int64)
    probs = np.eye(3, dtype=np.float32)
    stems = ["clip_a", "clip_b", "clip_c"]
    classes = ["x", "y", "z"]
    path = tmp_path / "pred.npz"
    save_predictions(path, y_true, y_pred, probs, stems, classes)
    loaded = load_predictions(path)
    np.testing.assert_array_equal(loaded["y_true"], y_true)
    np.testing.assert_array_equal(loaded["y_pred"], y_pred)
    np.testing.assert_array_equal(loaded["probs"], probs)
    assert list(loaded["stems"]) == stems
    assert list(loaded["classes"]) == classes
