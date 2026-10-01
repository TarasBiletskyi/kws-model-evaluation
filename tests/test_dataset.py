import numpy as np
import pytest
from src.dataset import compute_class_weights


def test_class_weights_favours_minority():
    labels = [0] * 100 + [1] * 500
    weights = compute_class_weights(labels, n_classes=2)
    assert weights[0] > weights[1], "Underrepresented class should have higher weight"


def test_class_weights_all_classes_present():
    labels = list(range(15)) * 50
    weights = compute_class_weights(labels, n_classes=15)
    assert len(weights) == 15
    assert all(w > 0 for w in weights.values())


def test_class_weight_keys_are_python_int():
    labels = list(range(5)) * 20
    weights = compute_class_weights(labels, n_classes=5)
    for k in weights:
        assert type(k) is int, f"Key {k} has type {type(k)}, expected int"
