import numpy as np
import tensorflow as tf
from src.model import build_dscnn


def test_output_shape():
    model = build_dscnn(input_shape=(98, 39, 1), n_classes=15, filters=64, n_blocks=5, dropout=0.0)
    x = np.zeros((4, 98, 39, 1), dtype=np.float32)
    assert model(x, training=False).shape == (4, 15)


def test_softmax_sums_to_one():
    model = build_dscnn(input_shape=(98, 39, 1), n_classes=15, filters=64, n_blocks=5, dropout=0.0)
    x = np.random.randn(8, 98, 39, 1).astype(np.float32)
    y = model(x, training=False).numpy()
    np.testing.assert_allclose(y.sum(axis=-1), np.ones(8), atol=1e-5)


def test_parameter_count():
    model = build_dscnn(input_shape=(98, 39, 1), n_classes=15, filters=64, n_blocks=5, dropout=0.2)
    n = model.count_params()
    assert 25_000 < n < 60_000, f"Unexpected parameter count: {n}"
