import yaml
import numpy as np
import pytest


@pytest.fixture
def cfg():
    return yaml.safe_load(open("config.yaml", encoding="utf-8"))


@pytest.fixture
def dummy_audio():
    rng = np.random.default_rng(42)
    return rng.standard_normal(16000).astype(np.float32) * 0.1
