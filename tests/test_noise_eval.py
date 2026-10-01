import numpy as np
from src.noise_eval import add_gaussian_noise, measure_snr


def test_snr_within_3db():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal(16000).astype(np.float32) * 0.1
    noisy = add_gaussian_noise(audio, snr_db=15.0, rng=np.random.default_rng(1))
    measured = measure_snr(audio, noisy)
    assert abs(measured - 15.0) < 3.0, f"Expected SNR ~15, got {measured:.2f}"


def test_silent_audio_no_nan():
    noisy = add_gaussian_noise(
        np.zeros(16000, np.float32), snr_db=10.0, rng=np.random.default_rng(0),
    )
    assert np.isfinite(noisy).all()


def test_output_shape_preserved():
    audio = np.random.randn(16000).astype(np.float32)
    noisy = add_gaussian_noise(audio, snr_db=5.0, rng=np.random.default_rng(0))
    assert noisy.shape == audio.shape


def test_seeded_determinism():
    """Same seed must yield identical noise — required for reproducible eval."""
    audio = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    a = add_gaussian_noise(audio, snr_db=10.0, rng=np.random.default_rng(42))
    b = add_gaussian_noise(audio, snr_db=10.0, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
