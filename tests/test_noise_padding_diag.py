"""Tests for src/noise_padding_diag.py — noise restricted to the speech region of a clip."""
from __future__ import annotations

import numpy as np

from src.noise_eval import measure_snr
from src.noise_padding_diag import add_noise_in_region, region_power_offset_db, speech_region_mask

SR = 16000


def _burst_clip(start: int = 4000, end: int = 8000, seed: int = 0) -> np.ndarray:
    audio = np.zeros(SR, dtype=np.float32)
    audio[start:end] = np.random.default_rng(seed).standard_normal(end - start).astype(np.float32) * 0.2
    return audio


def test_mask_covers_burst_and_excludes_silent_padding():
    audio = _burst_clip()
    mask = speech_region_mask(audio)
    assert mask.dtype == bool and mask.shape == audio.shape
    assert mask[4400:7600].all(), "frames fully inside the burst must be speech"
    assert not mask[:3000].any(), "leading digital silence must not be speech"
    assert not mask[9000:].any(), "trailing digital silence must not be speech"


def test_all_zero_clip_gives_all_true_mask():
    mask = speech_region_mask(np.zeros(SR, dtype=np.float32))
    assert mask.all()


def test_noise_outside_mask_leaves_samples_untouched():
    audio = _burst_clip()
    mask = speech_region_mask(audio)
    noisy = add_noise_in_region(audio, 10.0, mask, np.random.default_rng(42))
    np.testing.assert_array_equal(noisy[~mask], audio[~mask])
    assert not np.array_equal(noisy[mask], audio[mask])


def test_region_snr_matches_target_within_1db():
    audio = _burst_clip()
    mask = speech_region_mask(audio)
    noisy = add_noise_in_region(audio, 10.0, mask, np.random.default_rng(1))
    measured = measure_snr(audio[mask], noisy[mask])
    assert abs(measured - 10.0) < 1.0


def test_same_seed_is_deterministic():
    audio = _burst_clip()
    mask = speech_region_mask(audio)
    a = add_noise_in_region(audio, 5.0, mask, np.random.default_rng(7))
    b = add_noise_in_region(audio, 5.0, mask, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_region_power_offset_for_quarter_occupancy():
    audio = _burst_clip()  # burst occupies exactly 25% of the clip
    mask = np.zeros(SR, dtype=bool)
    mask[4000:8000] = True
    offset = region_power_offset_db(audio, mask)
    assert abs(offset - 10 * np.log10(4.0)) < 1e-6
