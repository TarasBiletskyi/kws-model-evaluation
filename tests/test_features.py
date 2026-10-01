import numpy as np
import pytest
from src.features import extract_mfcc


def test_output_shape(cfg, dummy_audio):
    feat = extract_mfcc(dummy_audio, cfg)
    assert feat.shape == (98, 39), f"Expected (98, 39), got {feat.shape}"


def test_output_dtype(cfg, dummy_audio):
    feat = extract_mfcc(dummy_audio, cfg)
    assert feat.dtype == np.float32


def test_cmvn_approximate(cfg, dummy_audio):
    feat = extract_mfcc(dummy_audio, cfg)
    assert np.abs(feat.mean(axis=0)).max() < 0.1, "CMVN: means should be ~0"
    assert np.abs(feat.std(axis=0) - 1.0).max() < 0.3, "CMVN: stds should be ~1"


def test_short_clip_pads(cfg):
    short_audio = np.zeros(8000, dtype=np.float32)
    feat = extract_mfcc(short_audio, cfg)
    assert feat.shape == (98, 39)


def test_silent_audio_no_nan(cfg):
    silent = np.zeros(16000, dtype=np.float32)
    feat = extract_mfcc(silent, cfg)
    assert np.isfinite(feat).all(), "Silent audio should not produce NaN/Inf"
