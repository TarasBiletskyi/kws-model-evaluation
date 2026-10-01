"""Tests for src/cache_audit.py — detects stale / orphaned / missing feature-cache entries."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.cache_audit import audit_class, count_by_split
from src.features import extract_mfcc

SR = 16000


def _write_wav(path: Path, seed: int) -> np.ndarray:
    audio = (np.random.default_rng(seed).standard_normal(SR) * 0.1).astype(np.float32)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    audio, _ = sf.read(str(path), dtype="float32")
    return audio


def _setup(tmp_path: Path, cfg: dict):
    wav_dir = tmp_path / "raw" / "_silence"
    cache_dir = tmp_path / "cache" / "_silence"
    wav_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    audio = _write_wav(wav_dir / "silence_mfa_0001.wav", seed=1)
    np.save(cache_dir / "silence_mfa_0001.npy", extract_mfcc(audio, cfg))
    return wav_dir, cache_dir


def test_fresh_cache_reports_no_stale_entries(tmp_path, cfg):
    wav_dir, cache_dir = _setup(tmp_path, cfg)
    report = audit_class(wav_dir, cache_dir, cfg)
    assert report["n_wav"] == 1
    assert report["n_npy"] == 1
    assert report["stale"] == []
    assert report["orphans"] == []
    assert report["missing"] == []


def test_modified_wav_is_flagged_stale(tmp_path, cfg):
    wav_dir, cache_dir = _setup(tmp_path, cfg)
    _write_wav(wav_dir / "silence_mfa_0001.wav", seed=2)  # regenerate with different content
    report = audit_class(wav_dir, cache_dir, cfg)
    assert report["stale"] == ["silence_mfa_0001"]


def test_npy_without_wav_is_orphan_and_wav_without_npy_is_missing(tmp_path, cfg):
    wav_dir, cache_dir = _setup(tmp_path, cfg)
    np.save(cache_dir / "silence_attn_0009.npy", np.zeros((98, 39), np.float32))
    _write_wav(wav_dir / "silence_amb_0002.wav", seed=3)
    report = audit_class(wav_dir, cache_dir, cfg)
    assert report["orphans"] == ["silence_attn_0009"]
    assert report["missing"] == ["silence_amb_0002"]
    assert report["stale"] == []


def test_count_by_split_counts_stale_stems_per_split(tmp_path):
    splits_dir = tmp_path / "splits"
    cls_dir = splits_dir / "_silence"
    cls_dir.mkdir(parents=True)
    (cls_dir / "train.txt").write_text("raw/_silence/a.wav\nraw/_silence/b.wav\n", encoding="utf-8")
    (cls_dir / "dev.txt").write_text("c.wav\n", encoding="utf-8")
    (cls_dir / "test.txt").write_text("d\n", encoding="utf-8")
    counts = count_by_split(["a", "d", "zzz"], splits_dir, "_silence")
    assert counts == {"train": 1, "dev": 0, "test": 1, "unlisted": 1}
