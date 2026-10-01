"""Unit tests for streaming_eval.py.

All tests use mock/synthetic data — no disk access, no model loading.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.streaming_eval import (
    BACKGROUND_CLASSES,
    Detection,
    GTEvent,
    SentenceRecord,
    build_stream,
    find_distractor_sentences,
    load_gt_from_textgrid,
    score_detections,
)

SR = 16000
CLIP_SAMPLES = 16000

BASE_CFG = {
    "corpus_root": "/fake/corpus",
    "audio": {"sample_rate": SR, "clip_samples": CLIP_SAMPLES},
    "mfcc": {
        "n_mfcc": 13, "n_mels": 40, "n_fft": 512,
        "win_length": 400, "hop_length": 160, "n_frames": 98, "n_features": 39,
    },
    "classes": ["далі", "два", "добре", "зараз", "ні", "один", "ось", "потім",
                "сьогодні", "так", "там", "три", "тут", "_silence", "_unknown_"],
    "streaming_eval": {
        "stream_hop_ms": 100,
        "time_tolerance_ms": 750,
        "confidence_threshold": 0.85,
        "suppression_ms": 1000,
        "avg_window_ms": 1000,
        "gap_range_ms": [300, 1000],
        "distractor_ratio": 0.33,
        "stream_seed": 42,
    },
}

TARGET_WORDS = {c.lower() for c in BASE_CFG["classes"] if c not in BACKGROUND_CLASSES}


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_gt(center_ms: float, label: str = "так", width_ms: float = 300.0) -> GTEvent:
    return GTEvent(
        start_ms=center_ms - width_ms / 2,
        end_ms=center_ms + width_ms / 2,
        center_ms=center_ms,
        label=label,
    )


def _make_det(fire_ms: float, label: str = "так") -> Detection:
    return Detection(fire_time_ms=fire_ms, label=label)


def _score(dets, gts, stream_samples=SR * 60):
    return score_detections(dets, gts, stream_samples, SR, BASE_CFG)


# ──────────────────────────────────────────────────────────────────────────────
# load_gt_from_textgrid
# ──────────────────────────────────────────────────────────────────────────────

def _mock_tgio(entries):
    """Build a mock textgrid with a 'words' tier containing the given (start, end, label) tuples."""
    mock_iv = [MagicMock(start=s, end=e, label=l) for s, e, l in entries]
    mock_tier = MagicMock()
    mock_tier.entries = mock_iv
    mock_tg = MagicMock()
    mock_tg.getTier.return_value = mock_tier
    return mock_tg


def test_gt_keyword_only():
    """Only target keyword intervals become GTEvents; silence/filler intervals are ignored."""
    entries = [(0.5, 0.9, "так"), (1.0, 1.2, "sil"), (1.5, 2.0, "два")]
    with patch("src.streaming_eval.tgio.openTextgrid", return_value=_mock_tgio(entries)):
        events = load_gt_from_textgrid(MagicMock(), TARGET_WORDS, offset_ms=0.0)
    labels = [e.label for e in events]
    assert "так" in labels
    assert "два" in labels
    assert "sil" not in labels
    assert len(events) == 2


def test_gt_offset_applied():
    """GT event timestamps are shifted by the given offset_ms."""
    entries = [(1.0, 2.0, "ні")]
    with patch("src.streaming_eval.tgio.openTextgrid", return_value=_mock_tgio(entries)):
        events = load_gt_from_textgrid(MagicMock(), TARGET_WORDS, offset_ms=5000.0)
    assert abs(events[0].center_ms - (1500.0 + 5000.0)) < 1e-6


def test_gt_empty_for_distractor():
    """Distractor sentence (no target labels) produces no GT events."""
    entries = [(0.1, 0.5, "sil"), (0.5, 1.2, "вода"), (1.2, 1.8, "")]
    with patch("src.streaming_eval.tgio.openTextgrid", return_value=_mock_tgio(entries)):
        events = load_gt_from_textgrid(MagicMock(), TARGET_WORDS, offset_ms=0.0)
    assert events == []


def test_gt_multiple_keywords_same_sentence():
    """A sentence with two target keywords yields two GT events."""
    entries = [(0.2, 0.6, "так"), (1.1, 1.6, "ні")]
    with patch("src.streaming_eval.tgio.openTextgrid", return_value=_mock_tgio(entries)):
        events = load_gt_from_textgrid(MagicMock(), TARGET_WORDS, offset_ms=0.0)
    assert len(events) == 2
    assert {e.label for e in events} == {"так", "ні"}


# ──────────────────────────────────────────────────────────────────────────────
# build_stream
# ──────────────────────────────────────────────────────────────────────────────

def _fake_sentence_record(is_kw: bool) -> SentenceRecord:
    return SentenceRecord(wav_path=MagicMock(), tg_path=MagicMock(), is_keyword_sentence=is_kw)


def _make_stream(n_kw=4, n_dist=2, seed=42):
    kw = [_fake_sentence_record(True) for _ in range(n_kw)]
    dist = [_fake_sentence_record(False) for _ in range(n_dist)]
    fake_audio = np.zeros(SR, dtype=np.float32)

    def gt_with_offset(tg_path, target_words, offset_ms):
        return [_make_gt(500.0 + offset_ms)]

    with (
        patch("src.streaming_eval.sf.read", return_value=(fake_audio, SR)),
        patch("src.streaming_eval.load_gt_from_textgrid", side_effect=gt_with_offset),
    ):
        return build_stream(kw, dist, BASE_CFG, snr_db=None, seed=seed)


def test_build_stream_deterministic():
    """Same seed → identical GT center_ms values."""
    stream1, gt1 = _make_stream(seed=7)
    stream2, gt2 = _make_stream(seed=7)
    centers1 = [e.center_ms for e in gt1]
    centers2 = [e.center_ms for e in gt2]
    assert centers1 == centers2
    assert len(stream1) == len(stream2)


def test_build_stream_different_seeds():
    """Different seeds → different GT positions (gaps differ)."""
    _, gt1 = _make_stream(seed=1)
    _, gt2 = _make_stream(seed=99)
    centers1 = sorted(e.center_ms for e in gt1)
    centers2 = sorted(e.center_ms for e in gt2)
    assert centers1 != centers2


def test_build_stream_distractor_no_gt():
    """Distractor sentences contribute no GT events (load_gt_from_textgrid not called for them)."""
    kw = [_fake_sentence_record(True)]
    dist = [_fake_sentence_record(False) for _ in range(3)]
    fake_audio = np.zeros(SR, dtype=np.float32)
    call_count = 0

    def fake_load_gt(tg_path, target_words, offset_ms):
        nonlocal call_count
        call_count += 1
        return [_make_gt(500.0)]

    with (
        patch("src.streaming_eval.sf.read", return_value=(fake_audio, SR)),
        patch("src.streaming_eval.load_gt_from_textgrid", side_effect=fake_load_gt),
    ):
        _, gt = build_stream(kw, dist, BASE_CFG, snr_db=None, seed=42)

    assert call_count == 1  # only called for the keyword sentence
    assert len(gt) == 1


# ──────────────────────────────────────────────────────────────────────────────
# score_detections
# ──────────────────────────────────────────────────────────────────────────────

def test_score_perfect():
    """Single detection at GT center → matched=1, miss=0, wrong=0, fp=0."""
    gt = [_make_gt(1000.0, "так")]
    det = [_make_det(1000.0, "так")]
    m = _score(det, gt)
    assert m["matched"] == 1
    assert m["missed"] == 0
    assert m["wrong"] == 0
    assert m["false_positives"] == 0
    assert abs(m["matched_rate"] - 1.0) < 1e-9


def test_score_missed():
    """No detection → all GT events missed."""
    gt = [_make_gt(1000.0), _make_gt(2000.0)]
    m = _score([], gt)
    assert m["missed"] == 2
    assert m["matched"] == 0
    assert abs(m["miss_rate"] - 1.0) < 1e-9


def test_score_false_positive():
    """Detection with no nearby GT event → false positive."""
    gt = []
    det = [_make_det(5000.0)]
    m = _score(det, gt)
    assert m["false_positives"] == 1
    assert m["false_positive_rate"] == 1.0


def test_score_wrong_class():
    """Detection at correct time but wrong label → wrong (not matched, not FP)."""
    gt = [_make_gt(1000.0, "так")]
    det = [_make_det(1000.0, "ні")]
    m = _score(det, gt)
    assert m["wrong"] == 1
    assert m["matched"] == 0
    assert m["false_positives"] == 0
    assert abs(m["wrong_rate"] - 1.0) < 1e-9


def test_score_tolerance_boundary():
    """Detection within tolerance → matched; detection just outside → FP + miss."""
    gt = [_make_gt(1000.0, "так")]
    # Tolerance is 750 ms — detection at 1749 ms (749 ms away) should match
    det_inside = [_make_det(1749.0, "так")]
    m_in = _score(det_inside, gt)
    assert m_in["matched"] == 1, "detection within tolerance should be matched"

    # Detection at 1751 ms (751 ms away) should NOT match
    det_outside = [_make_det(1751.0, "так")]
    m_out = _score(det_outside, gt)
    assert m_out["false_positives"] == 1, "detection outside tolerance should be FP"
    assert m_out["missed"] == 1, "GT event unmatched should be missed"


def test_score_no_double_claim():
    """Two detections within tolerance of one GT event → one matched, one FP."""
    gt = [_make_gt(1000.0, "так")]
    dets = [_make_det(900.0, "так"), _make_det(1100.0, "так")]
    m = _score(dets, gt)
    assert m["matched"] == 1
    assert m["false_positives"] == 1
    assert m["missed"] == 0
