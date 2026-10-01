"""Streaming Error Metrics evaluation for DS-CNN Ukrainian KWS.

Implements Warden (2018) §7.2 streaming evaluation over real MFA-aligned sentences:
  matched_rate, wrong_rate, miss_rate, false_positive_rate, false_positives_per_minute

Usage:
    python src/streaming_eval.py --model results/checkpoints/with_aug/best_model.keras
    python src/streaming_eval.py --model results/checkpoints/no_aug/best_model.keras
    python src/streaming_eval.py --model results/checkpoints/with_aug/best_model.keras --snr 10
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf
import yaml
from praatio import textgrid as tgio

from src.features import extract_mfcc
from src.noise_eval import add_gaussian_noise

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("streaming_eval")

BACKGROUND_CLASSES = {"_silence", "_unknown_"}


@dataclass
class GTEvent:
    start_ms: float
    end_ms: float
    center_ms: float
    label: str


@dataclass
class Detection:
    fire_time_ms: float
    label: str
    confidence: float = 0.0


@dataclass
class SentenceRecord:
    wav_path: Path
    tg_path: Path
    is_keyword_sentence: bool


def _corpus_paths(cfg: dict) -> tuple[Path, Path, Path]:
    """Return (mfa_corpus_dir, mfa_aligned_dir, metadata_dir)."""
    root = Path(cfg["corpus_root"])
    return root / "mfa_corpus", root / "mfa_aligned", root / "metadata"


def resolve_sentence_paths(
    test_samples: list[tuple[Path, int]],
    cfg: dict,
) -> list[SentenceRecord]:
    """Map test-split npy paths to WAV + TextGrid via metadata/extracted_clips.csv."""
    mfa_corpus_dir, mfa_aligned_dir, metadata_dir = _corpus_paths(cfg)
    csv_path = metadata_dir / "extracted_clips.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"extracted_clips.csv not found: {csv_path}")

    stem_to_source: dict[str, tuple[str, str]] = {}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = Path(row["output_path"]).stem
            stem_to_source[stem] = (row["client_id"], Path(row["source_path"]).stem)

    seen: set[tuple[str, str]] = set()
    records: list[SentenceRecord] = []
    n_missing_csv = 0
    n_missing_files = 0

    for npy_path, _ in test_samples:
        entry = stem_to_source.get(npy_path.stem)
        if entry is None:
            n_missing_csv += 1
            continue
        client_id, source_stem = entry
        key = (client_id[:16], source_stem)
        if key in seen:
            continue
        seen.add(key)

        wav_path = mfa_corpus_dir / client_id[:16] / f"{source_stem}.wav"
        tg_path = mfa_aligned_dir / client_id[:16] / f"{source_stem}.TextGrid"
        if not wav_path.exists() or not tg_path.exists():
            n_missing_files += 1
            continue

        records.append(SentenceRecord(wav_path=wav_path, tg_path=tg_path, is_keyword_sentence=True))

    if n_missing_csv:
        log.warning(f"resolve_sentence_paths: {n_missing_csv} stems not found in extracted_clips.csv")
    if n_missing_files:
        log.warning(f"resolve_sentence_paths: {n_missing_files} sentences missing WAV or TextGrid")
    log.info(f"Resolved {len(records)} unique keyword sentences from {len(test_samples)} test entries")
    return records


def find_distractor_sentences(
    mfa_aligned_dir: Path,
    mfa_corpus_dir: Path,
    target_words: set[str],
    n: int,
    seed: int,
) -> list[SentenceRecord]:
    """Sample n sentences from mfa_aligned that contain no target keywords."""
    rng = np.random.default_rng(seed)
    candidates: list[SentenceRecord] = []

    for tg_path in mfa_aligned_dir.rglob("*.TextGrid"):
        try:
            tg = tgio.openTextgrid(str(tg_path), includeEmptyIntervals=True)
            words_tier = tg.getTier("words")
        except Exception:
            continue
        labels = {iv.label.strip().lower() for iv in words_tier.entries}
        if labels & target_words:
            continue
        wav_path = mfa_corpus_dir / tg_path.parent.name / f"{tg_path.stem}.wav"
        if not wav_path.exists():
            continue
        candidates.append(SentenceRecord(wav_path=wav_path, tg_path=tg_path, is_keyword_sentence=False))

    if not candidates:
        log.warning("No distractor sentences found — FP metric will be invalid")
        return []

    k = min(n, len(candidates))
    idx = rng.choice(len(candidates), size=k, replace=False)
    selected = [candidates[i] for i in idx]
    log.info(f"Selected {len(selected)} distractor sentences from {len(candidates)} candidates")
    return selected


def load_gt_from_textgrid(
    tg_path: Path,
    target_words: set[str],
    offset_ms: float,
) -> list[GTEvent]:
    """Return GT keyword events from the words tier, shifted by offset_ms."""
    events: list[GTEvent] = []
    try:
        tg = tgio.openTextgrid(str(tg_path), includeEmptyIntervals=True)
        words_tier = tg.getTier("words")
    except Exception as exc:
        log.debug(f"TextGrid read failed {tg_path}: {exc}")
        return events
    for iv in words_tier.entries:
        label = iv.label.strip().lower()
        if label in target_words:
            start_ms = iv.start * 1000.0 + offset_ms
            end_ms = iv.end * 1000.0 + offset_ms
            events.append(GTEvent(
                start_ms=start_ms,
                end_ms=end_ms,
                center_ms=(start_ms + end_ms) / 2.0,
                label=label,
            ))
    return events


def build_stream(
    keyword_sentences: list[SentenceRecord],
    distractor_sentences: list[SentenceRecord],
    cfg: dict,
    snr_db: float | None,
    seed: int,
) -> tuple[np.ndarray, list[GTEvent]]:
    """Concatenate sentences with Uniform(gap_min, gap_max) silence gaps into one stream."""
    scfg = cfg["streaming_eval"]
    sr = cfg["audio"]["sample_rate"]
    gap_min_ms, gap_max_ms = scfg["gap_range_ms"]
    target_words = {c.lower() for c in cfg["classes"] if c not in BACKGROUND_CLASSES}

    rng = np.random.default_rng(seed)
    all_sentences = keyword_sentences + distractor_sentences
    order = rng.permutation(len(all_sentences))
    sentences = [all_sentences[i] for i in order]

    parts: list[np.ndarray] = []
    gt_events: list[GTEvent] = []
    cursor_ms = 0.0

    for i, sentence in enumerate(sentences):
        gap_ms = float(rng.uniform(gap_min_ms, gap_max_ms))
        gap_samples = int(gap_ms * sr / 1000.0)
        parts.append(np.zeros(gap_samples, dtype=np.float32))
        cursor_ms += gap_ms

        try:
            audio, file_sr = sf.read(str(sentence.wav_path), dtype="float32", always_2d=False)
        except Exception as exc:
            log.warning(f"Could not read {sentence.wav_path}: {exc}")
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if file_sr != sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)

        if sentence.is_keyword_sentence:
            gt_events.extend(load_gt_from_textgrid(sentence.tg_path, target_words, offset_ms=cursor_ms))

        parts.append(audio.astype(np.float32))
        cursor_ms += len(audio) / sr * 1000.0

        if (i + 1) % 200 == 0:
            log.info(f"  Built {i+1}/{len(sentences)} sentences — {cursor_ms/1000:.0f}s so far")

    parts.append(np.zeros(sr, dtype=np.float32))  # 1s tail
    stream = np.concatenate(parts)

    if snr_db is not None:
        stream = add_gaussian_noise(stream, snr_db, rng)

    total_min = len(stream) / sr / 60.0
    log.info(f"Stream: {len(stream)/sr:.0f}s ({total_min:.1f} min), {len(gt_events)} GT events")
    return stream, gt_events


def collect_raw_events(
    stream: np.ndarray,
    model: tf.keras.Model,
    classes: list[str],
    cfg: dict,
) -> list[tuple[float, int, float]]:
    """Single inference pass: return (cursor_ms, class_idx, best_prob) per hop (no threshold/suppression).

    Used by --sweep mode to compute the full operating curve in one pass.
    """
    sr = cfg["audio"]["sample_rate"]
    clip_samples = cfg["audio"]["clip_samples"]
    scfg = cfg["streaming_eval"]
    hop_ms = scfg["stream_hop_ms"]
    avg_window_ms = scfg["avg_window_ms"]

    hop_samples = int(hop_ms * sr / 1000.0)
    K = max(1, avg_window_ms // hop_ms)
    target_indices = [i for i, c in enumerate(classes) if c not in BACKGROUND_CLASSES]

    prob_buffer: deque[np.ndarray] = deque(maxlen=K)
    raw_events: list[tuple[float, int, float]] = []
    n_hops = (len(stream) - clip_samples) // hop_samples

    log.info(f"Raw collection: {n_hops} hops, K={K} (no threshold/suppression)")

    for hop in range(n_hops):
        pos = hop * hop_samples
        feat = extract_mfcc(stream[pos: pos + clip_samples], cfg)
        feat_in = feat[np.newaxis, :, :, np.newaxis].astype(np.float32)
        probs = model(tf.constant(feat_in), training=False).numpy()[0]
        prob_buffer.append(probs)

        if len(prob_buffer) < K:
            continue

        smoothed = np.mean(np.stack(list(prob_buffer)), axis=0)
        best_local = int(np.argmax(smoothed[target_indices]))
        best_idx = target_indices[best_local]
        best_prob = float(smoothed[best_idx])
        cursor_ms = (pos + clip_samples) * 1000.0 / sr
        raw_events.append((cursor_ms, best_idx, best_prob))

        if (hop + 1) % 1000 == 0:
            log.info(f"  {hop+1}/{n_hops} hops ({100*(hop+1)/n_hops:.0f}%)")

    log.info(f"Raw collection complete: {len(raw_events)} hops recorded")
    return raw_events


def apply_detection_logic(
    raw_events: list[tuple[float, int, float]],
    classes: list[str],
    threshold: float,
    suppression_ms: float,
) -> list[Detection]:
    """Apply threshold + suppression to per-hop raw events → Detection list."""
    detections: list[Detection] = []
    last_fire_ms = -float("inf")
    for cursor_ms, best_idx, best_prob in raw_events:
        if best_prob >= threshold and (cursor_ms - last_fire_ms) >= suppression_ms:
            detections.append(Detection(fire_time_ms=cursor_ms, label=classes[best_idx], confidence=best_prob))
            last_fire_ms = cursor_ms
    return detections


def run_streaming_inference(
    stream: np.ndarray,
    model: tf.keras.Model,
    classes: list[str],
    cfg: dict,
) -> list[Detection]:
    """Sliding-window inference with rolling-average smoothing and per-class suppression."""
    scfg = cfg["streaming_eval"]
    raw_events = collect_raw_events(stream, model, classes, cfg)
    detections = apply_detection_logic(
        raw_events, classes,
        threshold=scfg["confidence_threshold"],
        suppression_ms=scfg["suppression_ms"],
    )
    log.info(f"Inference complete: {len(detections)} total detections")
    return detections


def score_detections(
    detections: list[Detection],
    gt_events: list[GTEvent],
    stream_len_samples: int,
    sr: int,
    cfg: dict,
) -> dict:
    """Greedy GT matching; returns Warden 2018 §7.2 metrics dict."""
    tolerance_ms = cfg["streaming_eval"]["time_tolerance_ms"]
    target_classes = [c for c in cfg["classes"] if c not in BACKGROUND_CLASSES]

    dets = sorted(detections, key=lambda d: d.fire_time_ms)
    gt = sorted(gt_events, key=lambda e: e.center_ms)

    gt_claimed = [False] * len(gt)
    det_gt_match: list[int | None] = [None] * len(dets)

    for d_i, det in enumerate(dets):
        best_j: int | None = None
        best_dist = float("inf")
        for g_j, event in enumerate(gt):
            if gt_claimed[g_j]:
                continue
            dist = abs(det.fire_time_ms - event.center_ms)
            if dist <= tolerance_ms and dist < best_dist:
                best_dist = dist
                best_j = g_j
        if best_j is not None:
            gt_claimed[best_j] = True
            det_gt_match[d_i] = best_j

    matched = wrong = false_positives = 0
    for d_i, det in enumerate(dets):
        g_j = det_gt_match[d_i]
        if g_j is None:
            false_positives += 1
        elif gt[g_j].label == det.label:
            matched += 1
        else:
            wrong += 1
    missed = sum(1 for claimed in gt_claimed if not claimed)

    n_gt = len(gt)
    stream_s = stream_len_samples / sr
    stream_min = stream_s / 60.0

    per_class: dict[str, dict] = {}
    for cls in target_classes:
        cls_gt_idx = [j for j, ev in enumerate(gt) if ev.label == cls]
        cls_det_idx = [(d_i, d) for d_i, d in enumerate(dets) if d.label == cls]
        cls_matched = sum(
            1 for d_i, _ in cls_det_idx
            if det_gt_match[d_i] is not None and gt[det_gt_match[d_i]].label == cls
        )
        cls_missed = sum(1 for j in cls_gt_idx if not gt_claimed[j])
        cls_wrong = sum(
            1 for d_i, _ in cls_det_idx
            if det_gt_match[d_i] is not None and gt[det_gt_match[d_i]].label != cls
        )
        cls_fp = sum(1 for d_i, _ in cls_det_idx if det_gt_match[d_i] is None)
        n_cls = len(cls_gt_idx)
        per_class[cls] = {
            "n_gt": n_cls,
            "matched": cls_matched,
            "missed": cls_missed,
            "wrong_detections": cls_wrong,
            "false_positives": cls_fp,
            "matched_rate": cls_matched / n_cls if n_cls else 0.0,
            "miss_rate": cls_missed / n_cls if n_cls else 0.0,
        }

    return {
        "n_gt_events": n_gt,
        "n_detections": len(dets),
        "matched": matched,
        "wrong": wrong,
        "missed": missed,
        "false_positives": false_positives,
        "matched_rate": matched / n_gt if n_gt else 0.0,
        "wrong_rate": wrong / n_gt if n_gt else 0.0,
        "miss_rate": missed / n_gt if n_gt else 0.0,
        "false_positive_rate": false_positives / len(dets) if dets else 0.0,
        "false_positives_per_minute": false_positives / stream_min if stream_min else 0.0,
        "stream_duration_s": stream_s,
        "per_class": per_class,
    }


# ── Warden-style stream ──────────────────────────────────────────────────────

def resolve_test_clip_wav_paths(
    test_samples: list[tuple[Path, int]],
    classes: list[str],
    cfg: dict,
) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Resolve test-split npy paths to WAV files for Warden-style stream.

    Returns:
        keyword_clips: (wav_path, class_label) for each keyword test clip
        unknown_clips: wav_path for each _unknown_ test clip
    """
    corpus_root = cfg["corpus_root"]
    dataset_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", corpus_root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", corpus_root))
    target_labels = {c for c in classes if c not in BACKGROUND_CLASSES}

    keyword_clips: list[tuple[Path, str]] = []
    unknown_clips: list[Path] = []
    n_missing = 0

    for npy_path, label_idx in test_samples:
        label = classes[label_idx]
        stem = npy_path.stem
        if label in target_labels:
            wav = dataset_dir / label / f"{stem}.wav"
            if not wav.exists():
                wav = raw_dir / label / f"{stem}.wav"
            if wav.exists():
                keyword_clips.append((wav, label))
            else:
                n_missing += 1
        elif label == "_unknown_":
            wav = raw_dir / "_unknown_" / f"{stem}.wav"
            if wav.exists():
                unknown_clips.append(wav)
            else:
                n_missing += 1

    if n_missing:
        log.warning(f"resolve_test_clip_wav_paths: {n_missing} WAV files not found")
    log.info(f"Warden clips: {len(keyword_clips)} keyword, {len(unknown_clips)} unknown available")
    return keyword_clips, unknown_clips


def filter_clean_unknown_clips(
    unknown_clips: list[Path],
    cfg: dict,
    target_words_set: set[str],
) -> list[Path]:
    """Remove unknown clips whose 1-second audio window contains a target keyword.

    Uses metadata/unknown_clips.csv (original_start_ms, original_end_ms) to
    locate each clip's window in its source recording, then checks the MFA
    TextGrid for overlapping keyword intervals.
    """
    corpus_root = cfg["corpus_root"]
    metadata_path = Path(corpus_root) / "metadata" / "unknown_clips.csv"
    mfa_aligned_dir = Path(corpus_root) / "mfa_aligned"

    if not metadata_path.exists():
        log.warning("unknown_clips.csv not found — unknown clip filtering skipped")
        return unknown_clips

    stem_to_meta: dict[str, tuple[str, str, float, float]] = {}
    with metadata_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = Path(row["output_path"]).stem
            start = float(row["original_start_ms"])
            end = float(row["original_end_ms"])
            stem_to_meta[stem] = (row["client_id"], Path(row["source_path"]).stem, start, end)

    clean: list[Path] = []
    n_contaminated = 0

    for wav_path in unknown_clips:
        meta = stem_to_meta.get(wav_path.stem)
        if meta is None:
            clean.append(wav_path)
            continue

        client_id, source_stem, word_start_ms, word_end_ms = meta
        center_ms = (word_start_ms + word_end_ms) / 2.0
        win_start = center_ms - 500.0
        win_end = center_ms + 500.0

        tg_path = mfa_aligned_dir / client_id[:16] / f"{source_stem}.TextGrid"
        if not tg_path.exists():
            clean.append(wav_path)
            continue

        contaminated = False
        try:
            tg = tgio.openTextgrid(str(tg_path), includeEmptyIntervals=True)
            for iv in tg.getTier("words").entries:
                if iv.label.strip().lower() not in target_words_set:
                    continue
                kw_start_ms = iv.start * 1000.0
                kw_end_ms = iv.end * 1000.0
                if kw_start_ms < win_end and kw_end_ms > win_start:
                    contaminated = True
                    break
        except Exception:
            pass

        if contaminated:
            n_contaminated += 1
        else:
            clean.append(wav_path)

    log.info(
        f"Unknown clip filter: {len(clean)}/{len(unknown_clips)} clean "
        f"({n_contaminated} removed — keyword present in audio window)"
    )
    return clean


def build_stream_warden(
    keyword_clips: list[tuple[Path, str]],
    unknown_clips: list[Path],
    noise_clips: list[Path],
    cfg: dict,
    seed: int = 42,
    unknown_pct: float = 0.30,
    word_gap_ms: float = 2000.0,
    bg_volume: float = 0.1,
    max_duration_s: float | None = None,
) -> tuple[np.ndarray, list[GTEvent]]:
    """Warden-style streaming test stream (mirrors generate_streaming_test_wav.py).

    Isolated 1-second clips from test split, ~unknown_pct fraction are unknown
    words (no GT), Uniform(word_gap_ms*0.5, word_gap_ms*1.5) silence gaps,
    background noise mixed at bg_volume. GT events are placed at the centre of
    each keyword clip (offset_ms + 500 ms), matching keyword_only extraction.
    """
    sr = cfg["audio"]["sample_rate"]
    clip_samples = cfg["audio"]["clip_samples"]
    rng = np.random.default_rng(seed)

    n_kw = len(keyword_clips)
    n_unk_target = int(round(n_kw * unknown_pct / (1.0 - unknown_pct)))

    if not unknown_clips:
        log.warning("No unknown clips available — Warden stream will be keyword-only")
        selected_unknown: list[tuple[Path, None]] = []
    else:
        replace = n_unk_target > len(unknown_clips)
        if replace:
            log.warning(
                f"Only {len(unknown_clips)} unknown clips; sampling with replacement "
                f"to reach target {n_unk_target}"
            )
        indices = rng.choice(len(unknown_clips), size=n_unk_target, replace=replace)
        selected_unknown = [(unknown_clips[int(i)], None) for i in indices]

    all_clips: list[tuple[Path, str | None]] = (
        [(p, lbl) for p, lbl in keyword_clips] + selected_unknown
    )
    perm = rng.permutation(len(all_clips))
    all_clips = [all_clips[int(i)] for i in perm]

    # Build background noise track long enough to cover the whole stream
    est_stream_s = len(all_clips) * (1.0 + word_gap_ms / 1000.0) + 2.0
    bg_noise: np.ndarray | None = None
    if noise_clips and bg_volume > 0:
        noise_parts: list[np.ndarray] = []
        noise_idx = rng.integers(0, len(noise_clips), size=len(all_clips) * 5)
        for idx in noise_idx:
            try:
                a, fsr = sf.read(str(noise_clips[int(idx)]), dtype="float32", always_2d=False)
                if a.ndim > 1:
                    a = a.mean(axis=1)
                if fsr != sr:
                    import librosa as _lb
                    a = _lb.resample(a, orig_sr=fsr, target_sr=sr)
                noise_parts.append(a)
            except Exception:
                continue
            if sum(len(p) for p in noise_parts) >= int(est_stream_s * sr):
                break
        if noise_parts:
            bg_noise = np.concatenate(noise_parts)

    parts: list[np.ndarray] = []
    gt_events: list[GTEvent] = []
    cursor_ms = 0.0

    for wav_path, label in all_clips:
        if max_duration_s is not None and cursor_ms / 1000.0 >= max_duration_s:
            break
        gap_ms = float(rng.uniform(word_gap_ms * 0.5, word_gap_ms * 1.5))
        gap_samples = int(gap_ms * sr / 1000.0)
        parts.append(np.zeros(gap_samples, dtype=np.float32))
        cursor_ms += gap_ms

        try:
            audio, fsr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if fsr != sr:
                import librosa as _lb
                audio = _lb.resample(audio, orig_sr=fsr, target_sr=sr)
        except Exception as exc:
            log.warning(f"Could not read {wav_path}: {exc}")
            continue

        if len(audio) < clip_samples:
            audio = np.pad(audio, (0, clip_samples - len(audio)))
        else:
            audio = audio[:clip_samples]

        if label is not None:
            gt_events.append(GTEvent(
                start_ms=cursor_ms,
                end_ms=cursor_ms + 1000.0,
                center_ms=cursor_ms + 500.0,
                label=label,
            ))

        parts.append(audio.astype(np.float32))
        cursor_ms += 1000.0

    parts.append(np.zeros(sr, dtype=np.float32))
    stream = np.concatenate(parts)

    if bg_noise is not None:
        bg = bg_noise[:len(stream)]
        if len(bg) < len(stream):
            bg = np.pad(bg, (0, len(stream) - len(bg)))
        stream = np.clip(stream + bg_volume * bg, -1.0, 1.0)

    total_min = len(stream) / sr / 60.0
    n_kw_placed = sum(1 for _, lbl in all_clips if lbl is not None)
    n_unk_placed = sum(1 for _, lbl in all_clips if lbl is None)
    log.info(
        f"Warden stream: {len(stream)/sr:.0f}s ({total_min:.1f} min), "
        f"{n_kw_placed} keyword clips, {n_unk_placed} unknown clips, "
        f"{len(gt_events)} GT events"
    )
    return stream, gt_events


# ── stream I/O ────────────────────────────────────────────────────────────────

def save_stream(stream: np.ndarray, gt_events: list[GTEvent], wav_path: Path, sr: int) -> None:
    """Write stream WAV and companion GT JSON (same stem, _gt.json suffix)."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav_path), stream, sr, subtype="PCM_16")
    gt_path = wav_path.with_name(wav_path.stem + "_gt.json")
    gt_data = [
        {"start_ms": e.start_ms, "end_ms": e.end_ms, "center_ms": e.center_ms, "label": e.label}
        for e in gt_events
    ]
    gt_path.write_text(json.dumps(gt_data, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Saved stream: {wav_path}  ({len(stream)/sr:.0f}s)")
    log.info(f"Saved GT events: {gt_path}  ({len(gt_events)} events)")


def load_stream(wav_path: Path, sr: int) -> tuple[np.ndarray, list[GTEvent]]:
    """Load stream WAV and companion GT JSON produced by save_stream()."""
    audio, file_sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        raise ValueError(f"Stream WAV sample rate {file_sr} != config sample rate {sr}")
    gt_path = wav_path.with_name(wav_path.stem + "_gt.json")
    if not gt_path.exists():
        raise FileNotFoundError(f"GT events file not found: {gt_path}")
    gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_events = [
        GTEvent(start_ms=e["start_ms"], end_ms=e["end_ms"], center_ms=e["center_ms"], label=e["label"])
        for e in gt_data
    ]
    log.info(f"Loaded stream: {wav_path}  ({len(audio)/sr:.0f}s, {len(gt_events)} GT events)")
    return audio, gt_events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .keras model")
    parser.add_argument("--snr", type=float, default=None, help="Add Gaussian noise at this SNR (dB)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None, help="Override run name in output filename")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override confidence_threshold from config (default: use config value)")
    # Warden-style stream options
    parser.add_argument("--warden", action="store_true",
                        help="Build Warden-style stream: isolated test clips + unknown words + bg noise")
    parser.add_argument("--unknown-pct", type=float, default=0.30,
                        help="Fraction of unknown word clips in Warden stream (default 0.30)")
    parser.add_argument("--word-gap-ms", type=float, default=2000.0,
                        help="Mean gap between clips in Warden stream ms (default 2000)")
    parser.add_argument("--bg-volume", type=float, default=0.1,
                        help="Background noise mixing volume in Warden stream (default 0.1)")
    stream_grp = parser.add_mutually_exclusive_group()
    stream_grp.add_argument(
        "--save-stream", metavar="WAV_PATH",
        help="Build stream, save WAV + GT JSON to this path, then run inference",
    )
    stream_grp.add_argument(
        "--stream", metavar="WAV_PATH",
        help="Load a pre-built stream WAV (+ companion _gt.json) instead of building",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Run inference once at threshold=0.60, then print recall/FP curve over thresholds 0.60-0.95",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    scfg = cfg["streaming_eval"]
    if args.warden:
        scfg["stream_hop_ms"] = scfg["warden_hop_ms"]
        scfg["avg_window_ms"] = scfg["warden_avg_window_ms"]
        scfg["confidence_threshold"] = scfg["warden_threshold"]
        scfg["suppression_ms"] = scfg["warden_suppression_ms"]
    if args.threshold is not None:
        scfg["confidence_threshold"] = args.threshold
    sr = cfg["audio"]["sample_rate"]

    base_name = args.run_name or Path(args.model).parent.name
    run_name = base_name + ("_warden" if args.warden else "")
    snr_suffix = f"_snr{int(args.snr)}" if args.snr is not None else ""
    show_thr = args.threshold is not None or args.warden
    thr_suffix = f"_thr{scfg['confidence_threshold']:.2f}".replace(".", "p") if show_thr else ""
    out_path = Path(cfg["results_dir"]) / "tables" / f"streaming_eval_{run_name}{snr_suffix}{thr_suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log.info(f"Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    classes: list[str] = cfg["classes"]

    if args.stream:
        # ── load pre-built stream ────────────────────────────────────────────
        stream, gt_events = load_stream(Path(args.stream), sr)
        n_keyword_sentences = n_distractor_sentences = None
    elif args.warden:
        # ── Warden-style: isolated test clips + unknown words + bg noise ─────
        log.info(
            f"Warden params: hop={scfg['stream_hop_ms']}ms  avg={scfg['avg_window_ms']}ms  "
            f"thr={scfg['confidence_threshold']}  suppression={scfg['suppression_ms']}ms"
        )
        from src.dataset import load_splits
        corpus_root = cfg["corpus_root"]
        splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", corpus_root))
        cache_dir = Path(cfg["cache_dir"])
        _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)

        keyword_clips, unknown_clips = resolve_test_clip_wav_paths(test_s, classes, cfg)

        target_words = {c.lower() for c in classes if c not in BACKGROUND_CLASSES}
        unknown_clips = filter_clean_unknown_clips(unknown_clips, cfg, target_words)

        raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", corpus_root))
        noise_clips = sorted((raw_dir / "_silence").glob("*.wav"))
        log.info(f"Background noise pool: {len(noise_clips)} silence clips")

        max_dur = scfg.get("warden_test_duration_s")
        log.info(f"Building Warden-style stream (max_duration={max_dur}s)...")
        stream, gt_events = build_stream_warden(
            keyword_clips, unknown_clips, noise_clips, cfg,
            seed=args.seed,
            unknown_pct=args.unknown_pct,
            word_gap_ms=args.word_gap_ms,
            bg_volume=args.bg_volume,
            max_duration_s=max_dur,
        )
        n_keyword_sentences = len(keyword_clips)
        n_distractor_sentences = int(round(len(keyword_clips) * args.unknown_pct / (1.0 - args.unknown_pct)))

        if args.save_stream:
            save_stream(stream, gt_events, Path(args.save_stream), sr)
    else:
        # ── natural sentences stream (on-the-fly or save) ────────────────────
        target_words = {c.lower() for c in classes if c not in BACKGROUND_CLASSES}

        from src.dataset import load_splits
        corpus_root = cfg["corpus_root"]
        splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", corpus_root))
        cache_dir = Path(cfg["cache_dir"])
        _, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)

        log.info("Resolving keyword sentence paths...")
        keyword_sentences = resolve_sentence_paths(test_s, cfg)

        mfa_corpus_dir, mfa_aligned_dir, _ = _corpus_paths(cfg)
        distractor_ratio = scfg["distractor_ratio"]
        n_distractor = int(len(keyword_sentences) * distractor_ratio / (1.0 - distractor_ratio))
        log.info(f"Finding {n_distractor} distractor sentences (ratio={distractor_ratio})...")
        distractor_sentences = find_distractor_sentences(
            mfa_aligned_dir, mfa_corpus_dir, target_words, n_distractor, seed=args.seed
        )

        log.info("Building stream...")
        stream, gt_events = build_stream(
            keyword_sentences, distractor_sentences, cfg, snr_db=args.snr, seed=args.seed
        )
        n_keyword_sentences = len(keyword_sentences)
        n_distractor_sentences = len(distractor_sentences)

        if args.save_stream:
            save_stream(stream, gt_events, Path(args.save_stream), sr)

    if args.sweep:
        log.info("Sweep mode: collecting raw per-hop probabilities (single inference pass)...")
        raw_events = collect_raw_events(stream, model, classes, cfg)
        suppression_ms = scfg["suppression_ms"]
        sweep_thresholds = [round(t, 2) for t in np.arange(0.60, 0.96, 0.02)]
        print(f"\n{'thr':>5}  {'correctly':>9}  {'wrongly':>7}  {'miss':>6}  {'FP/min':>7}  {'n_det':>5}")
        print("-" * 50)
        for thr in sweep_thresholds:
            dets = apply_detection_logic(raw_events, classes, thr, suppression_ms)
            m = score_detections(dets, gt_events, len(stream), sr, cfg)
            print(
                f"{thr:>5.2f}  {m['matched_rate']:>9.3f}  {m['wrong_rate']:>7.3f}  "
                f"{m['miss_rate']:>6.3f}  {m['false_positives_per_minute']:>7.2f}  {len(dets):>5}"
            )
        return

    log.info("Running streaming inference...")
    detections = run_streaming_inference(stream, model, classes, cfg)

    log.info("Scoring detections...")
    metrics = score_detections(detections, gt_events, len(stream), sr, cfg)

    payload = {
        "run_name": run_name,
        "model": str(args.model),
        "snr_db": args.snr,
        "seed": args.seed,
        "stream_style": "warden" if args.warden else "natural",
        "stream_source": args.stream or args.save_stream or "on-the-fly",
        "n_keyword_sentences": n_keyword_sentences,
        "n_distractor_sentences": n_distractor_sentences,
        "inference_hop_ms": scfg["stream_hop_ms"],
        "inference_avg_window_ms": scfg["avg_window_ms"],
        "inference_threshold": scfg["confidence_threshold"],
        "inference_suppression_ms": scfg["suppression_ms"],
        **metrics,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(f"Written: {out_path}")
    log.info(
        f"matched={metrics['matched_rate']:.3f}  miss={metrics['miss_rate']:.3f}  "
        f"wrong={metrics['wrong_rate']:.3f}  FP/min={metrics['false_positives_per_minute']:.2f}"
    )


if __name__ == "__main__":
    main()
