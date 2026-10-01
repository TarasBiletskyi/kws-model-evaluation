"""Audio-domain augmentation + minority oversampling.

For each train-split clip of an under-represented keyword class, generates
N audio-augmented variants and caches their MFCCs to
cache/mfcc/<word>/<orig_stem>_aug<NN>.npy.

Transforms (per-augmentation: random combo of 2):
  - time stretch (rate ∈ [0.9, 1.1]) — simulates fast/slow speech
  - pitch shift (±2 semitones)       — simulates different vocal tracts
  - gain perturb (±8 dB)             — simulates distance/volume variation
  - noise mix at SNR ∈ [10, 25] dB  — uses silence_noise_*.wav from raw/_silence

Aux classes (_silence, _unknown_) are NOT augmented — they have their own
balancing logic in the corpus pipeline.

Only TRAIN-split clips are augmented (no dev/test leakage). The downstream
loader (src/dataset.py:add_train_augmentations) discovers these files at
training time and adds them only to the train batch.

Usage:
    python -m src.audio_augment              # target 1500 per class
    python -m src.audio_augment --target 1200
    python -m src.audio_augment --overwrite  # regenerate everything
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm
from src.dataset import load_splits
from src.features import extract_mfcc

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("audio_augment")

AUX_CLASSES = {"_silence", "_unknown_"}


def time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    import librosa
    return librosa.effects.time_stretch(audio, rate=rate).astype(np.float32)


def pitch_shift(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    import librosa
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps).astype(np.float32)


def apply_gain(audio: np.ndarray, gain_db: float) -> np.ndarray:
    return (audio * (10.0 ** (gain_db / 20.0))).astype(np.float32)


def mix_noise(audio: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise to audio at target SNR (relative to audio's signal power)."""
    sig_pow = float(np.mean(audio.astype(np.float64) ** 2))
    if sig_pow < 1e-9:
        return audio
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    # Match length: random offset crop or pad
    if len(noise) >= len(audio):
        offset = np.random.randint(0, len(noise) - len(audio) + 1)
        noise = noise[offset:offset + len(audio)]
    else:
        noise = np.pad(noise, (0, len(audio) - len(noise)))
    current_noise_pow = float(np.mean(noise.astype(np.float64) ** 2))
    if current_noise_pow < 1e-12:
        return audio
    noise_scaled = noise * float(np.sqrt(target_noise_pow / current_noise_pow))
    return (audio + noise_scaled.astype(np.float32)).clip(-1.0, 1.0)


def pad_or_truncate(audio: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio) >= target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio))).astype(np.float32)


def augment_clip(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    noise_pool: list[np.ndarray],
) -> np.ndarray:
    """Apply a random combo of 2 transforms. Returns float32 of length sr (1 sec)."""
    audio = audio.astype(np.float32)
    transform_choices = ["speed", "pitch", "gain"]
    if noise_pool:
        transform_choices.append("noise")
    transforms = list(rng.choice(transform_choices, size=2, replace=False))

    if "speed" in transforms:
        rate = float(rng.uniform(0.9, 1.1))
        audio = time_stretch(audio, rate)
    if "pitch" in transforms:
        n_steps = float(rng.uniform(-2.0, 2.0))
        audio = pitch_shift(audio, sr, n_steps)
    if "gain" in transforms:
        gain_db = float(rng.uniform(-8.0, 8.0))
        audio = apply_gain(audio, gain_db)
    if "noise" in transforms and noise_pool:
        idx = int(rng.integers(0, len(noise_pool)))
        noise = noise_pool[idx]
        snr_db = float(rng.uniform(10.0, 25.0))
        audio = mix_noise(audio, noise, snr_db)

    audio = pad_or_truncate(audio, sr)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return audio


def npy_to_wav(npy_path: Path, cache_dir: Path, cleaned_dir: Path, raw_dir: Path) -> Path:
    rel = npy_path.relative_to(cache_dir)
    cls_name = rel.parent.name
    wav_name = rel.stem + ".wav"
    cleaned_path = cleaned_dir / cls_name / wav_name
    if cleaned_path.exists():
        return cleaned_path
    return raw_dir / cls_name / wav_name


def load_noise_pool(silence_dir: Path, sr: int, max_files: int = 30) -> list[np.ndarray]:
    """Load silence_noise_*.wav files for noise mixing."""
    if not silence_dir.exists():
        return []
    pool = []
    files = sorted(silence_dir.glob("silence_noise_*.wav"))[:max_files]
    if not files:
        # Fallback: any silence file with sufficient noise content
        files = sorted(silence_dir.glob("silence_*.wav"))[:max_files]
    for wav in files:
        try:
            audio, file_sr = sf.read(str(wav), dtype="float32")
            if file_sr != sr:
                continue
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            pool.append(audio)
        except Exception as exc:
            log.warning(f"failed to load noise {wav.name}: {exc}")
    return pool


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1500,
                        help="Target samples per keyword class (default 1500)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Regenerate even if augmented .npy already exists")
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    root = cfg["corpus_root"]
    cleaned_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", root))
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = cfg["classes"]
    sr = int(cfg["audio"]["sample_rate"])

    train_s, _, _ = load_splits(splits_dir, cache_dir, classes, logger=log)

    by_class: dict[str, list[Path]] = {cls: [] for cls in classes}
    for npy_path, lbl in train_s:
        by_class[classes[lbl]].append(npy_path)

    silence_dir = raw_dir / "_silence"
    noise_pool = load_noise_pool(silence_dir, sr)
    log.info(f"Noise pool: {len(noise_pool)} files loaded from {silence_dir}")

    np_rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)  # also seed legacy RNG used in mix_noise

    total_generated = 0
    total_skipped = 0
    total_failed = 0

    for cls in classes:
        if cls in AUX_CLASSES:
            log.info(f"{cls}: aux class — skipping augmentation")
            continue
        clips = by_class[cls]
        n = len(clips)
        if n == 0:
            log.warning(f"{cls}: no train clips available")
            continue
        if n >= args.target:
            log.info(f"{cls}: {n} >= target {args.target} — skipping")
            continue
        need = args.target - n
        augs_per_orig = (need + n - 1) // n
        log.info(f"{cls}: have {n} train clips, need +{need} ({augs_per_orig} augs/orig)")

        out_cls_dir = cache_dir / cls
        out_cls_dir.mkdir(parents=True, exist_ok=True)

        generated_for_cls = 0
        for npy_path in tqdm(clips, desc=cls, leave=False):
            if generated_for_cls >= need:
                break
            wav_path = npy_to_wav(npy_path, cache_dir, cleaned_dir, raw_dir)
            if not wav_path.exists():
                log.warning(f"WAV missing: {wav_path}")
                continue
            try:
                audio, _file_sr = sf.read(str(wav_path), dtype="float32")
            except Exception as exc:
                log.warning(f"failed to read {wav_path.name}: {exc}")
                continue
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            for k in range(augs_per_orig):
                if generated_for_cls >= need:
                    break
                aug_npy = out_cls_dir / f"{npy_path.stem}_aug{k:02d}.npy"
                if aug_npy.exists() and not args.overwrite:
                    total_skipped += 1
                    generated_for_cls += 1
                    continue
                try:
                    aug_audio = augment_clip(audio, sr, np_rng, noise_pool)
                    feat = extract_mfcc(aug_audio, cfg)
                    np.save(aug_npy, feat)
                    generated_for_cls += 1
                    total_generated += 1
                except Exception as exc:
                    log.warning(f"aug failed {wav_path.name} k={k}: {exc}")
                    total_failed += 1

        log.info(f"  {cls}: generated {generated_for_cls}/{need} (target reached: {n + generated_for_cls})")

    log.info(f"\nDone. generated={total_generated}  skipped_existing={total_skipped}  failed={total_failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
