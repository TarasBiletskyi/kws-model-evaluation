from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm


def extract_mfcc(audio: np.ndarray, cfg: dict) -> np.ndarray:
    """Return (98, 39) float32 MFCC+Δ+ΔΔ with per-clip CMVN.

    Pads or truncates audio to clip_samples before extraction.
    Uses center=False to avoid frame-count ambiguity, then pads/truncates
    to exactly n_frames (98) to guarantee a fixed shape.
    """
    sr = cfg["audio"]["sample_rate"]
    clip_len = cfg["audio"]["clip_samples"]
    n_mfcc = cfg["mfcc"]["n_mfcc"]
    n_mels = cfg["mfcc"]["n_mels"]
    n_fft = cfg["mfcc"]["n_fft"]
    win_length = cfg["mfcc"]["win_length"]
    hop_length = cfg["mfcc"]["hop_length"]
    n_frames = cfg["mfcc"]["n_frames"]
    n_features = cfg["mfcc"]["n_features"]

    audio = audio.astype(np.float32)
    if len(audio) < clip_len:
        audio = np.pad(audio, (0, clip_len - len(audio)))
    else:
        audio = audio[:clip_len]

    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=n_mfcc, n_mels=n_mels,
        n_fft=n_fft, win_length=win_length, hop_length=hop_length,
        center=False,
    )  # (n_mfcc, n_raw_frames)

    if mfcc.shape[1] >= 9:
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
    else:
        delta = np.diff(mfcc, axis=1, prepend=mfcc[:, :1])
        delta2 = np.diff(delta, axis=1, prepend=delta[:, :1])

    feat = np.vstack([mfcc, delta, delta2]).T.astype(np.float32)  # (n_raw_frames, 39)

    if feat.shape[0] < n_frames:
        feat = np.pad(feat, ((0, n_frames - feat.shape[0]), (0, 0)))
    else:
        feat = feat[:n_frames]

    mean = feat.mean(axis=0)
    std = feat.std(axis=0) + 1e-8
    feat = (feat - mean) / std

    assert feat.shape == (n_frames, n_features), f"Bad shape: {feat.shape}"
    return feat


def cache_features(
    dataset_dir: Path,
    cache_dir: Path,
    classes: list[str],
    cfg: dict,
    logger: logging.Logger | None = None,
    overwrite: bool = False,
    fallback_dir: Path | None = None,
) -> None:
    """Cache MFCC .npy for all WAV files in dataset_dir/<class>/*.wav.

    If a class directory is absent from dataset_dir (e.g. aux classes _silence,
    _unknown_ which live only in raw/), falls back to fallback_dir/<class>/*.wav.
    Output: cache_dir/<class>/<stem>.npy. Skips existing files (resumable).
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    dataset_dir = Path(dataset_dir)
    cache_dir = Path(cache_dir)
    total, skipped, errors = 0, 0, 0
    for cls in classes:
        cls_dir = dataset_dir / cls
        if not cls_dir.exists():
            if fallback_dir is not None:
                cls_dir = Path(fallback_dir) / cls
                if cls_dir.exists():
                    logger.info(f"Class '{cls}' not in cleaned/; using fallback: {cls_dir}")
                else:
                    logger.warning(f"Class directory not found in cleaned/ or raw/: {cls}")
                    continue
            else:
                logger.warning(f"Class directory not found: {cls_dir}")
                continue
        out_dir = cache_dir / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        wav_files = sorted(cls_dir.glob("*.wav"))
        for wav_path in tqdm(wav_files, desc=cls, leave=False):
            npy_path = out_dir / (wav_path.stem + ".npy")
            if npy_path.exists() and not overwrite:
                skipped += 1
                continue
            try:
                audio, _ = sf.read(wav_path, dtype="float32", always_2d=False)
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                feat = extract_mfcc(audio, cfg)
                np.save(npy_path, feat)
                total += 1
            except Exception as exc:
                logger.error(f"Failed {wav_path}: {exc}")
                errors += 1
    logger.info(f"Cache: {total} written, {skipped} skipped, {errors} errors")


def load_cached(npy_path: Path) -> np.ndarray:
    """Load a cached .npy feature file and validate shape (*, 39)."""
    feat = np.load(npy_path).astype(np.float32)
    if feat.ndim != 2 or feat.shape[1] != 39:
        raise ValueError(f"Unexpected feature shape {feat.shape} in {npy_path}")
    return feat


def build_arg_parser():
    """CLI: `python -m src.features [--classes C ...] [--overwrite]`."""
    import argparse
    parser = argparse.ArgumentParser(description="Cache MFCC features for the corpus")
    parser.add_argument(
        "--classes", nargs="+", default=None,
        help="Only cache these classes (default: all classes in config.yaml)",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Recompute features even if the .npy already exists",
    )
    return parser


if __name__ == "__main__":
    import yaml
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    corpus_root = cfg["corpus_root"]
    dataset_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", corpus_root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", corpus_root))
    cache_dir = Path(cfg["cache_dir"])
    classes = args.classes or cfg["classes"]
    unknown = [c for c in classes if c not in cfg["classes"]]
    if unknown:
        raise SystemExit(f"Unknown classes (not in config.yaml): {unknown}")
    log = logging.getLogger("cache")
    cache_features(
        dataset_dir, cache_dir, classes, cfg, logger=log,
        overwrite=args.overwrite, fallback_dir=raw_dir,
    )
    print("Done. Cache at:", cache_dir.resolve())
