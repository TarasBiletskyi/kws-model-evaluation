"""Audit the MFCC feature cache against the corpus WAV files.

The cache (`cache/mfcc/<class>/<stem>.npy`) is resumable: `cache_features`
skips files that already exist. If corpus WAVs are regenerated under the same
names, the cached features silently go stale. This script recomputes the
features from the WAVs and reports, per class:

  orphans  — .npy files with no WAV of that name
  missing  — WAVs with no cached .npy
  stale    — cached features that differ from a fresh extraction

Usage:
    python -m src.cache_audit --classes _silence --label pre_fix
    python -m src.cache_audit --label all_classes          # every class (slow)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from src.features import extract_mfcc

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("cache_audit")

SPLITS = ("train", "dev", "test")


def audit_class(wav_dir: Path, cache_cls_dir: Path, cfg: dict, atol: float = 1e-4) -> dict:
    """Compare every cached .npy in `cache_cls_dir` with features recomputed from `wav_dir`."""
    wav_dir, cache_cls_dir = Path(wav_dir), Path(cache_cls_dir)
    wav_stems = {p.stem for p in wav_dir.glob("*.wav")}
    npy_stems = {p.stem for p in cache_cls_dir.glob("*.npy")}
    common = sorted(wav_stems & npy_stems)

    stale: list[str] = []
    for stem in common:
        audio, _ = sf.read(str(wav_dir / f"{stem}.wav"), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        fresh = extract_mfcc(audio, cfg)
        cached = np.load(cache_cls_dir / f"{stem}.npy")
        if cached.shape != fresh.shape or not np.allclose(cached, fresh, atol=atol):
            stale.append(stem)

    return {
        "n_wav": len(wav_stems),
        "n_npy": len(npy_stems),
        "checked": len(common),
        "orphans": sorted(npy_stems - wav_stems),
        "missing": sorted(wav_stems - npy_stems),
        "stale": stale,
    }


def count_by_split(stems: list[str], splits_dir: Path, cls: str) -> dict[str, int]:
    """Count how many of `stems` are listed in each split file of class `cls`."""
    listed: dict[str, str] = {}
    for split in SPLITS:
        txt = Path(splits_dir) / cls / f"{split}.txt"
        if not txt.exists():
            continue
        for line in txt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                listed[Path(line).stem] = split
    counts = {split: 0 for split in SPLITS}
    counts["unlisted"] = 0
    for stem in stems:
        counts[listed.get(stem, "unlisted")] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", default=None, help="Classes to audit (default: all)")
    parser.add_argument("--label", default="audit", help="Suffix of the output JSON")
    args = parser.parse_args()

    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    root = cfg["corpus_root"]
    cleaned_dir = Path(cfg["dataset_dir"].replace("{corpus_root}", root))
    raw_dir = Path(cfg["raw_dir"].replace("{corpus_root}", root))
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = args.classes or cfg["classes"]

    report: dict[str, dict] = {}
    for cls in classes:
        wav_dir = cleaned_dir / cls if (cleaned_dir / cls).exists() else raw_dir / cls
        res = audit_class(wav_dir, cache_dir / cls, cfg)
        res["wav_dir"] = str(wav_dir)
        res["stale_by_split"] = count_by_split(res["stale"], splits_dir, cls)
        res["orphans_by_split"] = count_by_split(res["orphans"], splits_dir, cls)
        report[cls] = res
        log.info(
            f"{cls}: wav={res['n_wav']} npy={res['n_npy']} checked={res['checked']} "
            f"orphans={len(res['orphans'])} missing={len(res['missing'])} "
            f"stale={len(res['stale'])} {res['stale_by_split']}"
        )

    out = Path(cfg["results_dir"]) / "tables" / f"cache_audit_{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(f"Written: {out}")


if __name__ == "__main__":
    main()
