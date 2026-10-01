import numpy as np
import pytest
from src.train import build_arg_parser, resolve_run_name, resolve_seed, build_train_samples


def test_run_name_without_seed_override_unchanged():
    assert resolve_run_name(True, None) == "with_aug"
    assert resolve_run_name(False, None) == "no_aug"


def test_run_name_with_seed_override_suffixed():
    assert resolve_run_name(True, 43) == "with_aug_s43"
    assert resolve_run_name(False, 44) == "no_aug_s44"


def test_resolve_seed_defaults_to_config():
    cfg = {"training": {"seed": 42}}
    assert resolve_seed(cfg, None) == 42


def test_resolve_seed_override_wins():
    cfg = {"training": {"seed": 42}}
    assert resolve_seed(cfg, 43) == 43


def test_parser_seed_defaults_to_none():
    args = build_arg_parser().parse_args(["--augment"])
    assert args.augment is True
    assert args.seed is None


def test_parser_seed_override():
    args = build_arg_parser().parse_args(["--no-augment", "--seed", "43"])
    assert args.no_augment is True
    assert args.seed == 43


def test_parser_requires_regime_flag():
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--seed", "43"])


def test_train_samples_augmented_only_for_with_aug(tmp_path):
    cache = tmp_path / "mfcc"
    cls_dir = cache / "так"
    cls_dir.mkdir(parents=True)
    orig = cls_dir / "clip0.npy"
    aug = cls_dir / "clip0_aug00.npy"
    np.save(orig, np.zeros((98, 39), dtype=np.float32))
    np.save(aug, np.zeros((98, 39), dtype=np.float32))
    train_s = [(orig, 0)]

    with_aug = build_train_samples(train_s, True, cache, ["так"])
    no_aug = build_train_samples(train_s, False, cache, ["так"])

    assert len(with_aug) == 2, "with_aug regime must include audio augmentations"
    assert len(no_aug) == 1, "no_aug regime must train on originals only"
