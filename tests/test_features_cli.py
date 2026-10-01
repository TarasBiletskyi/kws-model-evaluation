"""Tests for the src/features.py command-line options."""
from __future__ import annotations

from src.features import build_arg_parser


def test_defaults_cache_all_classes_without_overwrite():
    args = build_arg_parser().parse_args([])
    assert args.classes is None
    assert args.overwrite is False


def test_classes_and_overwrite_flags():
    args = build_arg_parser().parse_args(["--classes", "_silence", "так", "--overwrite"])
    assert args.classes == ["_silence", "так"]
    assert args.overwrite is True
