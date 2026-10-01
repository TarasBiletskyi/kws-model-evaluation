"""Tests for src/aggregate_seeds.py — multi-seed aggregation and significance tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.aggregate_seeds import (
    aggregate,
    best_epoch_from_log,
    load_run,
    mcnemar_exact,
    mean_sd,
    paired_ttest,
    run_names,
)


def test_mean_sd_uses_sample_sd():
    mean, sd = mean_sd([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert sd == 1.0


def test_mean_sd_single_value_has_zero_sd():
    assert mean_sd([0.5]) == (0.5, 0.0)


def test_paired_ttest_reproduces_stored_clean_accuracy_test():
    with_aug = [0.9534883720930233, 0.9460132890365448, 0.9285714285714286]
    no_aug = [0.8995016611295681, 0.8862126245847176, 0.9186046511627907]
    t, p = paired_ttest(with_aug, no_aug)
    assert abs(t - 2.6221) < 1e-3
    assert abs(p - 0.1199) < 1e-3


def test_mcnemar_exact_reproduces_stored_values():
    n = 1204
    a_correct = np.ones(n, dtype=bool)
    b_correct = np.ones(n, dtype=bool)
    b_correct[:83] = False          # b: A correct, B wrong
    a_correct[83:83 + 18] = False   # c: A wrong, B correct
    res = mcnemar_exact(a_correct, b_correct)
    assert res["b"] == 83 and res["c"] == 18
    assert res["p"] == pytest.approx(3.7288e-11, rel=1e-3)


def test_mcnemar_no_discordant_pairs_gives_p_one():
    x = np.array([True, False, True])
    assert mcnemar_exact(x, x)["p"] == 1.0


def test_best_epoch_is_one_indexed_argmin_val_loss(tmp_path):
    log = tmp_path / "training_log_x.csv"
    log.write_text("epoch,accuracy,loss,val_accuracy,val_loss\n0,0.5,1.0,0.5,0.5\n1,0.6,0.8,0.6,0.3\n2,0.7,0.7,0.6,0.4\n", encoding="utf-8")
    assert best_epoch_from_log(log) == 2


def test_run_names_follow_train_convention():
    names = run_names((42, 43, 44))
    assert names == {
        "with_aug": ["with_aug", "with_aug_s43", "with_aug_s44"],
        "no_aug": ["no_aug", "no_aug_s43", "no_aug_s44"],
    }


def test_aggregate_recurses_into_nested_numeric_leaves():
    runs = [{"a": {"x": 1.0, "name": "r1"}}, {"a": {"x": 3.0, "name": "r2"}}]
    agg = aggregate(runs)
    assert agg["a"]["x"]["mean"] == 2.0
    assert agg["a"]["x"]["sd"] == pytest.approx(np.sqrt(2.0))
    assert "name" not in agg["a"]


def _write_minimal_results(results_dir: Path, run: str) -> None:
    tables = results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / f"eval_clean_{run}.json").write_text(json.dumps({
        "accuracy": 0.9, "macro_f1": 0.89, "far_mean": 0.01, "frr_mean": 0.05,
        "per_class_far": {"a": 0.01}, "per_class_frr": {"a": 0.05}, "confusion_matrix": [[1]],
    }), encoding="utf-8")
    (tables / f"quantization_{run}.json").write_text(json.dumps({
        "run": run, "fp32": {"accuracy": 0.9, "macro_f1": 0.89, "weights_kb": 118.9, "file_kb": 532.3},
        "int8": {"accuracy": 0.88, "macro_f1": 0.87, "size_kb": 55.6},
    }), encoding="utf-8")
    (tables / f"noise_eval_{run}.json").write_text(json.dumps({
        "run": run, "seed": 42, "classes": ["a", "_silence"],
        "accuracies": {"0": 0.5, "5": 0.6, "10": 0.7, "15": 0.75, "20": 0.8, "clean": 0.9},
        "n_samples": {"0": 2}, "pred_distributions": {"0": {"_silence": 1, "a": 1}, "clean": {"a": 2}},
    }), encoding="utf-8")
    stream = {"matched_rate": 0.1, "wrong_rate": 0.1, "miss_rate": 0.8, "false_positives_per_minute": 4.0,
              "per_class": {"a": {"n_gt": 1, "matched_rate": 0.1, "miss_rate": 0.9, "false_positives": 2}}}
    (tables / f"streaming_eval_{run}_thr0p30.json").write_text(json.dumps(stream), encoding="utf-8")
    (tables / f"streaming_eval_{run}_warden_thr0p70.json").write_text(json.dumps(stream), encoding="utf-8")
    (tables / f"streaming_eval_{run}_wardenv2_natparams_thr0p30.json").write_text(json.dumps(stream), encoding="utf-8")
    (results_dir / f"training_log_{run}.csv").write_text(
        "epoch,accuracy,loss,val_accuracy,val_loss\n0,0.5,1.0,0.5,0.5\n1,0.6,0.8,0.6,0.3\n", encoding="utf-8")


def test_load_run_collects_all_blocks(tmp_path):
    _write_minimal_results(tmp_path, "with_aug")
    block = load_run(tmp_path, "with_aug")
    assert block["clean_fp32"]["accuracy"] == 0.9
    assert block["int8"]["accuracy"] == 0.88
    assert block["noise_acc"]["clean"] == 0.9
    assert block["noise_silence_share"]["0"] == 0.5
    assert block["stream_natural"]["fp_per_min"] == 4.0
    assert block["stream_warden"]["matched_rate"] == 0.1
    assert block["stream_isolated_natparams"]["matched_rate"] == 0.1
    assert block["per_class_frr"]["a"] == 0.05
    assert block["best_epoch"] == 2
