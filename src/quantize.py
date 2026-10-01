"""Post-training int8 quantization via TFLite Converter.

Usage:
    python src/quantize.py --model results/checkpoints/with_aug/best_model.keras
    python src/quantize.py --model results/checkpoints/no_aug/best_model.keras
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import yaml
import tensorflow as tf
from sklearn.metrics import f1_score
from src.dataset import load_splits
from src.evaluate import evaluate_model
from src.features import load_cached

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("quantize")


def convert_to_tflite_int8(
    model: tf.keras.Model,
    representative_samples: list[np.ndarray],
    output_path: Path,
) -> None:
    """PTQ int8 conversion with representative dataset for calibration."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_dataset_gen():
        for sample in representative_samples:
            yield [sample[np.newaxis, :, :, np.newaxis].astype(np.float32)]

    converter.representative_dataset = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    log.info("Converting to TFLite int8...")
    tflite_model = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)
    log.info(f"Saved {output_path} ({len(tflite_model)/1024:.1f} KB)")


def eval_tflite(
    tflite_path: Path,
    test_samples: list[tuple[Path, int]],
    classes: list[str],
) -> dict:
    """Evaluate TFLite int8 model accuracy using TFLite Interpreter."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    in_scale, in_zp = inp_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    y_true_list, y_pred_list = [], []
    for npy_path, label in test_samples:
        feat = load_cached(npy_path)
        x = feat[np.newaxis, :, :, np.newaxis].astype(np.float32)
        x_int8 = (x / in_scale + in_zp).astype(np.int8)
        interpreter.set_tensor(inp_det["index"], x_int8)
        interpreter.invoke()
        out_int8 = interpreter.get_tensor(out_det["index"])
        probs = (out_int8.astype(np.float32) - out_zp) * out_scale
        y_pred_list.append(int(probs.argmax()))
        y_true_list.append(int(label))

    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "size_kb": tflite_path.stat().st_size / 1024,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))

    root = cfg["corpus_root"]
    splits_dir = Path(cfg["splits_dir"].replace("{corpus_root}", root))
    cache_dir = Path(cfg["cache_dir"])
    classes = cfg["classes"]
    results_dir = Path(cfg["results_dir"])
    n_rep = cfg["quantization"]["n_representative_samples"]
    batch_size = cfg["training"]["batch_size"]

    train_s, _, test_s = load_splits(splits_dir, cache_dir, classes, logger=log)

    rng = np.random.default_rng(42)
    rep_idx = rng.choice(len(train_s), size=min(n_rep, len(train_s)), replace=False)
    representative_samples = [load_cached(train_s[i][0]) for i in rep_idx]

    run_name = Path(args.model).parent.name
    tflite_path = results_dir / "tflite" / f"{run_name}_int8.tflite"

    model = tf.keras.models.load_model(args.model)
    convert_to_tflite_int8(model, representative_samples, tflite_path)

    log.info("Evaluating fp32 model on test set...")
    fp32 = evaluate_model(model, test_s, classes, batch_size=batch_size)
    fp32_weights_kb = sum(v.numpy().nbytes for v in model.variables) / 1024
    fp32_file_kb = Path(args.model).stat().st_size / 1024

    log.info("Evaluating int8 TFLite model...")
    int8 = eval_tflite(tflite_path, test_s, classes)

    print(f"\nQuantization — {run_name}:")
    print(f"{'Metric':<25} {'fp32':>10} {'int8':>10}")
    print("-" * 47)
    print(f"{'Accuracy':<25} {fp32['accuracy']:>10.4f} {int8['accuracy']:>10.4f}")
    print(f"{'Macro F1':<25} {fp32['macro_f1']:>10.4f} {int8['macro_f1']:>10.4f}")
    print(f"{'Weights only (KB)':<25} {fp32_weights_kb:>10.1f} {int8['size_kb']:>10.1f}")
    print(f"{'On-disk file (KB)':<25} {fp32_file_kb:>10.1f} {int8['size_kb']:>10.1f}")

    summary = {
        "run": run_name,
        "fp32": {
            "accuracy": fp32["accuracy"],
            "macro_f1": fp32["macro_f1"],
            "weights_kb": fp32_weights_kb,
            "file_kb": fp32_file_kb,
        },
        "int8": int8,
    }
    out_path = results_dir / "tables" / f"quantization_{run_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")
