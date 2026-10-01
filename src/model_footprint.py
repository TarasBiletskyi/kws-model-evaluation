"""Analytic deployment footprint of the DS-CNN: MACs per inference and memory.

Keras side: per-layer multiply-accumulates (Conv2D, DepthwiseConv2D, Dense) and
int8 activation sizes. TFLite side: constant (weight) bytes, largest activation
tensor and the peak "input + output" pair, which is a lower bound of the
TensorFlow Lite Micro tensor arena (scratch buffers and alignment excluded).

Usage:
    python -m src.model_footprint
    python -m src.model_footprint --model results/checkpoints/with_aug/best_model.keras \
        --tflite results/tflite/with_aug_int8.tflite
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense, DepthwiseConv2D

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("model_footprint")

# Zhang et al. (2017), "Hello Edge": memory = 8-bit weights + activations of
# two consecutive layers; Ops = multiplications and additions per inference.
HELLO_EDGE_BUDGETS = {
    "S": {"memory_kb": 80, "mops": 6},
    "M": {"memory_kb": 200, "mops": 20},
    "L": {"memory_kb": 500, "mops": 80},
}


def layer_costs(model: tf.keras.Model) -> list[dict]:
    """Per-layer MACs, parameters and int8 activation size (batch dimension dropped)."""
    costs = []
    for layer in model.layers:
        out_shape = [int(d) for d in layer.output.shape[1:]]
        macs = 0
        if isinstance(layer, DepthwiseConv2D):
            kh, kw = layer.kernel_size
            macs = int(np.prod(out_shape)) * kh * kw
        elif isinstance(layer, Conv2D):
            kh, kw = layer.kernel_size
            cin = int(layer.input.shape[-1])
            macs = int(np.prod(out_shape)) * kh * kw * cin
        elif isinstance(layer, Dense):
            macs = int(layer.input.shape[-1]) * int(layer.units)
        costs.append({
            "layer": layer.name,
            "type": type(layer).__name__,
            "output_shape": out_shape,
            "params": int(layer.count_params()),
            "macs": int(macs),
            "activation_bytes_int8": int(np.prod(out_shape)) if out_shape else 0,
        })
    return costs


def summarize_costs(costs: list[dict]) -> dict:
    return {
        "params_total": int(sum(c["params"] for c in costs)),
        "macs_total": int(sum(c["macs"] for c in costs)),
        "max_activation_bytes_int8": int(max(c["activation_bytes_int8"] for c in costs)),
    }


def tflite_footprint(path: Path) -> dict:
    """Constant bytes, largest activation and peak input+output pair of a .tflite file."""
    path = Path(path)
    interp = tf.lite.Interpreter(
        model_path=str(path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    details = interp.get_tensor_details()
    size = {
        int(d["index"]): int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize
        for d in details if d["shape"].size > 0
    }
    input_idx = {int(d["index"]) for d in interp.get_input_details()}
    try:
        ops = interp._get_ops_details()
    except AttributeError:
        ops = []
    produced = {int(t) for op in ops for t in op["outputs"] if int(t) >= 0}
    consumed = {int(t) for op in ops for t in op["inputs"] if int(t) >= 0}
    activation_idx = produced | input_idx
    # weights/biases: read by an op but produced by none; unnamed tensors that no
    # op reads or writes are the converter's scratch buffers (e.g. im2col).
    constant_bytes = sum(b for i, b in size.items() if i in consumed and i not in activation_idx)
    scratch_bytes = sum(b for i, b in size.items() if i not in consumed and i not in activation_idx)
    largest_activation = max((size[i] for i in activation_idx if i in size), default=0)
    peak = 0
    for op in ops:
        ins = [size.get(int(t), 0) for t in op["inputs"] if int(t) >= 0 and int(t) in activation_idx]
        outs = [size.get(int(t), 0) for t in op["outputs"] if int(t) >= 0]
        peak = max(peak, (max(ins) if ins else 0) + (max(outs) if outs else 0))
    return {
        "file_bytes": path.stat().st_size,
        "constant_bytes": int(constant_bytes),
        "scratch_bytes": int(scratch_bytes),
        "largest_activation_bytes": int(largest_activation),
        "peak_two_tensor_bytes": int(peak),
        "n_ops": len(ops),
        "op_types": sorted({str(op["op_name"]) for op in ops}),
        "n_tensors": len(details),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="results/checkpoints/with_aug/best_model.keras")
    parser.add_argument("--tflite", default="results/tflite/with_aug_int8.tflite")
    parser.add_argument("--out", default="results/tables/model_footprint.json")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    costs = layer_costs(model)
    summary = summarize_costs(costs)
    fp32_weight_bytes = int(model.count_params()) * 4
    tfl = tflite_footprint(Path(args.tflite))
    memory_estimate = tfl["constant_bytes"] + tfl["peak_two_tensor_bytes"]

    payload = {
        "model": args.model,
        "tflite": args.tflite,
        "params": int(model.count_params()),
        "macs_per_inference": summary["macs_total"],
        "max_activation_bytes_int8": summary["max_activation_bytes_int8"],
        "fp32": {"weight_bytes": fp32_weight_bytes, "file_bytes": Path(args.model).stat().st_size},
        "int8": tfl,
        "memory_estimate_bytes_hello_edge_definition": int(memory_estimate),
        "hello_edge_budgets": HELLO_EDGE_BUDGETS,
        "per_layer": costs,
        "note": "peak_two_tensor_bytes is a lower bound of the TFLite Micro arena "
                "(no scratch buffers, no alignment); MACs counted once per multiply-accumulate.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info(f"params={payload['params']} MACs={summary['macs_total']:,} "
             f"largest_act={tfl['largest_activation_bytes']} peak_pair={tfl['peak_two_tensor_bytes']} "
             f"const={tfl['constant_bytes']} file={tfl['file_bytes']} -> {out}")


if __name__ == "__main__":
    main()
