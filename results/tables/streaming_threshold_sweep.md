# Streaming results at different detection thresholds (2026-12-11)

Mean ± SD over seeds 42, 43 and 44. Produced by `python -m src.streaming_threshold_sweep` from the saved streams. Only the threshold changes within a table; the scoring is that of `streaming_eval.py` (end of the window against the event center, ±750 ms).

The article reports the natural-sentence stream at 0.30. That threshold was selected on this same test stream, so the 0.30 row is an optimistic estimate. The other rows show how the result changes with the threshold.

## Natural-sentence stream

1013 keyword events, 92.7 min; hop 100 ms, average over 1000 ms, suppression 1000 ms. At threshold 0.30 the counts equal the published tables for 4 of 6 runs; the other runs differ by at most 2 detections.

| Threshold | Correct % | Wrong % | Missed % | FP/min | Detections | no_aug: correct % | no_aug: FP/min |
|---|---|---|---|---|---|---|---|
| 0.20 | 13.3 ± 1.4 | 24.0 ± 1.8 | 62.7 ± 2.5 | 10.81 ± 1.56 | 1380.3 | 2.7 ± 2.4 | 1.00 ± 1.26 |
| 0.25 | 12.1 ± 1.0 | 15.9 ± 1.2 | 72.0 ± 1.9 | 6.89 ± 1.03 | 922.3 | 1.6 ± 1.1 | 0.53 ± 0.70 |
| 0.30 | 10.0 ± 0.8 | 10.2 ± 1.4 | 79.8 ± 1.2 | 4.20 ± 0.65 | 594.0 | 1.3 ± 0.7 | 0.31 ± 0.46 |
| 0.35 | 7.8 ± 1.0 | 5.8 ± 0.4 | 86.4 ± 1.2 | 2.39 ± 0.32 | 359.3 | 0.9 ± 0.5 | 0.20 ± 0.29 |
| 0.40 | 5.7 ± 1.2 | 3.4 ± 0.5 | 90.9 ± 1.2 | 1.36 ± 0.22 | 217.7 | 0.6 ± 0.5 | 0.10 ± 0.14 |
| 0.45 | 4.0 ± 1.2 | 2.2 ± 0.5 | 93.8 ± 1.6 | 0.72 ± 0.14 | 129.7 | 0.3 ± 0.2 | 0.06 ± 0.07 |
| 0.50 | 2.7 ± 0.5 | 1.6 ± 0.5 | 95.7 ± 1.0 | 0.41 ± 0.04 | 81.7 | 0.3 ± 0.2 | 0.03 ± 0.03 |
| 0.60 | 1.3 ± 0.2 | 0.7 ± 0.3 | 98.0 ± 0.3 | 0.14 ± 0.03 | 33.7 | 0.1 ± 0.1 | 0.01 ± 0.01 |
| 0.70 | 0.7 ± 0.2 | 0.4 ± 0.1 | 98.9 ± 0.2 | 0.09 ± 0.02 | 19.0 | 0.0 ± 0.0 | 0.01 ± 0.01 |
| 0.85 | 0.1 ± 0.1 | 0.1 ± 0.1 | 99.7 ± 0.1 | 0.04 ± 0.02 | 6.3 | 0.0 ± 0.0 | 0.00 ± 0.00 |

## Isolated-clip stream

153 keyword events, 10.0 min; hop 30 ms, average over 500 ms, suppression 1500 ms. At threshold 0.70 the counts equal the published tables for 6 of 6 runs.

| Threshold | Correct % | Wrong % | Missed % | FP/min | Detections | no_aug: correct % | no_aug: FP/min |
|---|---|---|---|---|---|---|---|
| 0.30 | 60.8 ± 2.0 | 33.1 ± 2.5 | 6.1 ± 1.0 | 6.78 ± 1.53 | 211.7 | 24.6 ± 4.4 | 0.50 ± 0.26 |
| 0.50 | 63.4 ± 1.7 | 19.0 ± 2.8 | 17.6 ± 3.6 | 2.66 ± 0.85 | 152.7 | 16.6 ± 2.5 | 0.23 ± 0.06 |
| 0.70 | 59.9 ± 2.3 | 8.1 ± 2.5 | 32.0 ± 4.7 | 1.20 ± 0.36 | 116.0 | 9.4 ± 2.3 | 0.27 ± 0.06 |
| 0.80 | 55.3 ± 2.6 | 4.4 ± 1.6 | 40.3 ± 4.2 | 0.93 ± 0.40 | 100.7 | 7.0 ± 3.3 | 0.30 ± 0.20 |
| 0.90 | 49.2 ± 0.8 | 2.8 ± 0.4 | 47.9 ± 1.0 | 0.60 ± 0.17 | 85.7 | 5.2 ± 3.5 | 0.17 ± 0.06 |
| 0.94 | 45.5 ± 2.1 | 2.2 ± 0.8 | 52.3 ± 2.8 | 0.46 ± 0.12 | 77.7 | 3.9 ± 2.3 | 0.20 ± 0.10 |
| 0.99 | 32.7 ± 6.3 | 0.7 ± 0.7 | 66.7 ± 6.9 | 0.30 ± 0.10 | 54.0 | 2.2 ± 1.6 | 0.07 ± 0.06 |

The columns without a prefix are the model with augmentation (with_aug). Detections is the mean number of detections per run.
