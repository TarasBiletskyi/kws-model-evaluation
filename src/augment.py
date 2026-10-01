"""Feature-domain augmentation ops — all TF-native for use inside tf.data.map.

All functions accept and return tensors of shape (98, 39) float32.
"""
from __future__ import annotations
import tensorflow as tf


def time_shift(feat: tf.Tensor, max_frames: int = 10) -> tf.Tensor:
    """Shift rows by k ∈ [-max_frames, max_frames] frames, zero-pad edges."""
    shift = tf.random.uniform((), -max_frames, max_frames + 1, dtype=tf.int32)
    n_frames = tf.shape(feat)[0]
    n_feats = tf.shape(feat)[1]
    pad_amount = tf.abs(shift)
    padding = tf.zeros((pad_amount, n_feats), dtype=feat.dtype)

    def _shift_right():
        return tf.concat([padding, feat], axis=0)[:n_frames]

    def _shift_left():
        return tf.concat([feat, padding], axis=0)[-n_frames:]

    return tf.cond(
        shift > 0, _shift_right,
        lambda: tf.cond(shift < 0, _shift_left, lambda: feat)
    )


def add_feature_noise(
    feat: tf.Tensor,
    snr_min_db: float = 5.0,
    snr_max_db: float = 20.0,
) -> tf.Tensor:
    """Add Gaussian noise at random SNR in [snr_min_db, snr_max_db] dB."""
    snr_db = tf.random.uniform((), snr_min_db, snr_max_db)
    signal_power = tf.reduce_mean(tf.square(feat))
    noise_power = signal_power / tf.pow(10.0, snr_db / 10.0)
    noise = tf.random.normal(tf.shape(feat), stddev=tf.sqrt(noise_power + 1e-8))
    return feat + noise


def spec_augment(feat: tf.Tensor, time_max: int = 10, freq_max: int = 8) -> tf.Tensor:
    """Apply one time mask and one frequency mask (Park et al. 2019)."""
    n_frames = tf.shape(feat)[0]
    n_feats = tf.shape(feat)[1]

    t = tf.random.uniform((), 0, time_max, dtype=tf.int32)
    t0 = tf.random.uniform((), 0, tf.maximum(1, n_frames - t), dtype=tf.int32)
    time_mask = tf.concat([
        tf.ones((t0, n_feats), dtype=feat.dtype),
        tf.zeros((t, n_feats), dtype=feat.dtype),
        tf.ones((n_frames - t0 - t, n_feats), dtype=feat.dtype),
    ], axis=0)

    f = tf.random.uniform((), 0, freq_max, dtype=tf.int32)
    f0 = tf.random.uniform((), 0, tf.maximum(1, n_feats - f), dtype=tf.int32)
    freq_mask = tf.concat([
        tf.ones((n_frames, f0), dtype=feat.dtype),
        tf.zeros((n_frames, f), dtype=feat.dtype),
        tf.ones((n_frames, n_feats - f0 - f), dtype=feat.dtype),
    ], axis=1)

    return feat * time_mask * freq_mask


def augment_pipeline(feat: tf.Tensor, cfg: dict) -> tf.Tensor:
    """Apply time shift → noise → SpecAugment in sequence."""
    aug = cfg["augmentation"]
    feat = time_shift(feat, max_frames=aug["time_shift_max_frames"])
    feat = add_feature_noise(feat, snr_min_db=aug["noise_snr_min_db"], snr_max_db=aug["noise_snr_max_db"])
    feat = spec_augment(feat, time_max=aug["time_mask_max_frames"], freq_max=aug["freq_mask_max_bins"])
    return feat
