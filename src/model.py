from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    Conv2D, DepthwiseConv2D, BatchNormalization, ReLU,
    Dropout, GlobalAveragePooling2D, Dense, Softmax,
)


def _ds_block(x: tf.Tensor, filters: int, dropout: float) -> tf.Tensor:
    x = DepthwiseConv2D((3, 3), padding="same")(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(filters, (1, 1), padding="same")(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    if dropout > 0.0:
        x = Dropout(dropout)(x)
    return x


def build_dscnn(
    input_shape: tuple[int, int, int] = (98, 39, 1),
    n_classes: int = 15,
    filters: int = 64,
    n_blocks: int = 5,
    dropout: float = 0.2,
) -> tf.keras.Model:
    """DS-CNN per Zhang et al. (2018) 'Hello Edge'.

    Input:  (batch, 98, 39, 1)
    Output: (batch, n_classes) softmax probabilities
    """
    inp = Input(shape=input_shape)
    x = Conv2D(filters, (10, 4), strides=(2, 2), padding="same")(inp)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    if dropout > 0.0:
        x = Dropout(dropout)(x)
    for _ in range(n_blocks):
        x = _ds_block(x, filters, dropout)
    x = GlobalAveragePooling2D()(x)
    x = Dense(n_classes)(x)
    x = Softmax()(x)
    return Model(inp, x, name="ds_cnn")
