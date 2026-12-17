"""U-Net (Ronneberger et al., 2015) for multi-class segmentation, in Keras.

Changes from the 2024 notebook, each a real bug or weakness there:
- The last layer returns logits, and the loss applies softmax. The notebook used a sigmoid
  with sparse categorical cross-entropy: sigmoid scores each class on its own, so the
  scores don't sum to 1, which is the wrong pairing for a pick-one-class-per-pixel task.
- 13 output channels for 13 classes. The notebook built 23, so argmax could pick
  class ids that don't exist.
- Dropout in the bottleneck, where the network has the most parameters.
"""

from __future__ import annotations


def _conv_block(x, filters: int):
    from tensorflow.keras import layers

    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    return x


def build_unet(input_shape=(256, 256, 3), n_classes: int = 13, base_filters: int = 32,
               depth: int = 4, dropout: float = 0.3):
    """Encoder of `depth` down-steps, a bottleneck, and a mirrored decoder with skip connections."""
    import tensorflow as tf
    from tensorflow.keras import layers

    inputs = layers.Input(input_shape)
    x, skips = inputs, []
    for d in range(depth):  # encoder: features double, resolution halves
        x = _conv_block(x, base_filters * 2**d)
        skips.append(x)
        x = layers.MaxPooling2D(2)(x)

    x = _conv_block(x, base_filters * 2**depth)  # bottleneck
    if dropout:
        x = layers.Dropout(dropout)(x)

    for d in reversed(range(depth)):  # decoder: upsample, then join the skip at the same scale
        x = layers.Conv2DTranspose(base_filters * 2**d, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[d]])
        x = _conv_block(x, base_filters * 2**d)

    logits = layers.Conv2D(n_classes, 1, padding="same", name="logits")(x)
    return tf.keras.Model(inputs, logits, name="unet")
