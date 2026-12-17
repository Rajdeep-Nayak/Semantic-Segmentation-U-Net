"""Fast U-Net for the web demo: a MobileNetV2 encoder (pretrained on ImageNet) with a U-Net decoder.

The from-scratch U-Net in model.py has ~8.6 M parameters and runs at full width at every scale,
which is slow on a CPU. For a website that segments uploaded videos frame by frame, the encoder
is swapped for MobileNetV2 (depthwise-separable convolutions, ~2 M parameters in the part used).
The decoder is the same idea as the paper: upsample, concatenate the encoder features at the
same scale (skip connection), convolve.

Classes predicted (the "where can the car go" view):
    0 background   buildings, vegetation, sky, poles, signs
    1 drivable     road surface (and lane markings)
    2 off-road     sidewalk, terrain: ground the car must not drive on
    3 vehicle      car, truck, bus, train, motorcycle, bicycle
    4 person       pedestrian, rider
Pixels labelled 255 are ignored in the loss and the metrics.
"""

from __future__ import annotations

DRIVE_CLASSES = ("Background", "Drivable road", "Off-road", "Vehicle", "Person")
N_DRIVE = len(DRIVE_CLASSES)
IGNORE = 255
INPUT_SHAPE = (192, 320, 3)  # 16:9-ish, divisible by 32

# encoder layers whose outputs feed the decoder, from 1/2 to 1/16 resolution
SKIP_LAYERS = ("block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu")


def _up(x, filters: int):
    from tensorflow.keras import layers

    x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    return layers.ReLU()(x)


def _conv(x, filters: int):
    from tensorflow.keras import layers

    x = layers.SeparableConv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    return layers.ReLU()(x)


def build_drive_unet(input_shape=INPUT_SHAPE, n_classes: int = N_DRIVE, pretrained: bool = True):
    """Input: RGB image with values 0..255 (float). Output: logits, one per class per pixel."""
    import tensorflow as tf
    from tensorflow.keras import layers

    inputs = layers.Input(input_shape)
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # MobileNetV2 expects -1..1
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False,
                                             weights="imagenet" if pretrained else None)
    # Keep the pretrained BatchNorm statistics frozen (Keras 3 runs a non-trainable BN layer in inference
    # mode). Fine-tuning them with batches of 16 made train-mode and inference-mode outputs disagree:
    # 0.61 vs 0.08 validation mean IoU after the first epoch.
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    encoder = tf.keras.Model(base.input, [base.get_layer(n).output for n in SKIP_LAYERS]
                             + [base.get_layer("block_16_project").output], name="encoder")
    *skips, x = encoder(x)

    for skip, filters in zip(reversed(skips), (192, 96, 64, 48), strict=True):
        x = _up(x, filters)
        x = layers.Concatenate()([x, skip])
        x = _conv(x, filters)
    x = _up(x, 32)  # back to full resolution
    x = _conv(x, 32)
    logits = layers.Conv2D(n_classes, 1, padding="same", name="logits")(x)
    return tf.keras.Model(inputs, logits, name="drive_unet")


def masked_loss(n_classes: int = N_DRIVE, dice_weight: float = 0.5):
    """Cross-entropy + soft Dice, skipping pixels labelled IGNORE."""
    import tensorflow as tf

    def loss(y_true, logits):
        y = tf.cast(tf.squeeze(y_true, -1), tf.int32)
        valid = tf.cast(tf.not_equal(y, IGNORE), tf.float32)
        y = tf.where(y == IGNORE, 0, y)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)
        ce = tf.reduce_sum(ce * valid) / tf.maximum(tf.reduce_sum(valid), 1.0)

        probs = tf.nn.softmax(logits) * valid[..., None]
        onehot = tf.one_hot(y, n_classes) * valid[..., None]
        inter = tf.reduce_sum(probs * onehot, (0, 1, 2))
        denom = tf.reduce_sum(probs + onehot, (0, 1, 2))
        present = tf.cast(tf.reduce_sum(onehot, (0, 1, 2)) > 0, tf.float32)
        dice = (2 * inter + 1.0) / (denom + 1.0)
        dice_loss = 1 - tf.reduce_sum(dice * present) / tf.maximum(tf.reduce_sum(present), 1.0)
        return ce + dice_weight * dice_loss

    loss.__name__ = "masked_ce_dice"
    return loss
