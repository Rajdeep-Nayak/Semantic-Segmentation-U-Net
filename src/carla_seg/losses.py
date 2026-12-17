"""Loss = cross-entropy + soft Dice.

Cross-entropy is averaged over pixels, so the road and sky dominate it. Soft Dice is
averaged over classes, so small classes (pedestrians, poles, signs) count as much as
the road. Using both trains stably and lifts the small classes.
"""

from __future__ import annotations


def soft_dice_loss(y_true, logits, n_classes: int, eps: float = 1.0):
    import tensorflow as tf

    probs = tf.nn.softmax(logits, axis=-1)
    onehot = tf.one_hot(tf.squeeze(tf.cast(y_true, tf.int32), -1), n_classes)
    axes = (0, 1, 2)  # sum over batch and pixels, keep classes
    inter = tf.reduce_sum(probs * onehot, axes)
    denom = tf.reduce_sum(probs + onehot, axes)
    dice = (2.0 * inter + eps) / (denom + eps)
    present = tf.cast(tf.reduce_sum(onehot, axes) > 0, tf.float32)  # skip classes absent in the batch
    return 1.0 - tf.reduce_sum(dice * present) / tf.maximum(tf.reduce_sum(present), 1.0)


def make_loss(n_classes: int, dice_weight: float = 1.0):
    import tensorflow as tf

    ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    def loss(y_true, logits):
        return ce(y_true, logits) + dice_weight * soft_dice_loss(y_true, logits, n_classes)

    loss.__name__ = "ce_plus_dice"
    return loss
