import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from carla_seg.losses import make_loss, soft_dice_loss  # noqa: E402
from carla_seg.model import build_unet  # noqa: E402


def test_output_is_one_logit_per_class_per_pixel():
    model = build_unet((64, 64, 3), n_classes=13, base_filters=4, depth=3)
    out = model(np.zeros((2, 64, 64, 3), np.float32))
    assert out.shape == (2, 64, 64, 13)


def test_dice_loss_is_zero_for_a_confident_correct_prediction():
    y = np.random.default_rng(0).integers(0, 3, (1, 8, 8, 1))
    logits = tf.one_hot(y[..., 0], 3) * 50.0
    assert float(soft_dice_loss(y, logits, 3)) < 1e-3


def test_one_training_step_lowers_the_loss():
    tf.keras.utils.set_random_seed(0)
    model = build_unet((32, 32, 3), n_classes=3, base_filters=4, depth=2, dropout=0)
    x = np.random.default_rng(0).random((4, 32, 32, 3)).astype(np.float32)
    y = (x[..., :1] * 3).astype(np.int32).clip(0, 2)  # learnable: class from pixel brightness
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-2), loss=make_loss(3))
    first = model.fit(x, y, epochs=1, verbose=0).history["loss"][0]
    last = model.fit(x, y, epochs=15, verbose=0).history["loss"][-1]
    assert last < first
