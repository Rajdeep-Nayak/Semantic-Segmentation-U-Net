import numpy as np
import pytest

from carla_seg.drive_infer import DriveSegmenter, path_zone

tf = pytest.importorskip("tensorflow")

from carla_seg.drive_model import IGNORE, N_DRIVE, build_drive_unet, masked_loss  # noqa: E402


def test_path_zone_is_in_front_of_the_car():
    z = path_zone(100, 200)
    assert not z[:50].any()  # nothing in the upper half (sky, far away)
    assert z[80, 100] and not z[80, 5]  # centre bottom yes, far left no


def _scene(road_share_ahead: float, obstacle: int | None = None):
    c = np.zeros((100, 200), np.uint8)
    zone = path_zone(100, 200)
    ys, xs = np.nonzero(zone)
    order = np.argsort(-ys)  # fill from the bottom of the zone upwards
    k = int(len(order) * road_share_ahead)
    c[ys[order[:k]], xs[order[:k]]] = 1
    if obstacle is not None:
        c[60:75, 90:110] = obstacle
    return c


def test_banner_clear_caution_stop():
    assert DriveSegmenter.report(_scene(1.0)).status == "CLEAR"
    assert DriveSegmenter.report(_scene(0.5)).status == "CAUTION"
    assert DriveSegmenter.report(_scene(1.0, obstacle=4)).status == "STOP"  # person ahead
    assert DriveSegmenter.report(_scene(0.1)).status == "STOP"


def test_draw_keeps_size_and_colours_road_green():
    frame = np.full((100, 200, 3), 128, np.uint8)
    out = DriveSegmenter.draw(frame, _scene(1.0), DriveSegmenter.report(_scene(1.0)), show_zone=False)
    assert out.shape == frame.shape and out.dtype == np.uint8
    r, g, b = out[85, 100].astype(int)
    assert g > r and g > b


def test_drive_model_shapes_without_downloading_weights():
    m = build_drive_unet(pretrained=False)
    assert m(np.zeros((1, 192, 320, 3), np.float32)).shape == (1, 192, 320, N_DRIVE)


def test_masked_loss_ignores_unlabelled_pixels():
    y = np.full((1, 4, 4, 1), IGNORE)
    y[0, 0, 0, 0] = 1
    good = tf.one_hot(np.ones((1, 4, 4), int), N_DRIVE) * 20.0
    bad = tf.one_hot(np.zeros((1, 4, 4), int), N_DRIVE) * 20.0
    bad = tf.tensor_scatter_nd_update(bad, [[0, 0, 0]], [good[0, 0, 0]])  # only the labelled pixel is right
    assert abs(float(masked_loss()(y, good)) - float(masked_loss()(y, bad))) < 1e-4


def test_ego_hood_is_not_an_obstacle():
    from carla_seg.drive_infer import remove_ego_hood

    c = np.ones((100, 200), np.uint8)
    c[85:96, 20:180] = 3  # wide flat blob near the bottom: our own bonnet
    c[50:60, 90:110] = 3  # a car ahead
    out = remove_ego_hood(c)
    assert (out[85:96, 20:180] == 0).all()
    assert (out[50:60, 90:110] == 3).all()


def test_close_car_ahead_is_kept():
    from carla_seg.drive_infer import remove_ego_hood

    c = np.ones((100, 200), np.uint8)
    c[55:100, 40:160] = 3  # big car right in front: reaches the bottom but sticks up high
    assert (remove_ego_hood(c)[55:100, 40:160] == 3).all()
