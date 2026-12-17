import numpy as np

from carla_seg.metrics import confusion_matrix, per_class_scores, summarize


def test_perfect_prediction_scores_one():
    y = np.array([[0, 1], [2, 2]])
    s = summarize(confusion_matrix(y, y, 4))
    assert s["pixel_accuracy"] == 1.0 and s["mean_iou"] == 1.0
    assert s["classes_present"] == 3  # class 3 never appears and is left out of the mean


def test_iou_by_hand():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    iou = per_class_scores(confusion_matrix(y_true, y_pred, 2))["iou"]
    assert np.isclose(iou[0], 1 / 2)  # tp=1, fn=1
    assert np.isclose(iou[1], 2 / 3)  # tp=2, fp=1


def test_pixel_accuracy_hides_a_missed_small_class():
    y_true = np.zeros(1000, dtype=int)
    y_true[:10] = 1  # a tiny object, 1 % of pixels
    y_pred = np.zeros(1000, dtype=int)  # model never predicts it
    s = summarize(confusion_matrix(y_true, y_pred, 2))
    assert s["pixel_accuracy"] == 0.99
    assert s["mean_iou"] < 0.5
