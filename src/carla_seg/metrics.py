"""Segmentation metrics from a confusion matrix (NumPy only, so they are easy to test).

Why not pixel accuracy alone: road, sky and the car hood cover most pixels, so a model
can reach ~97 % pixel accuracy while missing pedestrians and traffic signs entirely.
Mean IoU over classes treats a 200-pixel pedestrian the same as the road.
"""

from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class, counts of pixels."""
    y_true = np.asarray(y_true).astype(np.int64).ravel()
    y_pred = np.asarray(y_pred).astype(np.int64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same number of pixels")
    valid = (y_true >= 0) & (y_true < n_classes)
    idx = n_classes * y_true[valid] + y_pred[valid]
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def per_class_scores(cm: np.ndarray) -> dict[str, np.ndarray]:
    """IoU, precision, recall and Dice per class.

    A class that appears in neither the labels nor the predictions gets NaN, not 0,
    so it does not drag the mean down (the 2024 notebook averaged in those zeros).
    """
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        dice = 2 * tp / (2 * tp + fp + fn)
    support = cm.sum(axis=1)
    return {"iou": iou, "precision": precision, "recall": recall, "dice": dice, "support": support}


def summarize(cm: np.ndarray) -> dict[str, float]:
    s = per_class_scores(cm)
    present = s["support"] > 0  # classes that exist in the ground truth
    return {
        "pixel_accuracy": float(np.trace(cm) / cm.sum()),
        "mean_iou": float(np.nanmean(s["iou"][present])),
        "mean_dice": float(np.nanmean(s["dice"][present])),
        "classes_present": int(present.sum()),
    }
