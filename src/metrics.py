import numpy as np

from scipy import ndimage
from medpy.metric.binary import hd95

def dice_score(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    intersection = np.logical_and(
        prediction, target
    ).sum()

    denominator = prediction.sum() + target.sum()

    if denominator == 0:
        return 1.0

    return float(2 * intersection / denominator)

def hausdorff95(prediction, target, spacing):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    if not prediction.any() and not target.any():
        return 0.0

    if not prediction.any() or not target.any():
        return np.nan

    return float(
        hd95(
            prediction,
            target,
            voxelspacing=spacing,
            connectivity=1
        )
    )

def lesion_metrics(prediction, target):

    structure = ndimage.generate_binary_structure(
        3, 3
    )

    pred_labels, n_pred = ndimage.label(
        prediction, structure=structure
    )

    gt_labels, n_gt = ndimage.label(
        target, structure=structure
    )

    matched_pred = np.unique(
        pred_labels[target.astype(bool)]
    )

    matched_gt = np.unique(
        gt_labels[prediction.astype(bool)]
    )

    matched_pred = matched_pred[matched_pred != 0]
    matched_gt = matched_gt[matched_gt != 0]

    precision = (
        len(matched_pred) / n_pred
        if n_pred > 0 else float(n_gt == 0)
    )

    recall = (
        len(matched_gt) / n_gt
        if n_gt > 0 else np.nan
    )

    return {
        "lesion_precision": precision,
        "lesion_recall": recall,
        "predicted_lesions": n_pred,
        "ground_truth_lesions": n_gt,
        "lesion_count_error": n_pred - n_gt,
        "absolute_lesion_count_error": abs(n_pred - n_gt)
    }

def evaluate_patient(prediction, labels, spacing):

    if prediction.shape != labels.shape:
        raise ValueError("Prediction and target shape mismatch")

    valid = labels != 2

    prediction = prediction.astype(bool) & valid
    target = labels == 1

    metrics = {
        "dice": dice_score(prediction, target),
        "hd95": hausdorff95(
            prediction, target, spacing
        )
    }

    metrics.update(
        lesion_metrics(prediction, target)
    )

    return metrics