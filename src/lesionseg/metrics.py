"""Region and boundary metrics for binary masks."""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def confusion(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = np.logical_and(pred, gt).sum(); fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum(); tn = np.logical_and(~pred, ~gt).sum()
    return tp, fp, fn, tn


def iou(pred, gt):
    tp, fp, fn, _ = confusion(pred, gt)
    return tp / (tp + fp + fn) if tp + fp + fn else 1.0


def dice(pred, gt):
    tp, fp, fn, _ = confusion(pred, gt)
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def pixel_accuracy(pred, gt):
    tp, fp, fn, tn = confusion(pred, gt)
    return (tp + tn) / (tp + fp + fn + tn)


def _boundary(m):
    m = m.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)


def boundary_f(pred, gt, tol=3):
    """Boundary F-score: contour pixels are matched if they lie within `tol` pixels."""
    bp, bg = _boundary(pred), _boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    bg_d = cv2.dilate(bg.astype(np.uint8), k).astype(bool)
    bp_d = cv2.dilate(bp.astype(np.uint8), k).astype(bool)
    prec = (bp & bg_d).sum() / bp.sum()
    rec = (bg & bp_d).sum() / bg.sum()
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def all_metrics(pred, gt):
    return dict(iou=iou(pred, gt), dice=dice(pred, gt), pix_acc=pixel_accuracy(pred, gt),
                bf_score=boundary_f(pred, gt))


def psnr_ssim(clean, test):
    return (peak_signal_noise_ratio(clean, test, data_range=255),
            structural_similarity(clean, test, channel_axis=-1, data_range=255))
