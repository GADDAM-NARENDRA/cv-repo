"""Denoising filters: two linear, two classic non-linear, and the proposed NAAF."""
import cv2
import numpy as np
from skimage.restoration import estimate_sigma

from .noise import estimate_nlf


def gaussian(img, sigma=1.6):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def box(img, k=5):
    return cv2.blur(img, (k, k))


def median(img, k=7):
    return cv2.medianBlur(img, k)


def bilateral(img, d=9, sigma_color=120, sigma_space=7):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def _impulse_repair(img, ratio=4.0):
    """Switching median: only pixels that deviate strongly from their 3x3 median are replaced."""
    med3 = cv2.medianBlur(img, 3).astype(np.float32)
    med5 = cv2.medianBlur(img, 5)
    diff = np.abs(img.astype(np.float32) - med3).max(axis=2)
    sigma = max(float(np.mean(estimate_sigma(img, channel_axis=-1))), 1.0)
    thr = max(ratio * sigma, 35.0)
    hit = diff > thr
    out = img.copy()
    out[hit] = med5[hit]
    return out, hit


def naaf(img, sigma_win=1.2, k=1.0, passes=2, return_info=False):
    """Noise-Aware Adaptive Filter (proposed).

    1. Impulse stage: a switching median repairs only the pixels flagged as hot or
       dead, so the remaining pixels keep their original detail.
    2. Noise stage: the noise level function var(I) = a*I + b is estimated from the
       image itself (no clean reference needed).
    3. Adaptive smoothing: a locally adaptive Wiener (Lee-type) estimator with
       Gaussian windows. Where the local variance is close to the predicted noise
       variance for that brightness (flat skin, lesion interior) the pixel is pulled
       to the local mean; where the local variance is much larger (a real edge)
       the pixel is left almost untouched.
    """
    rep, hit = _impulse_repair(img)
    x = rep.astype(np.float32) / 255.0
    a, b, _, _ = estimate_nlf(x.mean(axis=2))
    for _ in range(passes):
        mu = cv2.GaussianBlur(x, (0, 0), sigma_win)
        m2 = cv2.GaussianBlur(x * x, (0, 0), sigma_win)
        var = np.maximum(m2 - mu * mu, 1e-8)
        noise_var = np.maximum(k * (a * mu + b), 1e-6)
        gain = np.clip((var - noise_var) / var, 0.0, 1.0)
        x = mu + gain * (x - mu)
    res = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    if return_info:
        return res, dict(impulse_fraction=float(hit.mean()), nlf=(float(a), float(b)))
    return res


FILTERS = {
    "none": lambda im: im,
    "gaussian": gaussian,
    "box": box,
    "median": median,
    "bilateral": bilateral,
    "naaf": naaf,
}
LINEAR = {"gaussian", "box"}
