"""Physically motivated low-light smartphone noise model and noise analysis tools.

The degradation follows the usual camera pipeline: the scene is darkened by an
under-exposure factor, photons arrive with Poisson statistics, the sensor adds
Gaussian read noise, the phone applies digital gain to restore brightness, a few
pixels are stuck (hot/dead), and the result is saved as a compressed JPEG.
"""
import cv2
import numpy as np

DEFAULT = dict(exposure=0.08, full_well=500.0, read_sigma=0.003, impulse=0.004, jpeg_q=70)


def simulate_low_light(img, rng, exposure=0.08, full_well=500.0, read_sigma=0.003,
                       impulse=0.004, jpeg_q=70):
    """Degrade a clean uint8 RGB image. Returns a uint8 RGB image."""
    x = (img.astype(np.float64) / 255.0) ** 2.2           # undo display gamma -> linear light
    x = x * exposure                                      # under-exposure
    x = rng.poisson(x * full_well) / full_well            # photon shot noise (signal dependent)
    x = x + rng.normal(0.0, read_sigma, x.shape)          # sensor read noise (signal independent)
    x = np.clip(x / exposure, 0, 1)                       # digital gain amplifies both terms
    y = (x ** (1 / 2.2) * 255.0).round().astype(np.uint8)
    if impulse > 0:                                       # hot / dead pixels
        u = rng.random(y.shape[:2])
        y[u < impulse / 2] = 0
        y[u > 1 - impulse / 2] = 255
    if jpeg_q is not None:                                # lossy compression on the phone
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(y, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
        y = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return y


def estimate_nlf(gray, block=8, bins=12):
    """Estimate a noise level function var(I) = a*I + b from one noisy image.

    The high-frequency residual (image minus a 3x3 median) is used as a proxy for
    noise. In each intensity bin the 20th percentile of block variances is kept so
    that textured blocks (edges, hair) do not inflate the estimate.
    Intensities are in [0, 1]. Returns (a, b, bin_means, bin_vars).
    """
    g = gray.astype(np.float32)
    res = g - cv2.medianBlur((g * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
    h, w = g.shape
    H, W = h // block * block, w // block * block
    gm = g[:H, :W].reshape(H // block, block, W // block, block).mean(axis=(1, 3)).ravel()
    rv = res[:H, :W].reshape(H // block, block, W // block, block).var(axis=(1, 3)).ravel()
    rv = rv * 2.2  # the median residual removes part of the noise; empirical correction factor
    edges = np.quantile(gm, np.linspace(0.02, 0.98, bins + 1))
    mus, vs = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (gm >= lo) & (gm < hi)
        if sel.sum() >= 5:
            mus.append(gm[sel].mean()); vs.append(np.percentile(rv[sel], 20))
    mus, vs = np.array(mus), np.array(vs)
    if len(mus) >= 2:
        a, b = np.polyfit(mus, vs, 1)
    else:
        a, b = 0.0, float(vs.mean()) if len(vs) else 1e-4
    # a may be slightly negative after gamma encoding; only keep the model positive on [0,1]
    if b <= 0 or a + b <= 0:
        a, b = 0.0, max(float(np.median(vs)) if len(vs) else 1e-4, 1e-6)
    return a, b, mus, vs
