"""K-Means, Mean Shift, Felzenszwalb graph-based and hybrid superpixel segmentation.

Every method returns a label map; `labels_to_object` then decides which labels
belong to the lesion (the darker, more pigmented part of the image).
"""
import cv2
import numpy as np
from skimage.segmentation import felzenszwalb
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth


def to_lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _xy(h, w, scale):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([xx, yy], -1) * (scale / max(h, w))


def kmeans_labels(img, k=3, seed=0):
    lab = to_lab(img)
    f = lab.reshape(-1, 3)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(f)
    return km.labels_.reshape(img.shape[:2])


def meanshift_labels(img, spatial=25.0, quantile=0.12, n_sample=3000, seed=0):
    """Mean shift in joint colour-space (Lab + xy). Modes are found on a random
    pixel sample (for speed) and every pixel is assigned to its nearest mode."""
    h, w = img.shape[:2]
    lab = to_lab(img)
    f = np.concatenate([lab, _xy(h, w, spatial)], -1).reshape(-1, 5)
    rng = np.random.default_rng(seed)
    sub = f[rng.choice(len(f), size=min(n_sample, len(f)), replace=False)]
    bw = estimate_bandwidth(sub, quantile=quantile, random_state=seed)
    ms = MeanShift(bandwidth=bw, bin_seeding=True, min_bin_freq=5).fit(sub)
    c = ms.cluster_centers_
    d = ((f[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    return d.argmin(1).reshape(h, w)


def felzenszwalb_labels(img, scale=400, sigma=0.8, min_size=150):
    return felzenszwalb(img, scale=scale, sigma=sigma, min_size=min_size)


def hybrid_labels(img, scale=60, sigma=0.8, min_size=40, k=2, rad_weight=0.0, seed=0):
    """Proposed hybrid: Felzenszwalb over-segmentation into superpixels, then K-Means
    on superpixel descriptors (mean Lab, Lab std, centroid). Clustering whole
    superpixels instead of single pixels makes the result immune to isolated noisy
    pixels while still following real edges."""
    sp = felzenszwalb(img, scale=scale, sigma=sigma, min_size=min_size)
    lab = to_lab(img)
    h, w = sp.shape
    n = sp.max() + 1
    idx = sp.ravel()
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    feats = []
    for c in range(3):
        v = lab[..., c].ravel().astype(np.float64)
        m = np.bincount(idx, v, n) / cnt
        s = np.sqrt(np.maximum(np.bincount(idx, v * v, n) / cnt - m * m, 0))
        feats += [m, 0.5 * s]
    yy, xx = np.mgrid[0:h, 0:w]
    cx = np.bincount(idx, xx.ravel(), n) / cnt / w
    cy = np.bincount(idx, yy.ravel(), n) / cnt / h
    rad = np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2) * rad_weight  # optional centrality cue (0 = off; tested on the dev split, did not help)
    F = np.stack(feats + [rad], 1)
    km = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(F, sample_weight=cnt)
    return km.labels_[sp]


def labels_to_object(labels, img):
    """Pick lesion labels: area-weighted Otsu split of per-label mean lightness;
    the darker group is the lesion."""
    L = to_lab(img)[..., 0].ravel()
    lab = labels.ravel()
    uniq, inv = np.unique(lab, return_inverse=True)
    if len(uniq) < 2:
        return np.zeros(labels.shape, bool)
    area = np.bincount(inv).astype(np.float64)
    mean = np.bincount(inv, L) / area
    order = np.argsort(mean)
    m, a = mean[order], area[order]
    best, thr = -1, m[0]
    for i in range(1, len(m)):
        w0, w1 = a[:i].sum(), a[i:].sum()
        mu0, mu1 = (m[:i] * a[:i]).sum() / w0, (m[i:] * a[i:]).sum() / w1
        bv = w0 * w1 * (mu0 - mu1) ** 2
        if bv > best:
            best, thr = bv, m[i - 1]
    fg = mean <= thr
    return fg[inv].reshape(labels.shape)


METHODS = {
    "kmeans": kmeans_labels,
    "meanshift": meanshift_labels,
    "felzenszwalb": felzenszwalb_labels,
    "hybrid": hybrid_labels,
}


def segment(img, method):
    labels = METHODS[method](img)
    return labels, labels_to_object(labels, img)
