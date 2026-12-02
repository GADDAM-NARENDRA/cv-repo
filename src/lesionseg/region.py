"""Region growing refinement and connected component cleaning."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .segmentation import to_lab


def _largest_central(mask):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return mask.astype(bool)
    h, w = mask.shape
    d = np.hypot((cent[1:, 0] - w / 2) / w, (cent[1:, 1] - h / 2) / h)
    score = stats[1:, cv2.CC_STAT_AREA] * np.exp(-(d ** 2) / (2 * 0.25 ** 2))
    return lab == (1 + int(score.argmax()))


def region_grow(img, init_mask, k=3.0, band=15, max_iter=300, core_erode=7, smooth_sigma=1.0):
    """Competitive seeded region growing in Lab space.

    * Seeds: the eroded core of the initial mask (pixels we are confident about).
    * Background model: pixels well outside the initial mask (beyond a safety band).
    * The region grows one 8-connected ring at a time. A candidate pixel joins when
      (i) its colour is closer to the current lesion mean than to the background
      mean and (ii) its distance to the lesion mean is below mean + k*std of the
      seed distances. The lesion mean is updated after every ring.
    * Growth is confined to a band around the initial mask so it cannot run into
      dark corners far from the lesion. Because seeds come from the core, pixels of
      the initial mask that do not match the lesion colour are dropped, so the
      step can both expand and shrink the initial result.
    Features are computed on a lightly smoothed Lab image so that single noisy
    pixels do not create ragged borders.
    """
    init = init_mask.astype(np.uint8)
    if init.sum() == 0:
        return init_mask.astype(bool)
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    seed = cv2.erode(init, ell(core_erode // 2)).astype(bool)
    if seed.sum() < 20:
        seed = init.astype(bool)
    lab = to_lab(img).astype(np.float32)
    if smooth_sigma:
        lab = cv2.GaussianBlur(lab, (0, 0), smooth_sigma)
    lab[..., 0] *= 1.5  # lightness is the most reliable cue for pigmented lesions
    allowed = cv2.dilate(init, ell(band)).astype(bool)
    bg = ~cv2.dilate(init, ell(band // 2 + 1)).astype(bool)
    mu_bg = lab[bg].mean(0) if bg.sum() > 50 else None
    mu = lab[seed].mean(0)
    d_seed = np.linalg.norm(lab[seed] - mu, axis=1)
    tau = d_seed.mean() + k * d_seed.std()
    region = seed.copy()
    k8 = np.ones((3, 3), np.uint8)
    for _ in range(max_iter):
        ring = cv2.dilate(region.astype(np.uint8), k8).astype(bool) & ~region & allowed
        if not ring.any():
            break
        f = lab[ring]
        d_fg = np.linalg.norm(f - mu, axis=1)
        ok = d_fg < tau
        if mu_bg is not None:
            ok &= d_fg < np.linalg.norm(f - mu_bg, axis=1)
        if not ok.any():
            break
        acc = np.zeros_like(region)
        acc[ring] = ok
        region |= acc
        mu = lab[region].mean(0)  # running region statistics
    return region


def refine(img, mask):
    """Full region-based stage: CCA pre-clean -> region growing -> CCA final clean."""
    pre, _ = cca_clean(mask, smooth=0)
    grown = region_grow(img, pre)
    out, info = cca_clean(grown)
    return out, info


def cca_clean(mask, min_frac=0.005, keep_ratio=0.25, smooth=5):
    """Connected component analysis: drop blobs smaller than `min_frac` of the image,
    keep the main (large and central) lesion plus any other component at least
    `keep_ratio` of its size, fill holes and smooth the outline."""
    m = mask.astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return mask.astype(bool), dict(n_before=0, n_after=0)
    h, w = m.shape
    area = stats[1:, cv2.CC_STAT_AREA]
    big = area >= min_frac * h * w
    if not big.any():
        return np.zeros_like(mask, bool), dict(n_before=n - 1, n_after=0)
    d = np.hypot((cent[1:, 0] - w / 2) / w, (cent[1:, 1] - h / 2) / h)
    score = np.where(big, area * np.exp(-(d ** 2) / (2 * 0.25 ** 2)), -1)
    main = int(score.argmax())
    keep = big & (area >= keep_ratio * area[main])
    # components glued to the image border far from the centre are usually vignetting
    touches = (stats[1:, cv2.CC_STAT_LEFT] == 0) | (stats[1:, cv2.CC_STAT_TOP] == 0) | \
              (stats[1:, cv2.CC_STAT_LEFT] + stats[1:, cv2.CC_STAT_WIDTH] == w) | \
              (stats[1:, cv2.CC_STAT_TOP] + stats[1:, cv2.CC_STAT_HEIGHT] == h)
    keep &= ~(touches & (d > 0.3))
    keep[main] = True
    out = np.isin(lab, np.where(keep)[0] + 1)
    out = ndi.binary_fill_holes(out)
    if smooth:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth, smooth))
        out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, ker)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, ker).astype(bool)
    return out, dict(n_before=int(n - 1), n_after=int(keep.sum()))
