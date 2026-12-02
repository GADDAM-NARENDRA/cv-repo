"""Loading and resizing the ISIC 2018 Task 1 validation images."""
from pathlib import Path
import cv2
import numpy as np

MAX_SIDE = 256  # all experiments run at this working resolution


def _resize(img, max_side, interp):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def list_pairs(data_dir):
    """Return sorted (image_path, mask_path) pairs."""
    data_dir = Path(data_dir)
    img_dir = data_dir / "ISIC2018_Task1-2_Validation_Input"
    gt_dir = data_dir / "ISIC2018_Task1_Validation_GroundTruth"
    pairs = []
    for p in sorted(img_dir.glob("ISIC_*.jpg")):
        m = gt_dir / f"{p.stem}_segmentation.png"
        if m.exists():
            pairs.append((p, m))
    if not pairs:
        raise FileNotFoundError(f"No images found under {data_dir}. Run scripts/download_data.py first.")
    return pairs


def load_cached(data_dir, cache_file, max_side=MAX_SIDE):
    """Load all images at working resolution, caching them in one .npz file."""
    cache_file = Path(cache_file)
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=True)
        return list(z["ids"]), list(z["imgs"]), list(z["masks"])
    ids, imgs, masks = [], [], []
    for ip, mp in list_pairs(data_dir):
        img = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        img = _resize(img, max_side, cv2.INTER_AREA)
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        m = _resize(m, max_side, cv2.INTER_NEAREST) > 127
        if m.shape != img.shape[:2]:
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ids.append(ip.stem); imgs.append(img); masks.append(m)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, ids=np.array(ids), imgs=np.array(imgs, dtype=object),
                        masks=np.array(masks, dtype=object))
    return ids, imgs, masks
