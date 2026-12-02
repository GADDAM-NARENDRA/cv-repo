#!/usr/bin/env python
"""End-to-end experiment runner for the low-light lesion segmentation study.

Usage:
    python scripts/download_data.py          # once, ~240 MB
    python run_all.py --workers 3            # writes everything into results/

Images 1-20 (sorted by ISIC id) are the development split used for choosing
parameters; images 21-100 are the test split on which every number is reported.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.restoration import estimate_sigma
from skimage.segmentation import mark_boundaries

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from lesionseg import data, filters, metrics, noise, region, segmentation as seg  # noqa: E402

FIG = ROOT / "results" / "figures"
MET = ROOT / "results" / "metrics"
N_DEV = 20
FILTER_ORDER = ["none", "gaussian", "box", "median", "bilateral", "naaf"]
METHOD_ORDER = ["kmeans", "meanshift", "felzenszwalb", "hybrid"]
NICE = {"none": "No filter", "gaussian": "Gaussian", "box": "Box (mean)", "median": "Median",
        "bilateral": "Bilateral", "naaf": "NAAF (proposed)", "clean": "Clean input",
        "kmeans": "K-Means", "meanshift": "Mean Shift", "felzenszwalb": "Felzenszwalb",
        "hybrid": "Hybrid SP-KMeans (proposed)"}
STAGES = ["raw", "cca", "rg", "full"]
G = {}


def noisy_of(i, **kw):
    return noise.simulate_low_light(G["imgs"][i], np.random.default_rng(1000 + i), **kw)


def _init(ids, imgs, masks):
    G.update(ids=ids, imgs=imgs, masks=masks)


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def overlay(img, mask, color=(0, 255, 0)):
    out = img.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, color, 1)
    return out


# ---------------------------------------------------------------- per-image jobs
def job_filters(i):
    clean, nz = G["imgs"][i], noisy_of(i)
    rows = []
    for f in FILTER_ORDER:
        t = time.perf_counter(); out = filters.FILTERS[f](nz); dt = time.perf_counter() - t
        p, s = metrics.psnr_ssim(clean, out)
        rows.append(dict(image=G["ids"][i], filter=f, psnr=p, ssim=s, ms=dt * 1000))
    # NAAF ablation
    rep, _ = filters._impulse_repair(nz)
    p, s = metrics.psnr_ssim(clean, rep); rows.append(dict(image=G["ids"][i], filter="naaf_impulse_only", psnr=p, ssim=s, ms=np.nan))
    x = nz.astype(np.float32) / 255.0
    a, b, _, _ = noise.estimate_nlf(x.mean(2))
    for _ in range(2):
        mu = cv2.GaussianBlur(x, (0, 0), 1.2); m2 = cv2.GaussianBlur(x * x, (0, 0), 1.2)
        var = np.maximum(m2 - mu * mu, 1e-8); nv = np.maximum(a * mu + b, 1e-6)
        x = mu + np.clip((var - nv) / var, 0, 1) * (x - mu)
    wo = (np.clip(x, 0, 1) * 255).round().astype(np.uint8)
    p, s = metrics.psnr_ssim(clean, wo); rows.append(dict(image=G["ids"][i], filter="naaf_no_impulse_stage", psnr=p, ssim=s, ms=np.nan))
    return rows


def job_segment(i):
    gt = G["masks"][i]
    nz = noisy_of(i)
    inputs = {f: filters.FILTERS[f](nz) for f in FILTER_ORDER}
    inputs["clean"] = G["imgs"][i]
    rows = []
    for f, x in inputs.items():
        for m in METHOD_ORDER:
            t = time.perf_counter()
            labels, raw = seg.segment(x, m)
            t_seg = time.perf_counter() - t
            cca, info_c = region.cca_clean(raw)
            rg = region.region_grow(x, raw)
            t = time.perf_counter()
            full, info_f = region.refine(x, raw)
            t_ref = time.perf_counter() - t
            n_seg = len(np.unique(labels))
            for st, mk in zip(STAGES, [raw, cca, rg, full]):
                r = dict(image=G["ids"][i], input=f, method=m, stage=st, n_segments=n_seg,
                         seg_ms=t_seg * 1000, refine_ms=t_ref * 1000,
                         comps_before=info_c["n_before"], comps_after_full=info_f["n_after"])
                r.update(metrics.all_metrics(mk, gt))
                rows.append(r)
    return rows


ROBUST_EXPOSURES = [0.4, 0.2, 0.1, 0.05, 0.025]


def job_robust(i):
    gt = G["masks"][i]
    rows = []
    for e in ROBUST_EXPOSURES:
        nz = noise.simulate_low_light(G["imgs"][i], np.random.default_rng(7000 + i), exposure=e)
        for f in ["none", "gaussian", "median", "naaf"]:
            x = filters.FILTERS[f](nz)
            p, s = metrics.psnr_ssim(G["imgs"][i], x)
            for m in ["kmeans", "hybrid"]:
                _, raw = seg.segment(x, m)
                full, _ = region.refine(x, raw)
                r = dict(image=G["ids"][i], exposure=e, input=f, method=m, psnr=p, ssim=s)
                r.update(metrics.all_metrics(full, gt))
                rows.append(r)
    return rows


# ---------------------------------------------------------------- figures
def fig_samples(ids, imgs, masks, idx):
    fig, ax = plt.subplots(3, len(idx), figsize=(3 * len(idx), 7))
    for c, i in enumerate(idx):
        nz = noisy_of(i)
        ax[0, c].imshow(imgs[i]); ax[0, c].set_title(ids[i], fontsize=8)
        ax[1, c].imshow(nz); ax[1, c].set_title("simulated low-light", fontsize=8)
        ax[2, c].imshow(overlay(imgs[i], masks[i])); ax[2, c].set_title("ground truth", fontsize=8)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle("Fig. 1  Clean dermoscopy images, low-light phone versions, and expert masks")
    save(fig, "fig01_samples.png")


def fig_noise(ids, imgs, test_idx):
    rows = []
    res_all, int_all, var_true = [], [], []
    for i in test_idx:
        c, nz = imgs[i], noisy_of(i)
        sc = float(np.mean(estimate_sigma(c, channel_axis=-1)))
        sn = float(np.mean(estimate_sigma(nz, channel_axis=-1)))
        _, info = filters.naaf(nz, return_info=True)
        a, b, _, _ = noise.estimate_nlf(nz.astype(np.float32).mean(2) / 255.0)
        r = nz.astype(np.float32) - c.astype(np.float32)
        imp = float(((nz.max(2) == 255) | (nz.min(2) == 0)).mean())
        rows.append(dict(image=ids[i], sigma_clean=sc, sigma_noisy=sn, residual_std=float(r.std()),
                         nlf_a=a, nlf_b=b, impulse_flagged=info["impulse_fraction"], saturated_px=imp,
                         mean_clean=float(c.mean()), mean_noisy=float(nz.mean())))
        if len(res_all) < 15:
            res_all.append(r.reshape(-1, 3)); int_all.append(c.astype(np.float32).mean(2).ravel())
    df = pd.DataFrame(rows); df.to_csv(MET / "noise_characterisation.csv", index=False)
    R = np.concatenate(res_all); I = np.concatenate(int_all); Rg = R.mean(1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, col in enumerate("rgb"):
        ax[0].hist(np.clip(R[:, k], -80, 80), bins=161, histtype="step", color=col, density=True, label=f"{col.upper()} channel")
    xs = np.linspace(-80, 80, 400); s = Rg.std()
    ax[0].plot(xs, np.exp(-xs ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi)), "k--", label=f"Gaussian fit (sd={s:.1f})")
    ax[0].set_yscale("log"); ax[0].set_title("(a) residual noisy - clean"); ax[0].set_xlabel("grey levels"); ax[0].legend(fontsize=7)
    bins = np.linspace(0, 255, 18); cen, sd = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (I >= lo) & (I < hi)
        if m.sum() > 500: cen.append((lo + hi) / 2); sd.append(Rg[m].std())
    ax[1].plot(cen, sd, "o-"); ax[1].set_xlabel("clean intensity"); ax[1].set_ylabel("noise std (grey levels)")
    ax[1].set_title("(b) noise level vs brightness (signal dependence)")
    i0 = test_idx[0]; c, nz = imgs[i0], noisy_of(i0)
    ax[2].hist(c.mean(2).ravel(), bins=64, alpha=.6, label="clean", density=True)
    ax[2].hist(nz.mean(2).ravel(), bins=64, alpha=.6, label="low-light noisy", density=True)
    ax[2].set_title(f"(c) intensity histogram, {ids[i0]}"); ax[2].legend()
    fig.suptitle("Fig. 2  Noise characterisation on the test split", y=1.04)
    save(fig, "fig02_noise_characterisation.png")
    return df


def fig_filters(ids, imgs, i):
    nz = noisy_of(i)
    outs = {f: filters.FILTERS[f](nz) for f in FILTER_ORDER}
    h, w = nz.shape[:2]
    y0, x0 = h // 2 - 32, w // 2 - 48
    fig, ax = plt.subplots(2, 7, figsize=(21, 6))
    ax[0, 0].imshow(imgs[i]); ax[0, 0].set_title("clean")
    ax[1, 0].imshow(imgs[i][y0:y0 + 64, x0:x0 + 96]); ax[1, 0].set_title("clean (zoom)")
    for c, f in enumerate(FILTER_ORDER, 1):
        p, s = metrics.psnr_ssim(imgs[i], outs[f])
        ax[0, c].imshow(outs[f]); ax[0, c].set_title(f"{NICE[f]}\nPSNR {p:.1f} dB, SSIM {s:.3f}", fontsize=9)
        ax[1, c].imshow(outs[f][y0:y0 + 64, x0:x0 + 96])
    for a in ax.ravel(): a.axis("off")
    fig.suptitle(f"Fig. 3  Filter comparison on {ids[i]} (bottom row: central zoom)")
    save(fig, "fig03_filter_visual.png")


def fig_filter_bars(fdf):
    s = fdf.groupby("filter")[["psnr", "ssim"]].agg(["mean", "std"])
    order = FILTER_ORDER
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for k, met in enumerate(["psnr", "ssim"]):
        ax[k].bar([NICE[o] for o in order], s.loc[order, (met, "mean")], yerr=s.loc[order, (met, "std")],
                  color=["grey", "tab:blue", "tab:cyan", "tab:orange", "tab:red", "tab:green"], capsize=3)
        ax[k].set_title(met.upper() + " vs clean (test split, mean ± sd)"); ax[k].tick_params(axis="x", rotation=30)
    fig.suptitle("Fig. 4  Quantitative filter comparison", y=1.02)
    save(fig, "fig04_filter_metrics.png")


def fig_seg_methods(ids, imgs, masks, idx):
    fig, ax = plt.subplots(len(idx), 1 + 2 * len(METHOD_ORDER), figsize=(26, 2.6 * len(idx)))
    for r, i in enumerate(idx):
        x = filters.naaf(noisy_of(i))
        ax[r, 0].imshow(overlay(x, masks[i])); ax[r, 0].set_title(f"{ids[i]} (GT green)", fontsize=8)
        for k, m in enumerate(METHOD_ORDER):
            lab, mk = seg.segment(x, m)
            ax[r, 1 + 2 * k].imshow(mark_boundaries(x, lab, color=(1, 1, 0)))
            ax[r, 1 + 2 * k].set_title(f"{NICE[m]}: {len(np.unique(lab))} segs", fontsize=8)
            ax[r, 2 + 2 * k].imshow(overlay(overlay(x, masks[i]), mk, (255, 0, 0)))
            ax[r, 2 + 2 * k].set_title(f"mask IoU {metrics.iou(mk, masks[i]):.2f}, BF {metrics.boundary_f(mk, masks[i]):.2f}", fontsize=8)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle("Fig. 5  Segmentation methods on NAAF-filtered images (yellow: segment borders; red: extracted lesion; green: GT)")
    save(fig, "fig05_segmentation_methods.png")


def fig_stages(ids, imgs, masks, i, method):
    nz = noisy_of(i); x = filters.naaf(nz)
    _, raw = seg.segment(x, method)
    pre, _ = region.cca_clean(raw, smooth=0)
    rg = region.region_grow(x, pre)
    full, _ = region.cca_clean(rg)
    panels = [(nz, "noisy input"), (x, "NAAF filtered"), (raw, f"{NICE[method]} raw"), (pre, "CCA pre-clean"),
              (rg, "region growing"), (full, "final CCA + fill"),
              (overlay(overlay(imgs[i], masks[i]), full, (255, 0, 0)), "final (red) vs GT (green)")]
    fig, ax = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
    for a, (im, t) in zip(ax, panels):
        a.imshow(im, cmap="gray"); a.axis("off")
        a.set_title(t + ("" if im.ndim == 3 else f"\nIoU {metrics.iou(im, masks[i]):.2f}"), fontsize=9)
    fig.suptitle(f"Fig. 7  Region-based refinement stages on {ids[i]}")
    save(fig, "fig07_region_stages.png")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "isic2018"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="use only N test images (quick check)")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); MET.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ids, imgs, masks = data.load_cached(args.data_dir, ROOT / "data" / "cache_256.npz")
    _init(ids, imgs, masks)
    test_idx = list(range(N_DEV, len(ids)))
    if args.limit:
        test_idx = test_idx[: args.limit]
    print(f"{len(ids)} images loaded; dev={N_DEV}, test={len(test_idx)}")
    gt_area = [masks[i].mean() for i in test_idx]
    ds = dict(n_total=len(ids), n_dev=N_DEV, n_test=len(test_idx), work_size=list(imgs[0].shape[:2]),
              lesion_area_frac_mean=float(np.mean(gt_area)), lesion_area_frac_min=float(np.min(gt_area)),
              lesion_area_frac_max=float(np.max(gt_area)), noise_params=noise.DEFAULT)

    n = len(test_idx)
    sample_idx = [test_idx[int(k * n / 80)] for k in (0, 7, 23, 41, 66)]
    fig_samples(ids, imgs, masks, sample_idx)
    ndf = fig_noise(ids, imgs, test_idx)
    print("noise done", round(time.time() - t0))

    with Pool(args.workers, initializer=_init, initargs=(ids, imgs, masks)) as pool:
        fdf = pd.DataFrame([r for rows in pool.map(job_filters, test_idx) for r in rows])
        fdf.to_csv(MET / "filter_per_image.csv", index=False)
        print("filters done", round(time.time() - t0))
        sdf = pd.DataFrame([r for rows in pool.map(job_segment, test_idx, chunksize=2) for r in rows])
        sdf.to_csv(MET / "segmentation_per_image.csv", index=False)
        print("segmentation done", round(time.time() - t0))
        rdf = pd.DataFrame([r for rows in pool.map(job_robust, test_idx, chunksize=2) for r in rows])
        rdf.to_csv(MET / "robustness_per_image.csv", index=False)
        print("robustness done", round(time.time() - t0))

    # ---- summaries
    fsum = fdf.groupby("filter")[["psnr", "ssim", "ms"]].agg(["mean", "std"]).round(4)
    fsum.to_csv(MET / "filter_summary.csv")
    ssum = sdf.groupby(["input", "method", "stage"])[["iou", "dice", "pix_acc", "bf_score", "seg_ms", "refine_ms"]] \
        .agg(["mean", "std"]).round(4)
    ssum.to_csv(MET / "segmentation_summary.csv")
    rsum = rdf.groupby(["exposure", "input", "method"])[["psnr", "ssim", "iou", "dice", "bf_score"]].mean().round(4)
    rsum.to_csv(MET / "robustness_summary.csv")

    fig_filters(ids, imgs, test_idx[7] if len(test_idx) > 7 else test_idx[0])
    fig_filter_bars(fdf)
    fig_seg_methods(ids, imgs, masks, sample_idx[:4])

    # Fig 6: heatmap of raw boundary F and final IoU over filter x method
    mean = sdf.groupby(["input", "method", "stage"])[["iou", "dice", "pix_acc", "bf_score"]].mean()
    rows_in = FILTER_ORDER + ["clean"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, (st, met, title) in zip(ax, [("raw", "bf_score", "Boundary F-score, raw segmentation"),
                                        ("full", "iou", "IoU after region growing + CCA")]):
        M = np.array([[mean.loc[(f, m, st), met] for m in METHOD_ORDER] for f in rows_in])
        im = a.imshow(M, cmap="viridis", vmin=M.min(), vmax=M.max())
        a.set_xticks(range(4)); a.set_xticklabels([NICE[m].replace(" (proposed)", "*") for m in METHOD_ORDER], rotation=20)
        a.set_yticks(range(len(rows_in))); a.set_yticklabels([NICE[f] for f in rows_in])
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                a.text(c, r, f"{M[r, c]:.3f}", ha="center", va="center", color="w" if M[r, c] < M.mean() else "k", fontsize=8)
        a.set_title(title); fig.colorbar(im, ax=a, fraction=0.046)
    fig.suptitle("Fig. 6  Filter x segmentation grid on the test split (* = proposed)")
    save(fig, "fig06_grid_heatmap.png")

    # choose best classical method on NAAF input by raw boundary F
    best_classic = max(["kmeans", "meanshift", "felzenszwalb"], key=lambda m: mean.loc[("naaf", m, "raw"), "bf_score"])
    best_overall = max(METHOD_ORDER, key=lambda m: mean.loc[("naaf", m, "full"), "iou"])
    fig_stages(ids, imgs, masks, sample_idx[1], best_overall)

    # Fig 8: ablation of region stages (NAAF input)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    w = 0.2
    for a, met in zip(ax, ["iou", "bf_score"]):
        for k, st in enumerate(STAGES):
            a.bar(np.arange(4) + (k - 1.5) * w, [mean.loc[("naaf", m, st), met] for m in METHOD_ORDER], w,
                  label={"raw": "segmentation only", "cca": "+ CCA", "rg": "+ region growing", "full": "CCA + RG + CCA"}[st])
        a.set_xticks(range(4)); a.set_xticklabels([NICE[m].replace(" (proposed)", "*") for m in METHOD_ORDER], fontsize=8)
        a.set_title({"iou": "IoU", "bf_score": "Boundary F-score"}[met] + " by post-processing stage (NAAF input)")
        a.set_ylim(0, 1)
    ax[0].legend(fontsize=8, loc="upper left", ncol=2)
    fig.suptitle("Fig. 8  Ablation of the region-based stages", y=1.02)
    save(fig, "fig08_stage_ablation.png")

    # Fig 9: robustness curves
    rm = rdf.groupby(["exposure", "input", "method"])[["iou", "psnr"]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for f, ls in zip(["none", "gaussian", "median", "naaf"], ["-", "--", "-.", "-"]):
        sub = rm[(rm.input == f) & (rm.method == "kmeans")]
        ax[0].plot(sub.exposure, sub.psnr, ls, marker="o", label=NICE[f])
        for m, mk in [("kmeans", "o"), ("hybrid", "s")]:
            sub = rm[(rm.input == f) & (rm.method == m)]
            ax[1].plot(sub.exposure, sub.iou, ls, marker=mk, label=f"{NICE[f]} + {NICE[m].replace(' (proposed)', '*')}")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("exposure factor (lower = darker scene, more noise)")
        a.set_xticks(ROBUST_EXPOSURES); a.set_xticklabels([str(e) for e in ROBUST_EXPOSURES])
        a.minorticks_off(); a.invert_xaxis()
    ax[0].set_ylabel("PSNR (dB)"); ax[0].set_title("Filter output quality vs illumination"); ax[0].legend(fontsize=8)
    ax[1].set_ylabel("IoU (full pipeline)"); ax[1].set_title("Segmentation accuracy vs illumination"); ax[1].legend(fontsize=6, ncol=2)
    fig.suptitle("Fig. 9  Robustness to darker scenes")
    save(fig, "fig09_robustness.png")

    # Fig 10: best and worst cases of the final pipeline
    fin = sdf[(sdf.input == "naaf") & (sdf.method == best_overall) & (sdf.stage == "full")].sort_values("iou")
    pick = list(fin.image.iloc[:3]) + list(fin.image.iloc[-3:])
    fig, ax = plt.subplots(1, 6, figsize=(19, 3.2))
    for a, im_id in zip(ax, pick):
        i = ids.index(im_id); x = filters.naaf(noisy_of(i))
        _, raw = seg.segment(x, best_overall); full, _ = region.refine(x, raw)
        a.imshow(overlay(overlay(imgs[i], masks[i]), full, (255, 0, 0))); a.axis("off")
        a.set_title(f"{im_id}\nIoU {metrics.iou(full, masks[i]):.2f}", fontsize=8)
    fig.suptitle(f"Fig. 10  Three worst (left) and three best (right) test cases, NAAF + {NICE[best_overall]} + refinement")
    save(fig, "fig10_best_worst.png")

    # headline table
    head = []
    for f, m in [(f, m) for f in ["none", "gaussian", "median", "naaf", "clean"] for m in METHOD_ORDER]:
        for st in ["raw", "full"]:
            r = mean.loc[(f, m, st)]
            head.append(dict(input=f, method=m, stage=st, IoU=r.iou, Dice=r.dice, PixelAcc=r.pix_acc, BF=r.bf_score))
    hdf = pd.DataFrame(head).round(3); hdf.to_csv(MET / "headline_table.csv", index=False)
    summary = dict(dataset=ds, best_classic_by_boundary=best_classic, best_overall_final=best_overall,
                   runtime_s=round(time.time() - t0, 1),
                   noise=ndf[["sigma_clean", "sigma_noisy", "residual_std", "impulse_flagged"]].mean().round(4).to_dict(),
                   filters=fdf.groupby("filter")[["psnr", "ssim", "ms"]].mean().round(4).to_dict(orient="index"))
    (MET / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(hdf.to_string())


if __name__ == "__main__":
    main()
