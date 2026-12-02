# Lesion Segmentation in Low-Light Smartphone Dermoscopy

**Course:** 21AI639 Computer Vision and Image Processing, Assignment 1
**Author:** Narendra Gaddam (Roll No.: `<ROLL NUMBER>`)

This repository holds the code and results for my assignment on extracting objects
from noisy images. The object is a pigmented skin lesion and the noise is what a
cheap phone camera produces when a health worker photographs a lesion in a poorly
lit room: photon (shot) noise, sensor read noise, a few stuck pixels and JPEG
compression. The pipeline is built only from classical image processing (no deep
learning): filtering, K-Means / Mean Shift / Felzenszwalb graph segmentation,
region growing and connected component analysis, plus two components I designed
myself (the NAAF filter and a hybrid superpixel clustering step).

## Problem in one paragraph
Teledermatology lets a frontline worker send a lesion photo to a specialist, but in
rural clinics and homes the photos are often taken in dim light. The phone then
raises the gain, which amplifies noise, and compression adds block artefacts. Noise
breaks the colour homogeneity that classical segmentation relies on, so lesion
borders become ragged and dark noise specks get mistaken for lesion. I study how
much each stage of a classical pipeline recovers from this.

## Dataset
* **ISIC 2018 Challenge, Task 1 (lesion boundary segmentation), validation split**:
  100 dermoscopy images with expert binary masks. Licence: **CC0** (public domain).
  Source: <https://challenge.isic-archive.com/data/#2018>
  Direct files used by the download script:
  `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Validation_Input.zip` and
  `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Validation_GroundTruth.zip`.
* Images are resized so the longer side is 256 px.
* Images 1-20 (sorted by ISIC id) form the **development split** that I used to pick
  parameters; images 21-100 form the **test split**. Every number below is on the test split.
* Low-light degradation (`src/lesionseg/noise.py`): gamma decode, exposure x0.08,
  Poisson shot noise (full well 500 e-), Gaussian read noise (sigma 0.003), digital gain,
  0.4% hot/dead pixels, JPEG quality 70. Each image gets its own fixed random seed,
  so results are reproducible. Because the clean original is kept, PSNR/SSIM can be measured.

## Repository layout
```
run_all.py                 end-to-end experiment (all figures + CSVs)
scripts/download_data.py   fetches the dataset into data/isic2018/
src/lesionseg/
    data.py                loading, resizing, caching
    noise.py               low-light noise model + noise level function estimate
    filters.py             Gaussian, box, median, bilateral, NAAF (proposed)
    segmentation.py        K-Means, Mean Shift, Felzenszwalb, hybrid SP-KMeans (proposed)
    region.py              competitive seeded region growing + connected component cleaning
    metrics.py             IoU, Dice, pixel accuracy, boundary F-score, PSNR/SSIM
results/figures/           figures used in the report
results/metrics/           per-image and summary CSVs, summary.json
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py                         # ~240 MB, once
python run_all.py --workers 3                           # ~30 min on 8 CPU cores
python run_all.py --limit 6                             # quick smoke test (~2 min)
```

## Results (test split, 80 images)

### Denoising (vs the clean image)
| Filter | Type | PSNR (dB) | SSIM |
|---|---|---|---|
| No filter | - | 22.35 | 0.278 |
| Gaussian (sigma 1.6) | linear | 30.79 | 0.806 |
| Box 5x5 | linear | 30.36 | 0.777 |
| Median 7x7 | non-linear | 31.29 | 0.792 |
| Bilateral (d 9, sigma_c 120, sigma_s 7) | non-linear | 28.61 | 0.720 |
| **NAAF (proposed)** | adaptive non-linear | **31.50** | **0.818** |

### Segmentation (input filtered by NAAF)
`raw` = the segmentation method on its own; `full` = after CCA pre-clean, region growing and final CCA.

| Method | Stage | IoU | Dice | Pixel acc. | Boundary F (3 px) |
|---|---|---|---|---|---|
| K-Means (k=3, Lab) | raw | 0.430 | 0.534 | 0.759 | 0.231 |
| K-Means | full | 0.573 | 0.656 | 0.843 | 0.347 |
| Mean Shift (Lab+xy) | raw | 0.515 | 0.621 | 0.812 | 0.307 |
| Mean Shift | full | 0.623 | 0.706 | 0.840 | 0.397 |
| Felzenszwalb | raw | 0.331 | 0.407 | 0.764 | 0.255 |
| Felzenszwalb | full | 0.434 | 0.504 | 0.784 | 0.334 |
| **Hybrid SP-KMeans (proposed)** | raw | 0.538 | 0.644 | 0.828 | 0.321 |
| **Hybrid SP-KMeans (proposed)** | **full** | **0.653** | **0.732** | **0.861** | **0.459** |

Of the three required methods, Mean Shift gives the most accurate boundaries. The
hybrid method is best overall. The full filter x method x stage grid
(including a clean-input upper reference) is in `results/metrics/segmentation_summary.csv`
and `results/metrics/headline_table.csv`.

### Figures
| | |
|---|---|
| ![](results/figures/fig01_samples.png) | ![](results/figures/fig02_noise_characterisation.png) |
| ![](results/figures/fig03_filter_visual.png) | ![](results/figures/fig05_segmentation_methods.png) |
| ![](results/figures/fig06_grid_heatmap.png) | ![](results/figures/fig07_region_stages.png) |
| ![](results/figures/fig08_stage_ablation.png) | ![](results/figures/fig09_robustness.png) |

## Notes and limitations
* The noise is simulated on top of real dermoscopy images. The model follows the
  standard Poisson-Gaussian camera model, but it is still a simulation.
* Run times in the CSVs come from 3 worker processes sharing 8 cores, so treat them as relative only.
* Dark vignetted corners, hair, and lesions with very low contrast are the main
  failure cases (see `fig10_best_worst.png`).

## Citation of data
Codella N. et al., "Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted
by the International Skin Imaging Collaboration (ISIC)", arXiv:1902.03368, 2019.
Tschandl P., Rosendahl C., Kittler H., "The HAM10000 dataset", Scientific Data 5, 180161, 2018.

## Licence
Code: MIT (see `LICENSE`). Dataset: CC0, not redistributed here.
