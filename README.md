# axon_mask: activity-based axon masks from two-photon movies, and a U-Net that predicts them

Standalone version of the Wang lab's axon-mask pipeline (Zhuoyang Ye). For dense GCaMP-labelled
axons, this pipeline marks every pixel that belongs to an **active** axon. It uses the time axis of the recording: pixels
that co-fluctuate with their neighbours and show skewed, transient-rich signals. Then it grows
that seed along the axon-shaped ridges of the mean image.

| | What it does | Script |
|---|---|---|
| **Mask** | one recording (suite2p `data.bin`, or its raw TIFFs, registered here) → a boolean axon mask, the mask split into skeleton segments, and the images the U-Net reads | `run_mask.py` |
| **U-Net training** | learns the mask from each session's mean image (and activity image), split by animal; compared with a learned-threshold baseline | `train_unet.py` |
| **U-Net prediction** | applies a trained (or the shipped) model to new sessions, or to a bare mean image | `predict_unet.py` |

## Install

Python with numpy, scipy, scikit-image, matplotlib and tifffile; torch for the U-Net
(`pip install -r requirements.txt`; tested with Python 3.12, numpy 2.2, scipy 1.15,
scikit-image 0.25, matplotlib 3.10, tifffile 2025.2, torch 2.10). Copy this whole folder;
nothing outside it is used. The mask needs no GPU. The U-Net uses CUDA or Apple MPS when it
finds one, else the CPU.

## Quick start (synthetic data, < 1 min)

```text
python make_example_data.py example
python run_mask.py example/tiffs --name example --out example/output --nchannels 2 --channel 1 --align-channel 2
python predict_unet.py mean_act example/output/example
```

The example has 10 active and 4 silent axons. The run should keep the active ones. Look for
`example/output/mask_overview_png/example_mask_overview.png`: the silent axons show in the
mean image but not in the correlation or skewness maps, and they appear in yellow, left out of
the mask. On this run, the registration recovered every frame's true shift. The mask covered
every active-axon pixel (recall 1.00, precision 0.71). Most of the extra pixels are silent axons
in the 15 px edge band, where the mask uses anatomy alone (see `MARGIN_PX`); in a 128 px field
that band is nearly half the area. The shipped U-Net agreed with the mask at Dice 0.93.

Run from this folder to get the figures' font settings (`matplotlibrc`, Arial); elsewhere
matplotlib's default font is used.

## Input

One recording per `INPUT`, in either form:

| Form | What `run_mask.py` does |
|---|---|
| a **suite2p plane folder** (`.../suite2p/plane0` with `data.bin` + `ops.npy`) | reads the registered frames; the valid area is suite2p's `yrange` / `xrange` |
| **raw TIFFs**: a folder of `*.tif` / `*.tiff` (in name order, numbers compared as numbers), one file, or a quoted glob pattern | splits the interleaved channels, registers them (rigid, below) and reads the functional channel; the valid area is what every frame covers after registration |

TIFF options: `--nchannels` (channels interleaved page by page, as ScanImage writes them),
`--channel` (the one to build the mask from), `--align-channel` (the one to register on, e.g. a
structural red channel), `--reference` (register to this image, `.npy` / `.tif`, or to
suite2p's `refImg` in an `ops.npy`), `--no-register` (TIFFs already registered, e.g. suite2p's
`reg_tif`). A uint16 TIFF is halved into int16, as suite2p does.

```text
python run_mask.py path/to/session/suite2p/plane0 --name M1-day01 --out masks
python run_mask.py path/to/session --name M1-day01 --out masks --nchannels 2 --channel 1 --align-channel 2
python run_mask.py s1/suite2p/plane0 s2/suite2p/plane0 s3/suite2p/plane0 --out masks     # names: s1, s2, s3
```

Name sessions `<animal>-<anything>` (e.g. `M1-day01`): the U-Net splits sessions by animal,
taking the name up to the first `-`.

## Output of `run_mask.py` (`OUT/<name>/`)

| File | What |
|---|---|
| `<name>_activity_maps.npz` | pass 1 maps (`mean`, `std`, `skew`, `corr`, `amp`, `dff`), `valid` (bool, the registered area), the settings; TIFF input also `yoff`, `xoff`, `corrXY`, `badframes` (per frame) and `refImg`. A cache: a re-run with the same input and settings skips pass 1 (`--force` redoes it) |
| `<name>_axon_mask.npy` | the mask, (Ly, Lx) bool |
| `<name>_ROI_dict.npy` | the mask split into segments of its skeleton: `{i: {'xpix', 'ypix'}}` (`np.load(f, allow_pickle=True).item()`) |
| `<name>_ref_mat_mean.npy`, `_ref_mat_act.npy` | the mean image and the activity composite (float32): the U-Net's inputs |
| `OUT/mask_overview_png/<name>_mask_overview.png` | mean image, local correlation, skewness, activity composite, the mask (red) over the anatomical ridges left out (yellow), the mask outline |

To get each axon segment's fluorescence, average the registered movie over the mask (or one
segment's pixels) frame by frame. With TIFF input, use the same registered frames: the shifts are
in `_activity_maps.npz`. The mask lands on suite2p's pixel grid only when `--reference` is that
session's `ops.npy`.

Run time: a 25 000-frame two-channel session of 512 × 512 (27 GB of TIFFs, read over a network
share) took 22 min, 4 of them just to index the TIFF pages. Other run times were not measured.

On that session, the mask from the raw TIFFs (rigid only, aligned to suite2p's reference) and the
mask from suite2p's `data.bin` (rigid + nonrigid) agreed at Dice 0.943. The valid areas were
identical, and the mean images correlated at r = 0.994 and the local-correlation maps at
r = 0.963. The skewness maps correlated at only r = 0.56.

## U-Net

### Training (`train_unet.py`)

```text
python train_unet.py masks unet_out --test M7,M2 --val M4      # fixed split by animal
python train_unet.py masks unet_out --loao                     # every animal held out in turn
```

`masks` is `run_mask.py`'s `--out`. Every session folder with the four input files is used
(`--sessions` to pick). Images must all be the same size and at least 256 px (the training crop).
A session folder may also hold `<name>_reference_mask.npy` (bool, the same size), ROIs drawn
another way (e.g. by hand), to score the pipeline and the U-Net against. Output:
`models/unet_mean.pt`, `models/unet_mean_act.pt` (state dicts), `predictions/`,
`session_metrics.csv`, `pr_curves.csv`, `figures/` (`dice_by_model`, `pr_curve`, `overlays`:
pipeline-only pixels red, U-Net-only cyan; `ref_agreement` when there are reference ROIs);
`--loao` writes the same per held-out animal into `loao/<animal>/` plus
`loao/session_metrics_all.csv` and `loao/loao_dice_by_animal.png`. `--quick` (3 epochs) checks
that it runs.

### Prediction (`predict_unet.py`)

```text
python predict_unet.py mean_act masks/M9-day03                 # a session folder from run_mask.py
python predict_unet.py mean path/to/suite2p/plane0/meanImg.npy  # a bare mean image, no movie needed
python predict_unet.py unet_out/models/unet_mean.pt masks/*    # your own model
```

Writes `<name>_unet_<model>_prob.npy` (float16), `_mask.npy` (probability > `--threshold`, 0.5)
and a PNG beside the input or in `--out/<name>/`. Use `mean_act` when you have run `run_mask.py`
(it needs the activity image). `mean` needs only a mean image, so it gives a mask without
reading the movie.

### The shipped models (`models/`)

Trained on the Wang lab's GCaMP-axon recordings: 46 sessions of 7 animals, 512 × 512 px, two-photon,
30 Hz, masks made by this pipeline from suite2p's `data.bin`. Training used 32 sessions of 4
animals, validation 5 sessions of 1 animal; the test set was 9 sessions of 2 other animals.
Their Dice against the pipeline's mask on those test sessions:

| Model | Dice (9 test sessions) | Leave-one-animal-out (7 animals) |
|---|---|---|
| U-Net, mean + activity image (`mean_act`) | 0.962 | 0.968 |
| U-Net, mean image only (`mean`) | 0.953 | 0.960 |
| one learned threshold on the z-scored mean image | 0.917 | 0.930 |
| one learned threshold on the z-scored activity image | 0.813 | 0.827 |

The threshold baseline is strong by construction. The pipeline keeps only pixels above their
local background (`TRIM_Z` = 0), so the whole mask lies inside the region that threshold finds.
Against ROIs of the same sessions detected by MSER and curated in a GUI, the U-Net and the
pipeline score alike (IoU 0.49 vs 0.50). The target is the pipeline's mask, not human ground
truth. These models expect images like those (axon-dense fields). For other preparations, train
your own.

## Settings

Module constants, at the top of `axon_mask/mask.py` (mask), `axon_mask/movie.py`
(registration) and `axon_mask/unet.py` (U-Net), with the lab's values:

- pass 1: `CHUNK_FRAMES` 500, `T_SMOOTH` 3 frames, `HP_FRAMES` 90 frames (3 s at 30 Hz),
  `BLOCK` 10
- pass 2: `ACT_WEIGHTS` correlation 1, skewness 1, transient amplitude 0; `LOCNORM_SIGMA` 12 px;
  `RIDGE_SIGMAS` 1-2.5 px; hysteresis `ACT_HIGH` / `ACT_LOW` and `ANAT_HIGH` / `ANAT_LOW` 85 / 65
  (percentiles); `GROW_PX` 5; `MARGIN_PX` 15; `TRIM_Z` 0; `MIN_COMP_PIX` 30; `MIN_SEG_LEN` 10
- registration: `NIMG_INIT` 300, `SMOOTH_SIGMA` 1.15 px, `SMOOTH_SIGMA_TIME` 1 frame,
  `MAX_REG_SHIFT` 0.1, `NORM_FRAMES`, `TH_BADFRAMES` 1
- U-Net: `CROP` 256, `CROPS_PER_SESSION` 8, `BATCH` 8, `EPOCHS` 40, `PATIENCE` 8, `LR` 1e-3,
  `WEIGHT_DECAY` 1e-4, `BASE_CH` 16

`HP_FRAMES` and `T_SMOOTH` are in frames: scale them for frame rates other than 30 Hz.
`RIDGE_SIGMAS`, `LOCNORM_SIGMA`, `GROW_PX` and `MARGIN_PX` are in pixels.

## Methods

**Registration (TIFF input).** A port of suite2p's rigid registration (v0.14; Pachitariu et al.
2017):

- **Reference.** Built from 300 frames of the alignment channel, evenly spaced over the
  recording. The seed is the frame with the highest mean correlation to its 19 most correlated
  frames, averaged with them, then refined over 8 passes of alignment and re-averaging (or the reference is given).
- **Shifts.** Each frame is smoothed over time (Gaussian, σ = 1 frame) and clipped to the
  reference's 1st-99th percentile, and its edges are tapered (sigmoid, slope 3.45 px). It is then
  phase-correlated with the reference (whitened, smoothed by a Gaussian of σ = 1.15 px); the
  correlation is smoothed over time (σ = 1 frame) and its peak taken within 10 % of the frame
  size. The integer shift is applied to the functional channel by circular shift.
- **Valid area.** Rows and columns within the largest absolute shift of the good frames are
  excluded. Bad frames are those whose shift deviates from the running median of 101 frames by
  more than 100 × the mean deviation, scaled by their relative correlation.
- **Not ported.** suite2p's nonrigid step, bidirectional phase correction and 1-photon
  preprocessing.

Against suite2p on a lab recording, aligned to suite2p's own reference, every rigid shift was
identical (1000 of 1000 frames).

**Pass 1: temporal statistics.** One streaming pass over the registered movie, 500 frames at a
time. Each pixel's trace is high-passed by subtracting its 90-frame running mean and smoothed
over 3 frames. Per pixel, accumulated over the recording: the mean (of the raw frames), the
standard deviation and skewness (of the high-passed trace), and the correlation of the
high-passed trace with the mean of its 8 neighbours. Transient amplitude is the 99th minus the
50th percentile of 10-frame block means.

**Pass 2: mask.**

- **Normalisation.** The activity composite A is the mean of the correlation and skewness maps,
  each scaled to 0-1 between its 1st and 99.5th percentile inside the valid area. A and the mean
  image are each z-scored locally: minus a Gaussian-weighted local mean, over a local SD
  (σ = 12 px), with pixels outside the valid area first filled from the nearest valid one.
- **Ridges.** A multi-scale Sato ridge filter (σ = 1, 1.5, 2, 2.5 px) runs on each, and
  hysteresis at the 85th / 65th percentile of the response inside the valid area gives the
  activity ridges and the anatomical ridges.
- **Growth.** Seeds are the activity ridges, plus the anatomical ridges within 15 px of the
  field's edge, where vignetting starves the activity signal. They grow along the union of the
  two ridge sets by 5 steps of 3 × 3 dilation.
- **Trim.** The result is trimmed to pixels with local z > 0 in the mean image, and in A too
  outside the edge band. Components under 30 px are dropped.

**Segments.** The mask's skeleton, cut at branch points; segments shorter than 10 px are
dissolved, and every mask pixel joins its nearest segment.

**U-Net.**

- **Architecture.** 3 levels (16, 32, 64 channels), bottleneck 128, about 0.5 M parameters.
- **Input.** The locally z-scored mean image, optionally with the activity composite
  (σ = 12 px; scipy `gaussian_filter`, mode nearest).
- **Loss.** Binary cross-entropy plus soft Dice, both inside the valid area.
- **Training.** Random 256 px crops with flips and 90° rotations, 8 per training session per
  epoch; AdamW (lr 10⁻³, weight decay 10⁻⁴); early stopping on the validation sessions' Dice
  (patience 8, at most 40 epochs). Prediction runs on the whole image.
- **Baseline.** One threshold on the z-scored image (z from −1 to 3 in steps of 0.1), chosen by
  training Dice.
- **Scoring.** Dice and IoU against the pipeline's mask inside the valid area.

## Troubleshooting

- `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized`
  (Windows, a conda environment with MKL numpy and pip-installed torch): two copies of Intel's
  OpenMP runtime are loaded, MKL's and torch's. `train_unet.py` and `predict_unet.py` prevent it
  by setting `MKL_THREADING_LAYER=SEQUENTIAL` before importing numpy (MKL then loads no OpenMP
  runtime; numpy's linear algebra runs on one thread, torch keeps its threads). If you import
  `axon_mask.unet` from your own code, set the same variable first, or use an environment where
  numpy comes from pip (OpenBLAS, no OpenMP runtime of its own).

## Files

| File | What |
|---|---|
| `run_mask.py` | the mask, from `data.bin` or TIFFs |
| `train_unet.py`, `predict_unet.py` | the U-Net |
| `make_example_data.py` | synthetic two-channel TIFF example |
| `axon_mask/movie.py` | `data.bin` / TIFF readers, rigid registration |
| `axon_mask/mask.py` | pass 1, pass 2, segments, overview figure |
| `axon_mask/unet.py` | the U-Net, training, baseline, scoring, figures |
| `axon_mask/dl_common.py` | device, seeding, Dice / IoU, early stopping |
| `axon_mask/paper_style.py` | the lab's figure style |
| `models/unet_mean.pt`, `models/unet_mean_act.pt` | the shipped models |
| `matplotlibrc` | the figure font (Arial), read when run from this folder |
| `_build_from_lab_code.py` | **lab only**: rebuilds `axon_mask/` and `models/` from the lab pipeline |

The modules in `axon_mask/` are copies of the lab pipeline's code, built by
`_build_from_lab_code.py`: `movie.py` = `7_Axon_Imaging/GCaMP-axon/helper_axon_movie.py`, `mask.py` =
the settings and functions of `GCaMP-axon/gcamp_axon_activity_mask.py`, `unet.py` = those of
`10_DL_demos/demo2_axon_segmentation/train_unet.py`. Their comments still mention the lab's
data.
