# STANDALONE COPY of 7_Axon_Imaging/GCaMP-axon/gcamp_axon_activity_mask.py, built by _build_from_lab_code.py on
# 2026-11-30: edit the lab code and rebuild, not this file.
"""The axon activity mask: pass 1 (temporal maps of the registered movie),
pass 2 (activity-seeded, anatomy-grown mask), ROI segments and the overview
figure. The settings are the module constants below (the lab's values)."""
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato, apply_hysteresis_threshold, gaussian
from skimage.morphology import skeletonize, remove_small_objects, binary_dilation, disk
from skimage.measure import label, regionprops
import matplotlib.pyplot as plt

from . import paper_style as ps


# ── pass 1: temporal statistics ──────────────────────────────────────────────
CHUNK_FRAMES = 500   # frames per sequential read; must be a multiple of BLOCK
T_SMOOTH     = 3     # boxcar (frames) before pixel statistics, cuts shot noise
HP_FRAMES    = 90    # running-mean window (frames) subtracted as high-pass, 3 s @ 30 Hz
BLOCK        = 10    # block-average factor for the percentile stack (memory)

# ── pass 2: maps -> mask ─────────────────────────────────────────────────────
ACT_WEIGHTS  = {'corr': 1.0, 'skew': 1.0, 'dff': 0.0}   # activity composite
LOCNORM_SIGMA = 12   # px, scale of the local z-score normalisation
BORDER_PX    = 0     # extra margin ignored inside suite2p's yrange/xrange; 0 = none,
                     # exclude edges downstream if needed
RIDGE_SIGMAS = (1.0, 1.5, 2.0, 2.5)                     # px, axon half-widths
ACT_HIGH, ACT_LOW   = 85, 65   # hysteresis percentiles of the activity ridge response
ANAT_HIGH, ANAT_LOW = 85, 65   # hysteresis percentiles of the anatomical ridge response
GROW_PX      = 5     # how far an active seed may grow along the anatomical ridge
CORR_GATE    = 0.0   # growth only through pixels with neighbour corr above this;
                     # 0 disables. Only useful in sparse FOVs -- in a dense one
                     # out-of-focus light makes nearly every pixel exceed 0.1
MARGIN_PX    = 15    # px from the true FOV edge (suite2p's yrange/xrange) where
                     # vignetting lowers activity SNR enough that real axons fail
                     # the activity gate even after local z-scoring; inside this
                     # band the anatomical ridge alone seeds/trims the mask, same
                     # as MSER did, instead of requiring an activity seed too
TRIM_Z       = 0.0   # keep only pixels above this local z-score in A and mean
DILATE_PX    = 0     # final dilation; the trimmed mask is already axon-width
MIN_COMP_PIX = 30    # drop connected components smaller than this

# ── ROI dict ─────────────────────────────────────────────────────────────────
MIN_SEG_LEN     = 10   # skeleton pixels; shorter segments lose their identity and
                       # their pixels join the nearest longer segment. In a dense
                       # mesh the skeleton breaks every few px, so values above
                       # ~15 merge the whole network into a few giant ROIs.
MAX_ASSIGN_DIST = None # drop mask pixels farther than this from any kept segment;
                       # None keeps every mask pixel (nearest segment wins)


def temporal_maps(chunks, ly, lx, nframes, base):
    '''One streaming pass over the movie. Returns dict of (ly, lx) maps.

    chunks : the registered int16 frames, CHUNK_FRAMES at a time (the last
             chunk may be shorter): helper_axon_movie.bin_chunks (data.bin)
             or TiffMovie.chunks (raw TIFFs)
    base : per-pixel offset (the suite2p meanImg) subtracted before the
           chunk-wise demeaning, purely to keep float32 arithmetic well
           conditioned; it cancels out of every statistic.
    '''
    assert CHUNK_FRAMES % BLOCK == 0

    base = base.astype(np.float32)
    S1 = np.zeros((ly, lx)); S2 = np.zeros((ly, lx)); S3 = np.zeros((ly, lx))
    Sn = np.zeros((ly, lx)); Snn = np.zeros((ly, lx)); Sxn = np.zeros((ly, lx))
    n_blocks = nframes // BLOCK
    stack = np.zeros((n_blocks, ly, lx), dtype=np.int16)

    t0 = time.time()
    i0 = 0
    ib = 0
    for buf in chunks:
        nf = buf.shape[0]
        assert buf.shape[1:] == (ly, lx) and (nf == CHUNK_FRAMES or i0 + nf == nframes)

        # block-averaged stack for percentiles
        nb_full = nf // BLOCK
        if nb_full:
            blk = buf[:nb_full * BLOCK].reshape(nb_full, BLOCK, ly, lx)
            stack[ib:ib + nb_full] = np.rint(blk.mean(1)).astype(np.int16)
            ib += nb_full

        x = buf.astype(np.float32) - base
        S1 += x.sum(0, dtype=np.float64)          # raw mean (before demeaning)
        # high-pass: drop drift / slow global signal slower than HP_FRAMES
        x -= ndi.uniform_filter1d(x, HP_FRAMES, axis=0, mode='nearest')
        if T_SMOOTH > 1:
            x = ndi.uniform_filter1d(x, T_SMOOTH, axis=0, mode='nearest')
        # mean of the 8 neighbours of each pixel, per frame
        nb = (ndi.uniform_filter(x, size=(1, 3, 3), mode='nearest') * 9 - x) / 8

        S2  += (x * x).sum(0, dtype=np.float64)
        S3  += (x * x * x).sum(0, dtype=np.float64)
        Sn  += nb.sum(0, dtype=np.float64)
        Snn += (nb * nb).sum(0, dtype=np.float64)
        Sxn += (x * nb).sum(0, dtype=np.float64)

        i0 += nf
        print(f'    {i0}/{nframes} frames  {time.time() - t0:.0f} s', end='\r')
    print()
    if i0 != nframes:
        raise ValueError(f'the movie gave {i0} frames, expected {nframes}')

    N = float(nframes)
    eps = 1e-6
    mx = S1 / N                                   # raw mean, relative to base
    # moments below are of the high-passed series (~zero mean by construction)
    vx = np.maximum(S2 / N, eps)
    sx = np.sqrt(vx)
    skew = (S3 / N) / sx ** 3
    vn = np.maximum(Snn / N, eps)
    corr = (Sxn / N) / np.sqrt(vx * vn)

    # transient amplitude from the block-averaged stack, in row strips (memory)
    med = np.zeros((ly, lx)); p99 = np.zeros((ly, lx))
    for r0 in range(0, ly, 64):
        p = np.percentile(stack[:, r0:r0 + 64], [50, 99], axis=0)
        med[r0:r0 + 64], p99[r0:r0 + 64] = p[0], p[1]
    del stack
    amp = p99 - med
    floor = np.percentile(med, 5)
    dff = amp / np.maximum(med - np.percentile(med, 1), max(floor, 1.0))

    return {'mean': base.astype(np.float64) + mx, 'std': sx, 'skew': skew,
            'corr': corr, 'amp': amp, 'dff': dff}


def rescale(v, valid, lo=1, hi=99.5):
    '''Robust 0-1 scaling using percentiles inside the valid region.'''
    a, b = np.percentile(v[valid], [lo, hi])
    return np.clip((v - a) / (b - a + 1e-12), 0, 1)


def local_zscore(img, valid, sigma=LOCNORM_SIGMA):
    '''(img - local mean) / local std. Outside `valid` is filled by extending
    the nearest valid pixel (not a global median -- that would bias the
    local background right at the true FOV edge toward an unrelated value)
    so the boundary is not a step that the ridge filter sees.'''
    x = img.astype(float).copy()
    if not valid.all():
        _, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
        x[~valid] = x[iy, ix][~valid]
    bg = gaussian(x, sigma, preserve_range=True)
    r = x - bg
    sc = np.sqrt(gaussian(r * r, sigma, preserve_range=True)) + 1e-9
    return r / sc


def ridge(img):
    return sato(img, sigmas=RIDGE_SIGMAS, black_ridges=False)


def hysteresis_mask(resp, valid, hi_pct, lo_pct):
    '''Hysteresis at percentiles of the ridge response inside `valid`.'''
    v = resp[valid]
    return apply_hysteresis_threshold(
        resp, np.percentile(v, lo_pct), np.percentile(v, hi_pct)) & valid


def build_mask(maps, valid):
    '''Activity-seeded, anatomy-grown axon mask.

    Returns (mask, A, act_mask, anat_mask) where A is the activity composite.
    `valid` is suite2p's registered area shrunk by BORDER_PX.
    '''
    A = np.zeros(maps['mean'].shape)
    wsum = 0.0
    for k, w in ACT_WEIGHTS.items():
        if w:
            A += w * rescale(maps[k], valid)
            wsum += w
    A /= wsum
    A[~valid] = 0

    An = local_zscore(A, valid)
    Mn = local_zscore(maps['mean'], valid)
    act_mask  = hysteresis_mask(ridge(An), valid, ACT_HIGH, ACT_LOW)
    anat_mask = hysteresis_mask(ridge(Mn), valid, ANAT_HIGH, ANAT_LOW)

    # band near the true FOV edge where vignetting starves the activity signal;
    # anatomy alone is trusted there, same as the old MSER segmentation.
    # Pad with a False border first: if suite2p's yrange/xrange span the full
    # frame, `valid` has no False pixel to measure distance from, and the
    # physical FOV edge (where vignetting happens) is otherwise missed.
    dist_to_edge = ndi.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    margin = valid & (dist_to_edge <= MARGIN_PX)

    # geodesic dilation: grow active (or, in the margin, anatomical) seeds
    # along the anatomical ridge
    domain = act_mask | anat_mask
    if CORR_GATE > 0:
        domain &= (maps['corr'] > CORR_GATE) | act_mask
    cur = act_mask | (anat_mask & margin)
    fp = np.ones((3, 3), bool)
    for _ in range(GROW_PX):
        cur = binary_dilation(cur, fp) & domain

    # the ridge response is blurred over RIDGE_SIGMAS; trim back to pixels that
    # are themselves above local background, in anatomy always and in activity
    # too outside the margin (inside it, activity SNR is not trustworthy)
    cur &= (Mn > TRIM_Z) & (margin | (An > TRIM_Z))
    mask = remove_small_objects(cur, MIN_COMP_PIX)
    if DILATE_PX > 0:
        mask = binary_dilation(mask, disk(DILATE_PX))
    mask &= valid
    return mask, A, act_mask, anat_mask


def mask_to_roi_dict(mask):
    '''Skeleton segments -> ROI labels. Returns (roi_dict, label image).'''
    skel = skeletonize(mask)
    nb = ndi.convolve(skel.astype(int), np.ones((3, 3), int), mode='constant') - skel
    branch = skel & (nb > 2)
    seg = skel & ~branch
    lab = label(seg, connectivity=2)
    sizes = np.bincount(lab.ravel())
    drop = sizes < MIN_SEG_LEN
    drop[0] = True
    lab[drop[lab]] = 0
    lab = label(lab > 0, connectivity=2)

    dist, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    keep = mask if MAX_ASSIGN_DIST is None else mask & (dist <= MAX_ASSIGN_DIST)
    roi_lab = np.where(keep, lab[iy, ix], 0)

    roi_dict = {}
    for i, region in enumerate(regionprops(roi_lab), start=1):
        roi_dict[i] = {'xpix': region.coords[:, 1], 'ypix': region.coords[:, 0]}
    # renumber the label image to match dict keys
    roi_lab = np.zeros_like(roi_lab)
    for i, r in roi_dict.items():
        roi_lab[r['ypix'], r['xpix']] = i
    return roi_dict, roi_lab


def overview_figure(session, maps, A, mask, anat_mask, roi_lab, old_mask, out_png):
    mean = maps['mean']
    vmin, vmax = np.percentile(mean, [1, 99.5])
    fig, axs = ps.subplots(2, 3)
    axs = axs.ravel()

    axs[0].imshow(mean, cmap='gray', vmin=vmin, vmax=vmax)
    axs[0].set_title('mean image')
    axs[1].imshow(maps['corr'], cmap='magma', vmin=0, vmax=np.percentile(maps['corr'], 99.5))
    axs[1].set_title('local correlation')
    axs[2].imshow(maps['skew'], cmap='magma', vmin=0, vmax=np.percentile(maps['skew'], 99.5))
    axs[2].set_title('skewness')
    axs[3].imshow(A, cmap='magma', vmin=0, vmax=1)
    axs[3].set_title('activity composite A')

    axs[4].imshow(mean, cmap='gray', vmin=vmin, vmax=vmax)
    overlay = np.zeros((*mask.shape, 4))
    overlay[anat_mask & ~mask] = (1.0, 0.9, 0.2, 0.35)
    overlay[mask] = (1, 0.2, 0.2, 0.55)
    title = 'new mask (red); anatomical ridge left out (yellow)'
    if old_mask is not None:
        overlay[old_mask & ~mask] = (0.2, 0.9, 1.0, 0.7)
        title += '; old MSER ROIs not in new mask (cyan)'
    axs[4].imshow(overlay)
    axs[4].set_title(title)

    # mask outline only, so the underlying pixels stay visible
    axs[5].imshow(mean, cmap='gray', vmin=vmin, vmax=vmax)
    axs[5].contour(mask.astype(float), levels=[0.5], colors='red', linewidths=0.4)
    axs[5].set_title(f'mask outline ({len(np.unique(roi_lab)) - 1} ROI segments)')
    for ax in axs:
        ax.axis('off')
    fig.suptitle(session)
    fig.tight_layout()
    ps.save(fig, out_png, dpi=200)
    plt.close(fig)
