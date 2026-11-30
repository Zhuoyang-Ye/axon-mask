'''
A synthetic two-channel recording to try run_mask.py on (README.md, "Quick
start"): 128 x 128 px, 2000 frames at 30 Hz, written as ScanImage-style TIFFs
(pages alternate green, red; 4 files of 500 frames).

    python make_example_data.py OUT_DIR

    green   axons of baseline fluorescence 4 photons over a background of 2;
            ACTIVE_AXONS of them fire (calcium transients, 0.3 events/s,
            amplitude 1-3 x baseline, decay 0.5 s), SILENT_AXONS do not
    red     every axon, static, 6 photons over a background of 2
    motion  the field is still most of the time, with bouts of rigid
            displacement up to MAX_SHIFT px (both channels)
    noise   Poisson

Also written: truth_active.npy and truth_silent.npy, the (128, 128) bool
footprints of the active and silent axons on the still field's grid.
'''
import os
import sys

import numpy as np
from scipy import ndimage as ndi

SIZE, N_FRAMES, FS = 128, 2000, 30.0
FRAMES_PER_FILE = 500
ACTIVE_AXONS, SILENT_AXONS = 10, 4
MAX_SHIFT = 6
PAD = MAX_SHIFT + 2
SEED = 0


def axon(rng, n):
    '''A smooth random curve across an n x n canvas, ~1.5 px wide.'''
    img = np.zeros((n, n))
    p = rng.uniform(0.2 * n, 0.8 * n, 2)
    ang = rng.uniform(0, 2 * np.pi)
    for _ in range(4 * n):
        ang += rng.normal(0, 0.12)
        p = p + 0.5 * np.array([np.sin(ang), np.cos(ang)])
        if not (0 <= p[0] < n and 0 <= p[1] < n):
            break
        img[int(p[0]), int(p[1])] = 1
    img = ndi.gaussian_filter(img, 0.8)
    return img / img.max()


def transients(rng, n_frames):
    ev = rng.random(n_frames) < 0.3 / FS
    amp = np.where(ev, rng.uniform(1, 3, n_frames), 0)
    kern = np.exp(-np.arange(int(3 * FS)) / (0.5 * FS))
    return np.convolve(amp, kern)[:n_frames]


def motion(rng, n_frames):
    '''Still, with bouts (1-3 s) of displacement up to MAX_SHIFT px.'''
    dy, dx = np.zeros(n_frames), np.zeros(n_frames)
    t = 0
    while t < n_frames:
        t += int(rng.uniform(3, 8) * FS)
        n = int(rng.uniform(1, 3) * FS)
        if t >= n_frames:
            break
        bump = np.sin(np.linspace(0, np.pi, min(n, n_frames - t)))
        dy[t:t + n] = rng.uniform(-MAX_SHIFT, MAX_SHIFT) * bump
        dx[t:t + n] = rng.uniform(-MAX_SHIFT, MAX_SHIFT) * bump
        t += n
    return np.rint(dy).astype(int), np.rint(dx).astype(int)


def main(out_dir):
    import tifffile
    rng = np.random.default_rng(SEED)
    n = SIZE + 2 * PAD
    act = [axon(rng, n) for _ in range(ACTIVE_AXONS)]
    sil = [axon(rng, n) for _ in range(SILENT_AXONS)]
    tr = np.stack([transients(rng, N_FRAMES) for _ in act])
    dy, dx = motion(rng, N_FRAMES)
    red = 2.0 + 6.0 * np.clip(sum(act) + sum(sil), 0, 1.5)
    green0 = 2.0 + 4.0 * np.clip(sum(sil), 0, 1.5)
    A = np.stack(act)

    tif_dir = os.path.join(out_dir, 'tiffs')
    os.makedirs(tif_dir, exist_ok=True)
    crop = lambda img, t: img[PAD + dy[t]:PAD + dy[t] + SIZE, PAD + dx[t]:PAD + dx[t] + SIZE]
    for f0 in range(0, N_FRAMES, FRAMES_PER_FILE):
        pages = []
        for t in range(f0, min(f0 + FRAMES_PER_FILE, N_FRAMES)):
            g = green0 + 4.0 * np.tensordot(1 + tr[:, t], A, 1)
            pages.append(rng.poisson(crop(g, t)).astype(np.int16))
            pages.append(rng.poisson(crop(red, t)).astype(np.int16))
        f = os.path.join(tif_dir, f'example_{f0 // FRAMES_PER_FILE + 1:05d}.tif')
        tifffile.imwrite(f, np.stack(pages))
        print(f'{f}: {len(pages) // 2} frames x 2 channels')
    still = lambda img: img[PAD:PAD + SIZE, PAD:PAD + SIZE]
    np.save(os.path.join(out_dir, 'truth_active.npy'), still(np.max(A, 0)) > 0.3)
    np.save(os.path.join(out_dir, 'truth_silent.npy'), still(np.max(np.stack(sil), 0)) > 0.3)
    print(f'motion: {np.mean((dy != 0) | (dx != 0)):.0%} of frames displaced, '
          f'up to {np.abs(dy).max()} / {np.abs(dx).max()} px')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
