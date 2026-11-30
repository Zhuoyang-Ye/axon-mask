'''
Apply a trained axon U-Net to new sessions (README.md, "U-Net").

    python predict_unet.py MODEL INPUT [INPUT ...] [--out DIR] [--threshold 0.5]

MODEL   a state dict saved by train_unet.py, or the name of a shipped model:
        mean (input: the mean image) | mean_act (mean + activity image),
        i.e. models/unet_<name>.pt
INPUT   a session folder written by run_mask.py (its _ref_mat_mean.npy,
        _ref_mat_act.npy for mean_act, and the valid area in
        _activity_maps.npz), or, for a mean-image model, just a mean image
        (.npy or .tif; e.g. suite2p's meanImg.npy, valid area = whole image)

Both images are locally z-scored over 12 px before the model sees them, as
in training. Images of any size work (padded to a multiple of 8 inside).

Output, beside the input (or in --out/<name>/):
    <name>_unet_<model>_prob.npy   probability per pixel (float16)
    <name>_unet_<model>_mask.npy   probability > threshold, inside the valid area
    <name>_unet_<model>.png        the mean image with the U-Net mask outlined
                                   (red) and, for a session folder, the
                                   pipeline's mask (cyan); Dice in the title
'''
import argparse
import glob
import os
import sys

# MKL builds of numpy (conda's defaults) would load Intel's OpenMP runtime next to
# torch's own copy, which aborts with "OMP: Error #15"; sequential MKL loads none.
# Set before numpy is imported; no effect on OpenBLAS builds (pip).
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from axon_mask import paper_style as ps
from axon_mask import unet as un
from axon_mask.dl_common import dice


def load_model(spec):
    f = spec if os.path.isfile(spec) else os.path.join(HERE, 'models', f'unet_{spec}.pt')
    state = torch.load(f, map_location='cpu', weights_only=True)
    w = state['enc.0.net.0.weight']                      # (base, in_ch, 3, 3)
    model = un.UNet(int(w.shape[1]), base=int(w.shape[0]))
    model.load_state_dict(state)
    model.to(un.DEV).eval()
    tag = os.path.splitext(os.path.basename(f))[0].replace('unet_', '')
    return model, int(w.shape[1]), tag


def read_input(inp, n_in):
    '''(name, out folder, mean, act or None, valid, pipeline mask or None).'''
    if os.path.isdir(inp):
        hits = glob.glob(os.path.join(inp, '*_ref_mat_mean.npy'))
        assert len(hits) == 1, f'{inp}: expected one *_ref_mat_mean.npy, found {len(hits)}'
        name = os.path.basename(hits[0])[:-len('_ref_mat_mean.npy')]
        mean = np.load(hits[0])
        f_act = os.path.join(inp, f'{name}_ref_mat_act.npy')
        act = np.load(f_act) if os.path.exists(f_act) else None
        f_maps = os.path.join(inp, f'{name}_activity_maps.npz')
        if os.path.exists(f_maps):
            with np.load(f_maps) as z:
                valid = z['valid'].astype(bool)
        else:
            valid = np.ones(mean.shape, bool)
        f_mask = os.path.join(inp, f'{name}_axon_mask.npy')
        mask = np.load(f_mask).astype(bool) if os.path.exists(f_mask) else None
        folder = inp
    else:
        name = os.path.splitext(os.path.basename(inp))[0]
        if inp.lower().endswith('.npy'):
            mean = np.load(inp)
        else:
            import tifffile
            mean = tifffile.imread(inp)
        mean = np.asarray(mean, float)
        assert mean.ndim == 2, f'{inp}: expected one 2-D image, got shape {mean.shape}'
        act, mask, valid = None, None, np.ones(mean.shape, bool)
        folder = os.path.dirname(os.path.abspath(inp))
    if n_in == 2 and act is None:
        raise ValueError(f'{inp}: this model needs the activity image too '
                         f'(_ref_mat_act.npy from run_mask.py); use the mean model')
    return name, folder, mean, act, valid, mask


def predict_one(model, n_in, mean, act, valid):
    chans = [un.local_zscore(mean, valid)]
    if n_in == 2:
        chans.append(un.local_zscore(act, valid))
    x = np.stack(chans)[None].astype(np.float32)
    ly, lx = mean.shape
    py, px = (-ly) % 8, (-lx) % 8
    if py or px:
        x = np.pad(x, ((0, 0), (0, 0), (0, py), (0, px)), mode='edge')
    return un.predict(model, x)[0, :ly, :lx]


def figure(name, tag, mean, pred, mask, valid, out_png):
    fig, ax = ps.subplots(1, 1, axes_in=(4, 4))
    ax = np.atleast_1d(ax).ravel()[0]
    lo, hi = np.percentile(mean[valid], [1, 99.5])
    ax.imshow(mean, cmap='gray', vmin=lo, vmax=hi)
    ax.contour(pred.astype(float), levels=[0.5], colors='red', linewidths=0.4)
    title = f'{name}: U-Net {tag} (red)'
    if mask is not None:
        ax.contour(mask.astype(float), levels=[0.5], colors='cyan', linewidths=0.4)
        title += f', pipeline (cyan), Dice {dice(pred, mask, valid):.2f}'
    ax.set_title(title, fontsize=ps.FONT_SIZE * 0.4)
    ax.axis('off')
    ps.save(fig, out_png)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model')
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out', default=None)
    ap.add_argument('--threshold', type=float, default=0.5)
    a = ap.parse_args(argv)
    ps.use_paper_style()
    model, n_in, tag = load_model(a.model)
    print(f'model {tag}: {n_in} input image(s), device {un.DEV}')
    for inp in a.inputs:
        name, folder, mean, act, valid, mask = read_input(inp, n_in)
        prob = predict_one(model, n_in, mean, act, valid)
        pred = (prob > a.threshold) & valid
        d = os.path.join(a.out, name) if a.out else folder
        os.makedirs(d, exist_ok=True)
        stem = os.path.join(d, f'{name}_unet_{tag}')
        np.save(stem + '_prob.npy', prob.astype(np.float16))
        np.save(stem + '_mask.npy', pred)
        figure(name, tag, mean, pred, mask, valid, stem + '.png')
        msg = f'{name}: U-Net mask {pred.sum() / valid.sum():.1%} of the valid area'
        if mask is not None:
            msg += f', Dice vs the pipeline mask {dice(pred, mask, valid):.3f}'
        print(msg + f'  -> {stem}_*')


if __name__ == '__main__':
    main()
