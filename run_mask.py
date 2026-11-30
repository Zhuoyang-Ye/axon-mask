'''
Activity-based axon mask of a two-photon recording -- the standalone version
of the Wang lab's gcamp_axon_activity_mask.py (README.md).

    python run_mask.py INPUT [INPUT ...] --out OUT_DIR [options]

INPUT is one recording, either
    a suite2p plane folder holding data.bin + ops.npy (already registered), or
    its raw TIFFs: a folder of *.tif / *.tiff (in name order, numbers compared
    as numbers), one file, or a quoted glob pattern; registered here (rigid).

Options
    --name NAME          the session's name (one INPUT only); default: the
                         folder's name (for suite2p/plane0, the folder above
                         suite2p), or the TIFF's name
    --source auto        bin | tiff | auto (data.bin in INPUT -> bin, else tiff)
    --nchannels 1        TIFF: channels interleaved page by page
    --channel 1          TIFF: the channel to build the mask from (from 1)
    --align-channel C    TIFF: the channel to register on (default --channel)
    --reference FILE     TIFF: register to this image (.npy / .tif), or to
                         suite2p's refImg in an ops.npy, instead of building a
                         reference (with suite2p's refImg the mask lands on
                         data.bin's pixel grid)
    --no-register        TIFF: the frames are registered already
    --force              recompute pass 1 (the temporal maps) even if cached

Output (OUT_DIR/<name>/):
    <name>_activity_maps.npz   pass 1 maps (cache) + `valid` (the registered
                               area); TIFF input also the shifts (yoff, xoff,
                               corrXY, badframes) and the reference (refImg)
    <name>_axon_mask.npy       the mask, (Ly, Lx) bool
    <name>_ROI_dict.npy        mask pixels split into skeleton segments:
                               {i: {'xpix', 'ypix'}} (np.load(..., allow_pickle=True).item())
    <name>_ref_mat_mean.npy    mean image          } the U-Net's inputs
    <name>_ref_mat_act.npy     activity composite  }
and OUT_DIR/mask_overview_png/<name>_mask_overview.png.
'''
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')

from axon_mask import paper_style as ps
from axon_mask import movie as mv
from axon_mask import mask as mk

MAP_KEYS = ('mean', 'std', 'skew', 'corr', 'amp', 'dff')


def session_name(inp):
    p = os.path.normpath(os.path.abspath(inp))
    if os.path.isdir(p):
        if os.path.basename(p).lower() == 'plane0' and \
                os.path.basename(os.path.dirname(p)).lower() == 'suite2p':
            return os.path.basename(os.path.dirname(os.path.dirname(p)))
        return os.path.basename(p)
    if os.path.isfile(p):
        return os.path.splitext(os.path.basename(p))[0]
    return os.path.basename(os.path.dirname(p))         # a glob pattern


def load_reference(path):
    if path is None:
        return None
    if path.lower().endswith('.npy'):
        r = np.load(path, allow_pickle=True)
        if r.dtype == object:                       # suite2p ops.npy
            r = r.item()['refImg']
        return np.asarray(r)
    import tifffile
    return np.asarray(tifffile.imread(path))


def pass1(inp, source, a):
    '''(maps, valid, extra arrays to save, settings) of one recording.'''
    if source == 'bin':
        ops = np.load(os.path.join(inp, 'ops.npy'), allow_pickle=True).item()
        ly, lx, nframes = int(ops['Ly']), int(ops['Lx']), int(ops['nframes'])
        valid = np.zeros((ly, lx), bool)
        b = mk.BORDER_PX
        valid[ops['yrange'][0] + b:ops['yrange'][1] - b,
              ops['xrange'][0] + b:ops['xrange'][1] - b] = True
        base = ops['meanImg'] if np.shape(ops.get('meanImg')) == (ly, lx) else np.zeros((ly, lx))
        print(f'  data.bin: {nframes} frames of ({ly}, {lx})')
        maps = mk.temporal_maps(mv.bin_chunks(os.path.join(inp, 'data.bin'), ly, lx, nframes,
                                              mk.CHUNK_FRAMES), ly, lx, nframes, base)
        return maps, valid, {}
    ref = load_reference(a.reference)
    with mv.TiffMovie(inp, nchannels=a.nchannels, channel=a.channel,
                      align_channel=a.align_channel, register=not a.no_register,
                      reference=ref) as mov:
        mov.prepare()
        maps = mk.temporal_maps(mov.chunks(mk.CHUNK_FRAMES), mov.ly, mov.lx, mov.nframes,
                                mov.base)
        valid = mov.valid(mk.BORDER_PX)
        extra = {}
        if mov.register:
            extra = dict(yoff=mov.yoff, xoff=mov.xoff, corrXY=mov.corr,
                         badframes=mov.badframes(), refImg=mov.reference)
            print(f'  shifts: y {mov.yoff.min()}..{mov.yoff.max()}, '
                  f'x {mov.xoff.min()}..{mov.xoff.max()} px; '
                  f'valid area {valid.sum() / valid.size:.0%} of the frame')
        return maps, valid, extra


def process(inp, name, a):
    source = a.source
    if source == 'auto':
        source = 'bin' if os.path.isfile(os.path.join(inp, 'data.bin')) else 'tiff'
    settings = dict(input=os.path.abspath(inp), source=source)
    if source == 'tiff':
        settings.update(nchannels=a.nchannels, channel=a.channel,
                        align_channel=a.align_channel, register=not a.no_register,
                        reference=None if a.reference is None else os.path.abspath(a.reference))
    out_dir = os.path.join(a.out, name)
    os.makedirs(out_dir, exist_ok=True)
    f_maps = os.path.join(out_dir, f'{name}_activity_maps.npz')

    maps = None
    if os.path.exists(f_maps) and not a.force:
        with np.load(f_maps, allow_pickle=False) as z:
            if 'settings' in z.files and json.loads(str(z['settings'])) == settings:
                maps = {k: z[k] for k in MAP_KEYS}
                valid = z['valid'].astype(bool)
        if maps is not None:
            print(f'{name}: pass 1 cached')
    if maps is None:
        print(f'{name}: pass 1 ({source})')
        maps, valid, extra = pass1(inp, source, a)
        np.savez(f_maps, valid=valid, settings=json.dumps(settings), **extra,
                 **{k: v.astype(np.float32) for k, v in maps.items()})

    mask, A, act_mask, anat_mask = mk.build_mask(maps, valid)
    roi_dict, roi_lab = mk.mask_to_roi_dict(mask)
    n_valid = valid.sum()
    print(f'    activity ridge {act_mask.sum() / n_valid:5.1%} of the valid area, '
          f'anatomical ridge {anat_mask.sum() / n_valid:5.1%}, '
          f'final mask {mask.sum() / n_valid:5.1%}, {len(roi_dict)} ROI segments')
    np.save(os.path.join(out_dir, f'{name}_axon_mask.npy'), mask)
    np.save(os.path.join(out_dir, f'{name}_ROI_dict.npy'), roi_dict)
    np.save(os.path.join(out_dir, f'{name}_ref_mat_mean.npy'), maps['mean'].astype(np.float32))
    np.save(os.path.join(out_dir, f'{name}_ref_mat_act.npy'), A.astype(np.float32))
    png_dir = os.path.join(a.out, 'mask_overview_png')
    os.makedirs(png_dir, exist_ok=True)
    mk.overview_figure(name, maps, A, mask, anat_mask, roi_lab, None,
                       os.path.join(png_dir, f'{name}_mask_overview.png'))
    print(f'    -> {out_dir}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('inputs', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default=None)
    ap.add_argument('--source', choices=('auto', 'bin', 'tiff'), default='auto')
    ap.add_argument('--nchannels', type=int, default=1)
    ap.add_argument('--channel', type=int, default=1)
    ap.add_argument('--align-channel', type=int, default=None)
    ap.add_argument('--reference', default=None)
    ap.add_argument('--no-register', action='store_true')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args(argv)
    if a.align_channel is None:
        a.align_channel = a.channel
    if a.name and len(a.inputs) > 1:
        ap.error('--name needs a single INPUT')
    ps.use_paper_style()
    t0 = time.time()
    for inp in a.inputs:
        name = a.name or session_name(inp)
        try:
            process(inp, name, a)
        except Exception as e:                       # keep going through the list
            print(f'{name}: FAILED -- {e!r}')
            if len(a.inputs) == 1:
                raise
    print(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
