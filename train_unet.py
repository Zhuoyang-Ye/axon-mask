'''
Train and test a U-Net that reproduces the axon mask from each session's mean
image (and activity image) -- the standalone version of the Wang lab's demo 2
(README.md, "U-Net").

    python train_unet.py MASK_DIR OUT_DIR --test A,B --val C [options]
    python train_unet.py MASK_DIR OUT_DIR --loao [options]

MASK_DIR holds one folder per session as run_mask.py writes them (--out):
<session>/<session>_ref_mat_mean.npy, _ref_mat_act.npy, _axon_mask.npy and
_activity_maps.npz (its `valid`), plus, optionally, _reference_mask.npy (a
(Ly, Lx) bool image of ROIs drawn another way, e.g. by hand, to compare
against). The animal is the session name up to its first '-'.

Split by animal, so no test session's animal is trained on:
    --test A1,A2     the test animals
    --val A3         the validation animals (early stopping)
    --loao           instead: every animal held out in turn, the next one
                     (in name order) as validation; the rest train
Options
    --sessions a,b   only these sessions (default: every complete folder)
    --quick          3 epochs, 2 crops per session (a check that it runs)
    --plots-only     redraw from saved metrics (fixed split)
    --force-cache    rebuild OUT_DIR/cache_inputs.npz

Output (OUT_DIR/): models/unet_mean.pt, models/unet_mean_act.pt (state
dicts), predictions/<session>_unet_<mode>.npy (probability, float16),
session_metrics.csv, pr_curves.csv, figures/; with --loao, loao/<animal>/
(the same per held-out animal), loao/session_metrics_all.csv and
figures in loao/.
'''
import argparse
import os
import sys
import time
from pathlib import Path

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

from axon_mask import paper_style as ps
from axon_mask import unet as un

NEEDED = ('_ref_mat_mean.npy', '_ref_mat_act.npy', '_axon_mask.npy', '_activity_maps.npz')
KEYS = ('mean', 'act', 'mask', 'valid', 'ref', 'has_ref')


def find_sessions(mask_dir, picked=None):
    out = []
    for s in sorted(os.listdir(mask_dir)):
        d = os.path.join(mask_dir, s)
        if os.path.isdir(d) and all(os.path.exists(os.path.join(d, s + e)) for e in NEEDED):
            out.append(s)
    if picked:
        missing = [s for s in picked if s not in out]
        assert not missing, f'not complete in {mask_dir}: {missing}'
        out = [s for s in out if s in picked]
    return out


def load_inputs(mask_dir, out_dir, sessions, force=False):
    '''Every session's locally z-scored mean / activity images, mask, valid
    area and optional reference ROIs; cached in OUT_DIR/cache_inputs.npz.'''
    cache = out_dir / 'cache_inputs.npz'
    if cache.exists() and not force:
        with np.load(cache, allow_pickle=False) as z:
            if list(z['sessions']) == sessions:
                un.log(f'inputs: cached ({len(sessions)} sessions)')
                return {k: z[k] for k in ('sessions',) + KEYS}
    un.log(f'inputs: preprocessing {len(sessions)} sessions')
    data = {k: [] for k in KEYS}
    for s in sessions:
        d = os.path.join(mask_dir, s)
        mean = np.load(os.path.join(d, f'{s}_ref_mat_mean.npy'))
        act = np.load(os.path.join(d, f'{s}_ref_mat_act.npy'))
        mask = np.load(os.path.join(d, f'{s}_axon_mask.npy')).astype(bool)
        with np.load(os.path.join(d, f'{s}_activity_maps.npz')) as z:
            valid = z['valid'].astype(bool)
        f_ref = os.path.join(d, f'{s}_reference_mask.npy')
        has = os.path.exists(f_ref)
        ref = np.load(f_ref).astype(bool) if has else np.zeros_like(mask)
        data['mean'].append(un.local_zscore(mean, valid))
        data['act'].append(un.local_zscore(act, valid))
        data['mask'].append(mask)
        data['valid'].append(valid)
        data['ref'].append(ref)
        data['has_ref'].append(has)
    shapes = {m.shape for m in data['mask']}
    assert len(shapes) == 1, f'sessions differ in image size {shapes}: train on one size'
    out = {k: np.stack(v) for k, v in data.items()}
    out['sessions'] = np.array(sessions)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mask_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--test', default=None)
    ap.add_argument('--val', default=None)
    ap.add_argument('--loao', action='store_true')
    ap.add_argument('--sessions', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--plots-only', action='store_true')
    ap.add_argument('--force-cache', action='store_true')
    a = ap.parse_args(argv)
    if not a.loao and not (a.test and a.val):
        ap.error('give --test and --val animals, or --loao')
    ps.use_paper_style()
    out_dir = Path(a.out_dir)
    epochs = 3 if a.quick else un.EPOCHS
    crops = 2 if a.quick else un.CROPS_PER_SESSION
    t0 = time.time()
    un.log(f'device {un.DEV}')
    sessions = find_sessions(a.mask_dir, a.sessions.split(',') if a.sessions else None)
    assert sessions, f'no complete session folders in {a.mask_dir}'
    data = load_inputs(a.mask_dir, out_dir, sessions, force=a.force_cache)
    animals = sorted(set(map(un.animal_of, sessions)))
    un.log(f'{len(sessions)} sessions, {len(animals)} animals; '
           f'reference ROIs for {int(data["has_ref"].sum())}')

    if a.loao:
        all_rows = []
        for k, an in enumerate(animals):
            val_animal = animals[(k + 1) % len(animals)]
            train, val, test = un.split_indices(data['sessions'], (an,), (val_animal,))
            un.log(f'LOAO test {an} (val {val_animal})')
            d = out_dir / 'loao' / an
            metrics = d / 'session_metrics.csv'
            if metrics.exists() and not a.quick:
                rows = un.read_csv(metrics)
                un.log('  cached')
            else:
                rows, pr_rows = un.evaluate_split(data, train, val, test, epochs, crops, d,
                                                  tag=f' [{an}]')
                un.write_csv(metrics, rows)
                un.write_csv(d / 'pr_curves.csv', pr_rows)
            all_rows += rows
        un.write_csv(out_dir / 'loao' / 'session_metrics_all.csv', all_rows)
        un.loao_summary(all_rows, out_dir)
    else:
        test_animals, val_animals = tuple(a.test.split(',')), tuple(a.val.split(','))
        for an in test_animals + val_animals:
            assert an in animals, f'no sessions of animal {an!r} (animals: {animals})'
        train, val, test = un.split_indices(data['sessions'], test_animals, val_animals)
        assert len(train), 'no training sessions left'
        un.log(f'split: train {len(train)}, val {len(val)}, test {len(test)} sessions')
        metrics = out_dir / 'session_metrics.csv'
        if a.plots_only and metrics.exists():
            rows = un.read_csv(metrics)
            f_pr = out_dir / 'pr_curves.csv'
            pr_rows = un.read_csv(f_pr) if f_pr.exists() else []
        else:
            rows, pr_rows = un.evaluate_split(data, train, val, test, epochs, crops, out_dir)
            un.write_csv(metrics, rows)
            un.write_csv(out_dir / 'pr_curves.csv', pr_rows)
        for m in ('thr_mean', 'thr_act', 'unet_mean', 'unet_mean_act', 'pipeline'):
            d = [r['dice'] for r in rows if r['model'] == m]
            im = [r['iou_ref'] for r in rows if r['model'] == m and np.isfinite(r['iou_ref'])]
            un.log(f'  {m:14s} Dice {np.mean(d):.3f}   IoU vs reference '
                   f'{np.mean(im) if im else np.nan:.3f}')
        un.figures(data, rows, pr_rows, out_dir)
    un.log(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
