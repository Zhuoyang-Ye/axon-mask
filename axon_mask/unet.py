# STANDALONE COPY of 10_DL_demos/demo2_axon_segmentation/train_unet.py, built by _build_from_lab_code.py on
# 2026-11-30: edit the lab code and rebuild, not this file.
"""U-Net that reproduces the axon mask from a session's mean image (and its
activity image): model, training with early stopping, the learned-threshold
baseline, scoring and figures. The settings are the module constants below
(the lab's values)."""
import csv
import time

import numpy as np
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F

from . import paper_style as ps
from .dl_common import (device, seed_everything, dice, iou, precision_recall,
                        EarlyStopping, count_parameters)


INPUT_MODES = {'mean': ('mean',), 'mean_act': ('mean', 'act')}
LOCNORM_SIGMA = 12
CROP = 256
CROPS_PER_SESSION = 8
BATCH = 8
EPOCHS = 40
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
BASE_CH = 16
SEED = 0
THRESH_GRID = np.linspace(-1.0, 3.0, 41)
PR_THRESHOLDS = np.linspace(0.05, 0.95, 19)

DEV = device()


def log(msg):
    print(msg, flush=True)


def local_zscore(img, valid, sigma=LOCNORM_SIGMA):
    x = np.asarray(img, float).copy()
    if not valid.all():
        _, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
        x[~valid] = x[iy, ix][~valid]
    bg = ndi.gaussian_filter(x, sigma, mode='nearest')
    r = x - bg
    sc = np.sqrt(ndi.gaussian_filter(r * r, sigma, mode='nearest')) + 1e-9
    return (r / sc).astype(np.float32)


def animal_of(session):
    return session.split('-')[0]


def split_indices(sessions, test_animals, val_animals):
    animals = np.array([animal_of(s) for s in sessions])
    test = np.flatnonzero(np.isin(animals, test_animals))
    val = np.flatnonzero(np.isin(animals, val_animals))
    train = np.flatnonzero(~np.isin(animals, tuple(test_animals) + tuple(val_animals)))
    return train, val, test


def stack_inputs(data, idx, channels):
    return np.stack([np.stack([data[c][i] for c in channels]) for i in idx]).astype(np.float32)


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch, base=BASE_CH):
        super().__init__()
        chans = [base, base * 2, base * 4]
        self.enc = nn.ModuleList()
        c = in_ch
        for ch in chans:
            self.enc.append(DoubleConv(c, ch))
            c = ch
        self.bottleneck = DoubleConv(c, base * 8)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        c = base * 8
        for ch in reversed(chans):
            self.up.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.dec.append(DoubleConv(ch * 2, ch))
            c = ch
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.head(x)[:, 0]


def masked_loss(logits, target, valid):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    t = target * valid
    inter = (p * t).sum((1, 2))
    soft_dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    return bce + soft_dice.mean()


def random_crops(x, y, v, n, rng):
    _, _, h, w = x.shape
    xs, ys, vs = [], [], []
    for _ in range(n):
        i = int(rng.integers(0, len(x)))
        r, c = int(rng.integers(0, h - CROP + 1)), int(rng.integers(0, w - CROP + 1))
        cx, cy, cv = x[i, :, r:r + CROP, c:c + CROP], y[i, r:r + CROP, c:c + CROP], v[i, r:r + CROP, c:c + CROP]
        k = int(rng.integers(0, 4))
        cx, cy, cv = np.rot90(cx, k, (1, 2)), np.rot90(cy, k), np.rot90(cv, k)
        if rng.random() < 0.5:
            cx, cy, cv = cx[:, :, ::-1], cy[:, ::-1], cv[:, ::-1]
        xs.append(cx.copy()); ys.append(cy.copy()); vs.append(cv.copy())
    return np.stack(xs), np.stack(ys), np.stack(vs)


@torch.no_grad()
def predict(model, x):
    model.eval()
    out = []
    for i in range(len(x)):
        xi = torch.as_tensor(x[i:i + 1], device=DEV)
        out.append(torch.sigmoid(model(xi))[0].cpu().numpy())
    return np.stack(out)


def val_dice(model, x, mask, valid):
    prob = predict(model, x)
    return float(np.mean([dice(prob[i] > 0.5, mask[i], valid[i]) for i in range(len(x))]))


def train_unet(data, train, val, channels, epochs, crops_per_session, tag):
    x_tr = stack_inputs(data, train, channels)
    y_tr = data['mask'][train].astype(np.float32)
    v_tr = data['valid'][train].astype(np.float32)
    x_va = stack_inputs(data, val, channels)
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    model = UNet(len(channels)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    stopper = EarlyStopping(PATIENCE, 'max')
    log(f'  {tag}: U-Net in={channels}, {count_parameters(model) / 1e6:.2f} M parameters, '
        f'{len(train)} train / {len(val)} val sessions')
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        cx, cy, cv = random_crops(x_tr, y_tr, v_tr, crops_per_session * len(train), rng)
        order = rng.permutation(len(cx))
        losses = []
        for i in range(0, len(order), BATCH):
            b = order[i:i + BATCH]
            xb = torch.as_tensor(cx[b], device=DEV)
            yb = torch.as_tensor(cy[b], device=DEV)
            vb = torch.as_tensor(cv[b], device=DEV)
            opt.zero_grad()
            loss = masked_loss(model(xb), yb, vb)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        vd = val_dice(model, x_va, data['mask'][val], data['valid'][val])
        log(f'    epoch {epoch + 1:3d}: loss {np.mean(losses):.3f}  val Dice {vd:.3f}  '
            f'({time.time() - t0:.0f} s)')
        if stopper.step(vd, model):
            log(f'    early stop; best epoch {stopper.best_epoch + 1}, val Dice {stopper.best:.3f}')
            break
    return stopper.restore(model)


def fit_threshold(data, train, channel):
    scores = []
    for z0 in THRESH_GRID:
        scores.append(np.mean([dice(data[channel][i] > z0, data['mask'][i], data['valid'][i])
                               for i in train]))
    best = THRESH_GRID[int(np.argmax(scores))]
    return float(best), float(np.max(scores))


def score(pred, i, data):
    m, v = data['mask'][i], data['valid'][i]
    pr, rc = precision_recall(pred, m, v)
    row = dict(dice=dice(pred, m, v), iou=iou(pred, m, v), precision=pr, recall=rc)
    row['iou_ref'] = iou(pred, data['ref'][i], v) if data['has_ref'][i] else np.nan
    return row


def evaluate_split(data, train, val, test, epochs, crops_per_session, out_dir, tag=''):
    sessions = data['sessions']
    rows, pr_rows = [], []
    (out_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    (out_dir / 'models').mkdir(parents=True, exist_ok=True)
    for i in test:
        rows.append(dict(session=sessions[i], animal=animal_of(sessions[i]), model='pipeline',
                         dice=1.0, iou=1.0, precision=1.0, recall=1.0,
                         iou_ref=iou(data['mask'][i], data['ref'][i], data['valid'][i])
                         if data['has_ref'][i] else np.nan))
    for channel in ('mean', 'act'):
        z0, train_dice = fit_threshold(data, train, channel)
        log(f'  thr_{channel}: z > {z0:.2f} (train Dice {train_dice:.3f})')
        for i in test:
            rows.append(dict(session=sessions[i], animal=animal_of(sessions[i]), model=f'thr_{channel}',
                             threshold=z0, **score(data[channel][i] > z0, i, data)))
    for mode, channels in INPUT_MODES.items():
        model = train_unet(data, train, val, channels, epochs, crops_per_session, f'unet_{mode}{tag}')
        torch.save(model.state_dict(), out_dir / 'models' / f'unet_{mode}.pt')
        prob = predict(model, stack_inputs(data, test, channels))
        for j, i in enumerate(test):
            np.save(out_dir / 'predictions' / f'{sessions[i]}_unet_{mode}.npy', prob[j].astype(np.float16))
            rows.append(dict(session=sessions[i], animal=animal_of(sessions[i]), model=f'unet_{mode}',
                             **score(prob[j] > 0.5, i, data)))
            for thr in PR_THRESHOLDS:
                pr, rc = precision_recall(prob[j] > thr, data['mask'][i], data['valid'][i])
                pr_rows.append(dict(session=sessions[i], model=f'unet_{mode}', threshold=float(thr),
                                    precision=pr, recall=rc))
    return rows, pr_rows


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return [{k: (float(v) if k not in ('session', 'animal', 'model') and v != '' else v)
                 for k, v in r.items()} for r in csv.DictReader(fh)]


def bars_with_dots(ax, values, labels, colors):
    x = np.arange(len(values))
    means = [np.nanmean(v) if len(v) else np.nan for v in values]
    sems = [np.nanstd(v, ddof=1) / np.sqrt(np.sum(np.isfinite(v))) if np.sum(np.isfinite(v)) > 1 else 0
            for v in values]
    ax.bar(x, means, ps.BAR_WIDTH, yerr=sems, color=colors, edgecolor='none', capsize=0)
    rng = np.random.default_rng(0)
    for i, v in enumerate(values):
        v = np.asarray(v, float)
        ax.plot(i + rng.uniform(-0.15, 0.15, len(v)), v, 'o', color='k', ms=3, alpha=ps.POINT_ALPHA)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ps.bar_panel(ax, len(values))


def figures(data, rows, pr_rows, out_dir):
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    sessions = list(data['sessions'])
    models = ['thr_mean', 'thr_act', 'unet_mean', 'unet_mean_act']
    labels = ['Thr\nmean', 'Thr\nact', 'U-Net\nmean', 'U-Net\nboth']
    colors = ['#bdbdbd', '#969696', '#9ECAE1', '#08519C']
    per = {m: [r['dice'] for r in rows if r['model'] == m] for m in models}

    fig, ax = ps.subplots(1, 1)
    ax = np.atleast_1d(ax).ravel()[0]
    bars_with_dots(ax, [per[m] for m in models], labels, colors)
    ax.set_ylabel('Dice vs pipeline mask')
    ax.set_ylim(0.6, 1)
    n = len(per['unet_mean_act'])
    ax.set_title(f'n={n} test sessions')
    fig.suptitle('Thr = one learned threshold on the z-scored image; both = mean + activity input',
                 fontsize=ps.FONT_SIZE * 0.6)
    ps.save(fig, fig_dir / 'dice_by_model.png', panels=True)
    plt.close(fig)

    mm = ['pipeline', 'unet_mean', 'unet_mean_act']
    has_ref = any(np.isfinite(r['iou_ref']) for r in rows if r['model'] in mm)
    fig, ax = ps.subplots(1, 1)
    ax = np.atleast_1d(ax).ravel()[0]
    vals = [[r['iou_ref'] for r in rows if r['model'] == m and np.isfinite(r['iou_ref'])] for m in mm]
    bars_with_dots(ax, vals, ['Pipeline', 'U-Net\nmean', 'U-Net\nboth'], ['#e6550d', '#9ECAE1', '#08519C'])
    ax.set_ylabel('IoU vs reference ROIs')
    ax.set_title('Agreement with curated ROIs')
    fig.suptitle('Reference ROIs of the same sessions; both = mean + activity input',
                 fontsize=ps.FONT_SIZE * 0.6)
    if has_ref:
        ps.save(fig, fig_dir / 'ref_agreement.png', panels=True)
    plt.close(fig)

    if pr_rows:
        fig, ax = ps.subplots(1, 1)
        ax = np.atleast_1d(ax).ravel()[0]
        for m, c, lab in (('unet_mean', '#9ECAE1', 'U-Net mean'), ('unet_mean_act', '#08519C', 'U-Net mean+act')):
            thr = sorted({r['threshold'] for r in pr_rows if r['model'] == m})
            p, rc = [], []
            for t in thr:
                rr = [r for r in pr_rows if r['model'] == m and r['threshold'] == t
                      and np.isfinite(r['precision'])]
                if rr:
                    p.append(np.mean([r['precision'] for r in rr]))
                    rc.append(np.mean([r['recall'] for r in rr]))
            ax.plot(rc, p, '-', color=c, lw=1.5, label=lab)
        for m, c, lab in (('thr_mean', '#bdbdbd', 'Thr mean'), ('thr_act', '#969696', 'Thr act')):
            rr = [r for r in rows if r['model'] == m]
            if rr:
                ax.plot(np.nanmean([r['recall'] for r in rr]), np.nanmean([r['precision'] for r in rr]),
                        's', color=c, ms=6, label=lab)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Test sessions, mean')
        ps.text_legend(ax)
        ps.save(fig, fig_dir / 'pr_curve.png', panels=True)
        plt.close(fig)

    first = {}
    for r in rows:
        if r['model'] == 'unet_mean_act':
            first.setdefault(r['animal'], r['session'])
    test_sessions = list(first.values())
    if test_sessions:
        zoom = 128
        fig, axs = ps.subplots(len(test_sessions), 2, axes_in=(2.26, 2.26))
        axs = np.atleast_1d(axs).reshape(len(test_sessions), 2)
        for row, s in enumerate(test_sessions):
            i = sessions.index(s)
            f = out_dir / 'predictions' / f'{s}_unet_mean_act.npy'
            if not f.exists():
                continue
            mask, valid = data['mask'][i], data['valid'][i]
            pred = (np.load(f).astype(float) > 0.5) & valid
            rgb = np.zeros((*mask.shape, 3))
            rgb[~valid] = (0.25, 0.25, 0.25)
            rgb[mask & pred] = (1, 1, 1)
            rgb[mask & ~pred] = (1, 0.2, 0.2)
            rgb[~mask & pred] = (0.2, 0.9, 1.0)
            d = dice(pred, mask, valid)
            c0 = (mask.shape[0] - zoom) // 2
            for col, img in enumerate((rgb, rgb[c0:c0 + zoom, c0:c0 + zoom])):
                ax = axs[row, col]
                ax.imshow(img, interpolation='nearest')
                ax.axis('off')
            axs[row, 0].set_title(f'{s}, Dice {d:.2f}', fontsize=ps.FONT_SIZE * 0.5)
            axs[row, 1].set_title(f'centre {zoom} px', fontsize=ps.FONT_SIZE * 0.5)
        fig.suptitle('U-Net (mean + activity) vs pipeline mask: both white, '
                     'pipeline only red, U-Net only cyan', fontsize=ps.FONT_SIZE * 0.6)
        ps.save(fig, fig_dir / 'overlays.png', panels=True)
        plt.close(fig)
    log(f'figures -> {fig_dir}')


def loao_summary(all_rows, out_dir):
    fig, ax = ps.subplots(1, 1)
    ax = np.atleast_1d(ax).ravel()[0]
    animals = sorted({r['animal'] for r in all_rows})
    for m, c, lab in (('unet_mean_act', '#08519C', 'U-Net mean+act'), ('unet_mean', '#9ECAE1', 'U-Net mean'),
                      ('thr_mean', '#636363', 'Thr mean'), ('thr_act', '#bdbdbd', 'Thr act')):
        y = [np.mean([r['dice'] for r in all_rows if r['animal'] == a and r['model'] == m]) for a in animals]
        ax.plot(range(len(animals)), y, '-o', color=c, ms=4, lw=1.2, label=lab)
    ax.set_xticks(range(len(animals)))
    ax.set_xticklabels(animals, rotation=90)
    ax.set_xlabel('Held-out animal')
    ax.set_ylabel('Dice')
    ax.set_ylim(0.7, 1)
    ax.set_title('Leave-one-animal-out')
    fig.suptitle('Mean over the animal\'s sessions', fontsize=ps.FONT_SIZE * 0.6)
    ps.text_legend(ax)
    ps.save(fig, out_dir / 'loao' / 'loao_dice_by_animal.png', panels=True)
    plt.close(fig)
