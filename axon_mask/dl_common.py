# STANDALONE COPY of 10_DL_demos/dl_common.py, built by _build_from_lab_code.py on
# 2026-11-30: edit the lab code and rebuild, not this file.
import ast
import copy
import hashlib
import inspect
import os
import random
import textwrap
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def code_hash(*objects):
    parts = []
    for obj in objects:
        tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
        for node in ast.walk(tree):
            if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                node.body = node.body[1:] or [ast.Pass()]
        parts.append(ast.dump(tree))
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()


def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def seed_everything(seed):
    seed = int(seed) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def _masked(pred, target, valid):
    pred = np.asarray(pred, bool)
    target = np.asarray(target, bool)
    if valid is not None:
        valid = np.asarray(valid, bool)
        pred, target = pred & valid, target & valid
    return pred, target


def dice(pred, target, valid=None):
    p, t = _masked(pred, target, valid)
    denom = p.sum() + t.sum()
    return 1.0 if denom == 0 else 2.0 * np.logical_and(p, t).sum() / denom


def iou(pred, target, valid=None):
    p, t = _masked(pred, target, valid)
    union = np.logical_or(p, t).sum()
    return 1.0 if union == 0 else np.logical_and(p, t).sum() / union


def precision_recall(pred, target, valid=None):
    p, t = _masked(pred, target, valid)
    tp = np.logical_and(p, t).sum()
    precision = tp / p.sum() if p.sum() else np.nan
    recall = tp / t.sum() if t.sum() else np.nan
    return precision, recall


class EarlyStopping:
    def __init__(self, patience=10, mode='min', min_delta=0.0):
        assert mode in ('min', 'max')
        self.patience, self.mode, self.min_delta = patience, mode, min_delta
        self.best = np.inf if mode == 'min' else -np.inf
        self.best_epoch = -1
        self.best_state = None
        self.bad_epochs = 0
        self.epoch = -1

    def improved(self, value):
        if self.mode == 'min':
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, value, model):
        self.epoch += 1
        if np.isfinite(value) and self.improved(value):
            self.best, self.best_epoch, self.bad_epochs = float(value), self.epoch, 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)
        return model


class Logger:
    def __init__(self, name, folder=None):
        folder = Path(folder) if folder else Path.home() / 'dl_demos_logs'
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f'{name}.log'
        self.t0 = time.time()

    def __call__(self, msg):
        line = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}'
        print(line, flush=True)
        try:
            with open(self.path, 'a', encoding='utf-8') as fh:
                fh.write(line + '\n')
        except OSError:
            pass

    def elapsed(self):
        s = time.time() - self.t0
        return f'{s / 60:.1f} min' if s >= 60 else f'{s:.1f} s'


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_numpy(x):
    return x.detach().cpu().numpy()
