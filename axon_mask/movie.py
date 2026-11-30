# STANDALONE COPY of 7_Axon_Imaging/GCaMP-axon/helper_axon_movie.py, built by _build_from_lab_code.py on
# 2026-11-30: edit the lab code and rebuild, not this file.
'''
Movie readers for the axon activity mask (gcamp_axon_activity_mask.py,
pass 1): one session's frames, CHUNK_FRAMES at a time, from either

    suite2p's data.bin   the registered int16 frames (bin_chunks)
    the raw TIFFs        the acquisition files data.bin was made from
                         (TiffMovie): channels de-interleaved, then registered
                         here, rigid only

TIFF registration is a numpy port of suite2p's rigid step (suite2p 0.14.4,
registration/register.py and rigid.py; Pachitariu et al. 2017), with the
settings suite2p ran on the GCaMP-axon sessions (their ops.npy) as defaults:
    * shifts measured on the align channel (the red one in GCaMP-axon:
      align_by_chan 2) and applied to the functional channel
    * reference: NIMG_INIT frames evenly spaced over the recording, seeded by
      the frame with the highest mean r to its 19 most correlated frames (pick_initial_reference),
      refined over 8 passes (compute_reference); or a given image, e.g.
      suite2p's own ops['refImg'], which puts the result on data.bin's grid
    * per frame: smoothed over time (Gaussian, SMOOTH_SIGMA_TIME frames),
      clipped to the reference's 1st-99th percentile (NORM_FRAMES), edges
      tapered (sigmoid, 3 x SMOOTH_SIGMA px), whitened phase correlation with
      the reference smoothed by a Gaussian of SMOOTH_SIGMA px, the
      correlation smoothed over time again, its peak within MAX_REG_SHIFT of
      the frame size; the integer shift applied by rolling the frame
    * the valid area: suite2p's crop rule (compute_crop) on the shifts, bad
      frames (outlier shift or low correlation) left out of it
Not ported: the nonrigid step suite2p runs after the rigid one (64 px blocks,
up to 5 px each), bidirectional scan-phase correction (0 px in these
sessions), 1-photon preprocessing. A uint16 TIFF is halved into int16, as
suite2p does; other types are rounded.

Zhuoyang Ye, 2026-11-30
'''
import glob
import os
import re
import time
import warnings

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import medfilt

# registration settings: suite2p's, as in the GCaMP-axon sessions' ops.npy
NIMG_INIT = 300          # frames the reference is built from, evenly spaced
SMOOTH_SIGMA = 1.15      # px, Gaussian on the phase correlation (and the taper's 3x)
SMOOTH_SIGMA_TIME = 1.0  # frames, smoothing over time before and after the correlation
MAX_REG_SHIFT = 0.1      # largest shift, fraction of the smaller frame side
NORM_FRAMES = True       # clip frames to the reference's 1-99th percentile first
TH_BADFRAMES = 1.0       # bad-frame threshold of the crop rule
REF_ITER = 8             # refinement passes of the reference
FFT_BATCH = 100          # frames per FFT (memory); does not change the result


# ═════════════════════════════════════════════════════════════════════════════
# files
# ═════════════════════════════════════════════════════════════════════════════
def _natural_key(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]


def tiff_files(path):
    '''The TIFFs of one recording, in acquisition order: a folder's *.tif /
    *.tiff (not its subfolders), one file, or a glob pattern, sorted by name
    with numbers compared as numbers; a list is kept in its own order.'''
    if isinstance(path, (list, tuple)):
        return [str(p) for p in path]
    path = str(path)
    if os.path.isdir(path):
        files = [os.path.join(path, f) for f in os.listdir(path)
                 if f.lower().endswith(('.tif', '.tiff'))]
    elif os.path.isfile(path):
        files = [path]
    else:
        files = glob.glob(path)
    return sorted(files, key=lambda f: _natural_key(os.path.basename(f)))


def bin_chunks(bin_path, ly, lx, nframes, chunk_frames=500):
    '''suite2p's data.bin (int16, frames of (ly, lx)), chunk_frames at a time.'''
    n_pix = ly * lx
    expected = nframes * n_pix * 2
    actual = os.path.getsize(bin_path)
    if actual != expected:
        raise ValueError(f'{bin_path}: expected {expected} bytes for {nframes} '
                         f'frames of ({ly}, {lx}), found {actual}')
    i0 = 0
    with open(bin_path, 'rb') as fh:
        while i0 < nframes:
            nf = min(chunk_frames, nframes - i0)
            yield np.frombuffer(fh.read(nf * n_pix * 2),
                                dtype=np.int16).reshape(nf, ly, lx)
            i0 += nf


def as_int16(a):
    '''A frame as int16, as suite2p stores it: uint16 halved, int16 as is,
    anything else rounded and clipped.'''
    if a.dtype == np.int16:
        return a
    if a.dtype == np.uint16:
        return (a // 2).astype(np.int16)
    return np.clip(np.rint(a), -32768, 32767).astype(np.int16)


# ═════════════════════════════════════════════════════════════════════════════
# rigid registration (suite2p's, ported)
# ═════════════════════════════════════════════════════════════════════════════
def _centred_grid(ly, lx):
    x = np.arange(lx, dtype=float)
    y = np.arange(ly, dtype=float)
    return np.meshgrid(np.abs(x - x.mean()), np.abs(y - y.mean()))


def spatial_taper(sig, ly, lx):
    xx, yy = _centred_grid(ly, lx)
    my = (ly - 1) / 2 - 2 * sig
    mx = (lx - 1) / 2 - 2 * sig
    return 1. / (1. + np.exp((yy - my) / sig)) * (1. / (1. + np.exp((xx - mx) / sig)))


def gaussian_fft(sig, ly, lx):
    xx, yy = _centred_grid(ly, lx)
    h = np.exp(-np.square(xx / sig) / 2) * np.exp(-np.square(yy / sig) / 2)
    h /= h.sum()
    return np.real(np.fft.fft2(np.fft.ifftshift(h)))


def shift_frames(frames, dy, dx):
    '''Each frame rolled by (-dy, -dx), suite2p's shift_frame.'''
    out = np.empty_like(frames)
    for i, (y, x) in enumerate(zip(dy, dx)):
        out[i] = np.roll(frames[i], (-int(y), -int(x)), axis=(0, 1))
    return out


class RigidAligner:
    '''Phase correlation to one reference image (suite2p's
    compute_reference_masks + register_frames, rigid part).'''

    def __init__(self, ref, smooth_sigma=SMOOTH_SIGMA, max_reg_shift=MAX_REG_SHIFT,
                 norm_frames=NORM_FRAMES):
        ref = np.asarray(ref)
        ly, lx = ref.shape
        if norm_frames:
            self.rmin = np.int16(np.percentile(ref, 1))
            self.rmax = np.int16(np.percentile(ref, 99))
            ref = np.clip(ref, self.rmin, self.rmax)
        else:
            self.rmin = self.rmax = None
        self.mask_mul = spatial_taper(3 * smooth_sigma, ly, lx).astype(np.float32)
        self.mask_off = (ref.mean() * (1. - self.mask_mul)).astype(np.float32)
        cf = np.conj(np.fft.fft2(ref))
        cf /= 1e-5 + np.absolute(cf)
        cf *= gaussian_fft(smooth_sigma, ly, lx)
        self.cf_ref = cf.astype(np.complex64)
        min_dim = min(ly, lx)
        self.lcorr = int(min(np.round(max_reg_shift * min_dim), min_dim // 2))

    def shifts(self, frames, smooth_sigma_time=SMOOTH_SIGMA_TIME, smooth_frames=True):
        '''(dy, dx, peak correlation) of each frame; frames are not changed.
        smooth_sigma_time smooths the correlation over frames, and the frames
        themselves too unless smooth_frames=False (suite2p's reference passes).'''
        x = np.asarray(frames, np.float32)
        if smooth_frames and smooth_sigma_time > 0:
            x = gaussian_filter1d(x, smooth_sigma_time, axis=0)
        if self.rmin is not None:
            x = np.clip(x, self.rmin, self.rmax)
        l = self.lcorr
        cc = np.empty((len(x), 2 * l + 1, 2 * l + 1), np.float32)
        for b0 in range(0, len(x), FFT_BATCH):
            xb = (x[b0:b0 + FFT_BATCH] * self.mask_mul + self.mask_off).astype(np.complex64)
            X = sfft.fft2(xb, axes=(1, 2), workers=-1, overwrite_x=True)
            X /= np.complex64(1e-5) + np.abs(X)
            X *= self.cf_ref
            c = np.real(sfft.ifft2(X, axes=(1, 2), workers=-1, overwrite_x=True))
            cc[b0:b0 + FFT_BATCH] = np.block(
                [[c[:, -l:, -l:], c[:, -l:, :l + 1]],
                 [c[:, :l + 1, -l:], c[:, :l + 1, :l + 1]]])
        if smooth_sigma_time > 0:
            cc = gaussian_filter1d(cc, smooth_sigma_time, axis=0)
        flat = cc.reshape(len(cc), -1)
        k = flat.argmax(1)
        dy, dx = np.unravel_index(k, (2 * l + 1, 2 * l + 1))
        return (dy.astype(np.int32) - l, dx.astype(np.int32) - l,
                flat[np.arange(len(flat)), k].astype(np.float32))


def pick_initial_reference(frames):
    '''The frame with the highest mean r to its 19 most correlated frames, averaged with them.'''
    nimg, ly, lx = frames.shape
    f = frames.reshape(nimg, -1).astype(np.float32)
    f = f - f.mean(1, keepdims=True)
    cc = f @ f.T
    nd = np.sqrt(np.diag(cc))
    cc = cc / np.outer(nd, nd)
    best = np.mean(-np.sort(-cc, axis=1)[:, 1:20], axis=1)
    order = np.argsort(-cc[np.argmax(best)])
    return f[order[:20]].mean(0).reshape(ly, lx)


def compute_reference(frames, smooth_sigma=SMOOTH_SIGMA, max_reg_shift=MAX_REG_SHIFT,
                      smooth_sigma_time=SMOOTH_SIGMA_TIME, n_iter=REF_ITER):
    '''suite2p's compute_reference: an int16 reference image from frames.'''
    frames = np.array(frames, np.int16)
    ref = pick_initial_reference(frames)
    for it in range(n_iter):
        al = RigidAligner(ref, smooth_sigma, max_reg_shift, norm_frames=False)
        dy, dx, cmax = al.shifts(frames, smooth_sigma_time, smooth_frames=False)
        frames = shift_frames(frames, dy, dx)
        nmax = max(2, int(len(frames) * (1. + it) / (2 * n_iter)))
        isort = np.argsort(-cmax)[1:nmax]
        ref = frames[isort].mean(0).astype(np.int16)
        ref = np.roll(ref, (int(np.round(dy[isort].mean())),
                            int(np.round(dx[isort].mean()))), axis=(0, 1))
    return ref


def crop_margins(yoff, xoff, corr, ly, lx, th_badframes=TH_BADFRAMES,
                 max_reg_shift=MAX_REG_SHIFT):
    '''suite2p's compute_crop: (yrange, xrange, badframes).'''
    yoff = np.asarray(yoff, float)
    xoff = np.asarray(xoff, float)
    corr = np.asarray(corr, float)
    w = min((len(yoff) // 2) * 2 - 1, 101)
    bad = np.zeros(len(yoff), bool)
    if w >= 3:
        with np.errstate(divide='ignore', invalid='ignore'):
            dxy = np.hypot(xoff - medfilt(xoff, w), yoff - medfilt(yoff, w))
            dxy = dxy / dxy.mean()
            cxy = corr / medfilt(corr, w)
            bad |= dxy / np.maximum(0, cxy) > th_badframes * 100
    bad |= np.abs(xoff) > max_reg_shift * lx * 0.95
    bad |= np.abs(yoff) > max_reg_shift * ly * 0.95
    if bad.mean() < 0.5:
        ymin = int(np.ceil(np.abs(yoff[~bad]).max()))
        xmin = int(np.ceil(np.abs(xoff[~bad]).max()))
    else:
        warnings.warn('>50% of frames have large movements; registration likely problematic')
        ymin = int(np.ceil(np.abs(yoff).max()))
        xmin = int(np.ceil(np.abs(xoff).max()))
    return [ymin, ly - ymin], [xmin, lx - xmin], bad


# ═════════════════════════════════════════════════════════════════════════════
# TIFF movie
# ═════════════════════════════════════════════════════════════════════════════
class TiffMovie:
    '''A recording stored as TIFF pages, channels interleaved page by page
    (ScanImage: ch1, ch2, ch1, ch2, ...), possibly over several files.

        mov = TiffMovie(folder, nchannels=2, channel=1, align_channel=2)
        mov.prepare()                       # reference + base image
        for chunk in mov.chunks(500): ...   # registered int16 frames
        mov.yoff, mov.xoff, mov.corr        # per-frame shifts, after the loop
        mov.valid(border_px)                # the area every frame covers

    channel, align_channel count from 1. register=False reads the frames as
    they are (TIFFs registered elsewhere, e.g. suite2p's reg_tif). reference:
    an image (align channel) to register to instead of building one.'''

    def __init__(self, files, nchannels=1, channel=1, align_channel=None,
                 register=True, reference=None, nimg_init=NIMG_INIT,
                 smooth_sigma=SMOOTH_SIGMA, smooth_sigma_time=SMOOTH_SIGMA_TIME,
                 max_reg_shift=MAX_REG_SHIFT, norm_frames=NORM_FRAMES,
                 th_badframes=TH_BADFRAMES, verbose=True):
        import tifffile
        self.files = tiff_files(files)
        if not self.files:
            raise FileNotFoundError(f'no TIFF files in {files}')
        align_channel = channel if align_channel is None else align_channel
        if not (1 <= channel <= nchannels and 1 <= align_channel <= nchannels):
            raise ValueError(f'channel {channel} / align channel {align_channel} '
                             f'outside 1..{nchannels}')
        self.nchannels, self.channel, self.align_channel = nchannels, channel, align_channel
        self.register = register
        self.reference = None if reference is None else np.asarray(reference)
        self.nimg_init, self.smooth_sigma = nimg_init, smooth_sigma
        self.smooth_sigma_time, self.max_reg_shift = smooth_sigma_time, max_reg_shift
        self.norm_frames, self.th_badframes = norm_frames, th_badframes
        self.verbose = verbose

        t0 = time.time()
        self._tf = [tifffile.TiffFile(f) for f in self.files]
        n_pages = np.array([len(t.pages) for t in self._tf])
        self._starts = np.concatenate([[0], np.cumsum(n_pages)])
        total = int(self._starts[-1])
        if total % nchannels:
            raise ValueError(f'{total} TIFF pages is not a multiple of {nchannels} channels')
        self.nframes = total // nchannels
        self.ly, self.lx = self._tf[0].pages[0].shape[-2:]
        if self.reference is not None and self.reference.shape != (self.ly, self.lx):
            raise ValueError(f'reference {self.reference.shape} vs frames {(self.ly, self.lx)}')
        if verbose:
            print(f'    {len(self.files)} TIFF files, {total} pages = {self.nframes} frames '
                  f'x {nchannels} channel(s) of ({self.ly}, {self.lx})  '
                  f'({time.time() - t0:.0f} s to index)')
        self.base = None
        self.yoff = self.xoff = self.corr = None
        self._aligner = None

    def close(self):
        for t in self._tf:
            t.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _page(self, i):
        k = int(np.searchsorted(self._starts, i, side='right')) - 1
        return as_int16(self._tf[k].pages[int(i - self._starts[k])].asarray())

    def _frame(self, i, ch):
        return self._page(i * self.nchannels + ch - 1)

    def _pages(self):
        for t in self._tf:
            for p in t.pages:
                yield as_int16(p.asarray())

    def prepare(self):
        '''Reference (if not given) and base image (the functional channel's
        mean over the reference frames, registered): reads NIMG_INIT frames.'''
        if self.base is not None:
            return
        t0 = time.time()
        ix = np.linspace(0, self.nframes, 1 + min(self.nimg_init, self.nframes),
                         dtype=int)[:-1]
        fun = np.stack([self._frame(i, self.channel) for i in ix])
        if not self.register:
            self.base = fun.astype(np.float64).mean(0)
            return
        ali = (fun if self.align_channel == self.channel else
               np.stack([self._frame(i, self.align_channel) for i in ix]))
        if self.reference is None:
            self.reference = compute_reference(ali, self.smooth_sigma, self.max_reg_shift,
                                               self.smooth_sigma_time)
            how = f'built from {len(ix)} frames'
        else:
            how = 'given'
        self._aligner = RigidAligner(self.reference, self.smooth_sigma,
                                     self.max_reg_shift, self.norm_frames)
        dy, dx, _ = self._aligner.shifts(ali, 0)
        self.base = shift_frames(fun, dy, dx).astype(np.float64).mean(0)
        if self.verbose:
            print(f'    reference {how} ({time.time() - t0:.0f} s)')

    def chunks(self, chunk_frames=500):
        '''The functional channel, registered, chunk_frames frames at a time
        (int16). The shifts are measured chunk by chunk, as suite2p does per
        batch (its batch_size 500 = CHUNK_FRAMES), and are in yoff / xoff /
        corr once the last chunk is out.'''
        self.prepare()
        nch = self.nchannels
        pages = self._pages()
        yo, xo, co = [], [], []
        for i0 in range(0, self.nframes, chunk_frames):
            nf = min(chunk_frames, self.nframes - i0)
            buf = np.empty((nf * nch, self.ly, self.lx), np.int16)
            for j in range(nf * nch):
                buf[j] = next(pages)
            fun = buf[self.channel - 1::nch]
            if self.register:
                dy, dx, cm = self._aligner.shifts(buf[self.align_channel - 1::nch],
                                                  self.smooth_sigma_time)
                fun = shift_frames(fun, dy, dx)
                yo.append(dy); xo.append(dx); co.append(cm)
            yield np.ascontiguousarray(fun)
        if self.register:
            self.yoff, self.xoff, self.corr = map(np.concatenate, (yo, xo, co))

    def valid(self, border_px=0):
        '''The area every (good) frame covers after registration: suite2p's
        yrange / xrange, shrunk by border_px. All of the frame unregistered.'''
        if self.register:
            if self.yoff is None:
                raise RuntimeError('valid() needs the shifts: read every chunk first')
            yr, xr, _ = crop_margins(self.yoff, self.xoff, self.corr, self.ly, self.lx,
                                     self.th_badframes, self.max_reg_shift)
        else:
            yr, xr = [0, self.ly], [0, self.lx]
        v = np.zeros((self.ly, self.lx), bool)
        v[yr[0] + border_px:yr[1] - border_px, xr[0] + border_px:xr[1] - border_px] = True
        return v

    def badframes(self):
        if self.yoff is None:
            return None
        return crop_margins(self.yoff, self.xoff, self.corr, self.ly, self.lx,
                            self.th_badframes, self.max_reg_shift)[2]
