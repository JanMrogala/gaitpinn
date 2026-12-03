#!/usr/bin/env python3
"""data_loading_matched.py - loader of the matched experiment's child datasets (PRE_SPEC.md sections 4, 5.2, 16.4).

Imports camargo/scripts/data_loading.py unchanged and extends it:

  SPLIT_CODES   {train 0, val 1, test_primary 2, test_secondary 3, test_level 4, excluded -1} (code 4 is new)
  EVAL_SPLITS   ('val', 'test_primary', 'test_secondary', 'test_level')
  n_extra_cols(extra)   none 0, tau0 3, Bg 18, all 21, seg 29, segperm 29

  class MatchedDataset(DL.CamargoDataset)
    indices(split)              as the parent, with the code-4 lookup (bitwise the parent's rows for codes 0-3)
    extra_sources(extra)        [(source name, ncols)]: 'tau0n' 3 / 'Bg' 18 (camargo extras) or 'seg'/'segperm' 29
    extra_raw(rows, extra='all')  unscaled extra columns of the rows (camargo: tau0n then Bg row-major; seg/segperm:
                                the subject's row of seg_table.npz gathered by frames.subj)
    extra_stats(extra='all')    (mean, std) float32 of the extra columns over usable code-0 rows (valid, finite Y),
                                frame-weighted, ddof 0, std floor 1e-6.  For 'all' it is the parent's extra_stats()
                                (bitwise; 'tau0' and 'Bg' are its column slices, which are the per-source statistics
                                because every statistic is per column).  'seg'/'segperm': from the per-subject counts of
                                the usable code-0 rows in float64 (sum_s n_s v_s / N and sum_s n_s (v_s - mean)^2 / N).
    extra_features(rows, extra) / model_inputs(rows, extra)   standardised, as the parent, also for seg/segperm
    to_device(device, fields, extra, windows, chunk)
                                extras none/tau0/Bg/all: the parent's to_device unchanged (bitwise, gate C1);
                                seg/segperm: X = [(X - norm.mean) / norm.std, (seg[subj] - mean) / std] computed in
                                float32 torch per chunk exactly as the parent computes its extra columns (gate C5: an
                                AS run equals an A run on a materialised X with these 29 columns appended)
    seg_table()                 the child's seg_table.npz {'subjects', 'columns', 'seg', 'segperm', 'perm_source'}
                                (loaded on first use; children without segment extras need no such file)

  load_dataset(dir, mmap=True) -> MatchedDataset

Runs with numpy 1.26/2.3 and torch 2.5/2.11.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import numpy as np  # noqa: E402

import data_loading as DL  # noqa: E402  (camargo/scripts/data_loading.py, unchanged)

SPLIT_CODES = {**DL.SPLIT_CODES, 'test_level': 4}
SPLIT_NAMES = {code: name for name, code in SPLIT_CODES.items()}
EVAL_SPLITS = ('val', 'test_primary', 'test_secondary', 'test_level')
TEST_SPLITS = ('test_primary', 'test_secondary', 'test_level')
N_TARGETS = DL.N_TARGETS
N_WRENCH = DL.N_WRENCH
N_SEG = 29
SEG_EXTRAS = ('seg', 'segperm')
EXTRA_CHOICES = tuple(DL.EXTRA_SETS) + SEG_EXTRAS
SEG_FILE = 'seg_table.npz'
STD_FLOOR = DL.STD_FLOOR
CHUNK = DL.CHUNK


def extra_set(extra):
    """Canonical extra name: camargo's DL.extra_set, plus 'seg' and 'segperm'."""
    if isinstance(extra, str) and extra in SEG_EXTRAS:
        return extra
    return DL.extra_set(extra)


def n_extra_cols(extra):
    """Number of extra columns appended to the base features: none 0, tau0 3, Bg 18, all 21, seg 29, segperm 29."""
    xs = extra_set(extra)
    return N_SEG if xs in SEG_EXTRAS else DL.n_extra_cols(xs)


def split_code(split):
    """Split code from a code (0, 1, 2, 3, 4, -1) or a name (SPLIT_CODES)."""
    if isinstance(split, (bool, np.bool_)):
        raise TypeError('split must be a code or a name, not a bool')
    if isinstance(split, (int, np.integer)):
        code = int(split)
        if code not in SPLIT_NAMES:
            raise ValueError('unknown split code %d; codes are %s' % (code, sorted(SPLIT_NAMES)))
        return code
    if isinstance(split, str):
        name = split.strip().lower()
        if name in SPLIT_CODES:
            return SPLIT_CODES[name]
        raise ValueError('unknown split %r; names are %s' % (split, sorted(SPLIT_CODES)))
    raise TypeError('split must be an int code or a name, got %s' % type(split).__name__)


class MatchedDataset(DL.CamargoDataset):
    """A child dataset (section 4): camargo CamargoDataset plus split code 4 and the segment extras."""

    def __init__(self, root, mmap=True):
        super().__init__(root, mmap=mmap)
        self._seg = None
        self._seg_stats = {}

    # ------------------------------------------------------------------ rows
    def indices(self, split, require_finite_y=True):
        """Increasing int32 rows of a split (code or name, test_level = 4) with valid == True (and finite Y)."""
        code = split_code(split)
        mask = (self.frames['split'] == code) & self.frames['valid'].astype(bool)
        if require_finite_y:
            mask &= self.finite_y
        return np.flatnonzero(mask).astype(np.int32)

    @property
    def child_digest(self):
        return self.meta.get('child_digest')

    # ------------------------------------------------------------------ segment table
    def seg_table(self):
        """{'subjects' (22,) int, 'columns' (29,), 'seg' (22, 29) float32, 'segperm' (22, 29) float32,
        'perm_source' (22,)} of the child's seg_table.npz (allow_pickle=False)."""
        if self._seg is None:
            path = os.path.join(self.root, SEG_FILE)
            if not os.path.exists(path):
                raise FileNotFoundError('%s: missing %s (needed for the seg/segperm extras)' % (self.root, SEG_FILE))
            with np.load(path, allow_pickle=False) as z:
                t = {k: np.asarray(z[k]) for k in z.files}
            for k in ('subjects', 'seg', 'segperm'):
                if k not in t:
                    raise ValueError('%s lacks %r' % (path, k))
            subj = t['subjects'].astype(np.int64)
            if subj.ndim != 1 or not (np.diff(subj) > 0).all():
                raise ValueError('%s: subjects must be strictly increasing' % path)
            for k in ('seg', 'segperm'):
                if t[k].shape != (subj.size, N_SEG):
                    raise ValueError('%s: %s has shape %s, expected (%d, %d)' % (path, k, t[k].shape, subj.size, N_SEG))
                t[k] = t[k].astype(np.float32, copy=False)
            # row of every frame's subject in the table; every subject of the child must be present
            fs = self.frames['subj'].astype(np.int64)
            pos = np.searchsorted(subj, fs)
            pos_c = np.minimum(pos, subj.size - 1)
            if not (subj[pos_c] == fs).all():
                missing = sorted(set(np.unique(fs).tolist()) - set(subj.tolist()))
                raise ValueError('%s: subjects %s of frames.npz are not in the table' % (path, missing))
            t['frame_pos'] = pos_c
            self._seg = t
        return self._seg

    # ------------------------------------------------------------------ extras
    def extra_sources(self, extra):
        """[(source name, ncols)] of an extra choice."""
        xs = extra_set(extra)
        if xs in SEG_EXTRAS:
            return [(xs, N_SEG)]
        return {'none': [], 'tau0': [('tau0n', N_TARGETS)], 'Bg': [('Bg', N_TARGETS * N_WRENCH)],
                'all': [('tau0n', N_TARGETS), ('Bg', N_TARGETS * N_WRENCH)]}[xs]

    def _seg_raw(self, rows, xs):
        t = self.seg_table()
        return t[xs][t['frame_pos'][np.asarray(rows, dtype=np.int64)]]

    def extra_raw(self, rows, extra='all'):
        """(n, ncols) float32 unscaled extra columns of the rows (camargo order for tau0/Bg/all)."""
        xs = extra_set(extra)
        if xs in SEG_EXTRAS:
            return self._seg_raw(rows, xs)
        full = super().extra_raw(rows)
        sl = DL.EXTRA_SETS[xs]
        if sl is None:
            return np.zeros((np.asarray(rows).shape[0], 0), dtype=np.float32)
        return full if xs == 'all' else np.ascontiguousarray(full[:, sl])

    def extra_stats(self, extra='all'):
        """(mean, std) float32 of the extra columns over usable code-0 rows (frame-weighted, ddof 0, floor 1e-6)."""
        xs = extra_set(extra)
        if xs in SEG_EXTRAS:
            if xs not in self._seg_stats:
                rows = self.indices(0)
                if rows.size == 0:
                    raise ValueError('no split-0 rows with valid frames and finite Y for the %s statistics' % xs)
                t = self.seg_table()
                counts = np.bincount(t['frame_pos'][rows], minlength=t['subjects'].size).astype(np.float64)
                v = t[xs].astype(np.float64)
                n = float(rows.size)
                mean = (counts[:, None] * v).sum(axis=0) / n
                dev = v - mean
                std = np.maximum(np.sqrt((counts[:, None] * dev * dev).sum(axis=0) / n), STD_FLOOR)
                self._seg_stats[xs] = (mean.astype(np.float32), std.astype(np.float32))
            return self._seg_stats[xs]
        mean, std = super().extra_stats()
        sl = DL.EXTRA_SETS[xs]
        if xs == 'all':
            return mean, std
        if sl is None:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        return mean[sl].copy(), std[sl].copy()

    def extra_features(self, rows, extra=True):
        """(n, ncols) float32 standardised extra columns of the rows."""
        xs = extra_set(extra)
        if xs in SEG_EXTRAS:
            mean, std = self.extra_stats(xs)
            return (self.extra_raw(rows, xs) - mean) / std
        return super().extra_features(rows, xs)

    def model_inputs(self, rows, extra=False):
        """Standardised inputs of the rows with the columns of `extra` appended."""
        xs = extra_set(extra)
        if xs in SEG_EXTRAS:
            return np.concatenate([self.features(rows), self.extra_features(rows, xs)], axis=1)
        return super().model_inputs(rows, xs)

    # ------------------------------------------------------------------ device copies
    def to_device(self, device, fields=DL.DEVICE_FIELDS, extra=False, windows=True, chunk=CHUNK):
        """Resident torch tensors (DL.DeviceData).  Extras none/tau0/Bg/all: the parent's method unchanged.
        seg/segperm: X gets the 29 standardised segment columns appended, computed per chunk in float32 torch as the
        parent computes its extra columns; non-finite standardised values are set to 0 and listed as the parent does."""
        xs = extra_set(extra)
        if xs not in SEG_EXTRAS:
            return super().to_device(device, fields=fields, extra=xs, windows=windows, chunk=chunk)
        import torch
        dev = torch.device(device)
        fields = tuple(fields)
        # everything except X through the parent (same arrays, same code)
        dd = super().to_device(device, fields=tuple(f for f in fields if f != 'X'), extra='none', windows=windows,
                               chunk=chunk)
        if 'X' in fields:
            n = self.n_frames
            width = self.n_features + N_SEG
            X = torch.empty((n, width), dtype=torch.float32, device=dev)
            mean = torch.from_numpy(self.norm_mean.copy()).to(dev)
            std = torch.from_numpy(self.norm_std.copy()).to(dev)
            em, es = self.extra_stats(xs)
            em = torch.from_numpy(em.copy()).to(dev)
            es = torch.from_numpy(es.copy()).to(dev)
            t = self.seg_table()
            table = t[xs]
            pos = t['frame_pos']
            bad = []
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                xc = (torch.from_numpy(np.array(self.X[a:b], dtype=np.float32)).to(dev) - mean) / std
                ec = (torch.from_numpy(np.ascontiguousarray(table[pos[a:b]])).to(dev) - em) / es
                xc = torch.cat([xc, ec], dim=1)
                fin = torch.isfinite(xc)
                row_ok = fin.all(dim=1)
                if not bool(row_ok.all()):
                    bad.append(torch.nonzero(~row_ok).flatten().cpu().numpy().astype(np.int64) + a)
                    xc = torch.where(fin, xc, torch.zeros_like(xc))
                X[a:b] = xc
            dd.X = X
            dd.extra = True
            dd.extra_set = xs
            dd.x_nonfinite_rows = np.concatenate(bad) if bad else np.zeros(0, dtype=np.int64)
        return dd


def load_dataset(dir, mmap=True):  # noqa: A002
    """Open a child (or dataset_a7 itself) at `dir` as a MatchedDataset."""
    return MatchedDataset(dir, mmap=mmap)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Loader of the matched children (PRE_SPEC.md 16.4). --counts DIR prints '
                                             'the usable row count per split code (counts only, no values).')
    ap.add_argument('--counts', metavar='DIR')
    a = ap.parse_args()
    if a.counts:
        ds = load_dataset(a.counts)
        print(', '.join('%s %d' % (s, ds.indices(s).size) for s in ('train',) + EVAL_SPLITS))
    else:
        ap.print_help()
