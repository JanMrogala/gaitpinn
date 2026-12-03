#!/usr/bin/env python3
"""Loader for dataset_v1: Camargo et al. 2021 frames for right-leg sagittal joint-moment models.

    import data_loading as DL
    ds = DL.load_dataset('/path/to/dataset_v1')        # arrays memory-mapped (mmap=True)
    rows = ds.indices('train')                          # int32, increasing: split 0, valid, finite Y
    x = ds.features(rows)                               # (n, 56) float32 standardised with meta.norm
    dd = ds.to_device('cuda', fields=('X', 'Y', 'tau0n', 'Bg'))   # resident torch tensors

Dataset (dataset_v1, written by build_dataset.py; frames stored trial by trial in trials.csv order)
  X.npy      (N, 56) float32    raw features: 18 q, 18 qd, 18 qdd (the feature coordinates in
                                coord_names order), mass_info, height_m (PRE_SPEC A2 item 5)
  Y.npy      (N, 3) float32     tau_target / mass_model (N m/kg), NaN where the wrench is unknown
  tau0n.npy  (N, 3) float32     tau0[:, target_idx] / mass_model
  Bg.npy     (N, 3, 6) float32  B * 9.80665
  w_bw.npy   (N, 6) float32     w_filt / (mass_model * 9.80665), NaN where unknown;
                                Y = tau0n + einsum('nij,nj->ni', Bg, w_bw) wherever Y is finite
  frames.npz                    valid, stance, subj, mode, cond, label_id, trial_id, split (N,)
  trials.csv                    one row per trial; start_row and n_frames locate its frames
  meta.json                     feature_names, target_names, norm {mean, std} (split 0, valid,
                                finite Y; std floor 1e-6), labels, counts, created, ...

Row selection: every model and metric uses only frames with valid == True and finite Y
(indices()).  Split codes: 0 train, 1 val, 2 test_primary, 3 test_secondary, -1 excluded.

Inputs: (X - meta.norm.mean) / max(meta.norm.std, 1e-6) in float32 (features(), to_device()).
Opening a dataset whose norm.std is at the 1e-6 floor for some feature (constant over the training
frames, e.g. mass_info and height_m in a build with one training subject) prints a WARNING to
stderr and lists those features in .norm_floored: such a build is fit for code tests only.
Model D also receives 21 extra inputs, tau0n (3) and Bg flattened row-major (18, index 3 + 6 i + j
for Bg[:, i, j]), standardised with the mean and standard deviation (ddof 0, floor 1e-6) of the
rows that define meta.norm (split 0, valid, finite Y), computed here (extra_stats()).

Model G windows: the window of a centre row i is rows i-100 .. i+100 (201 frames, 1 s) of the
centre frame's own trial, [start_row, start_row + n_frames) of trials.csv.  Rows outside that
trial are filled by EDGE REPLICATION (indices clamped to the trial's first or last frame;
padding='replicate', the choice used by train.py).  padding='zero' (zeros plus the in-trial mask)
is available but unused.  Valid frames lie >= 0.5 s (100 frames) from both trial ends (A1 item
4(b)), so windows of valid centre frames normally need no padding at all; window_clipped()
counts the exceptions.  Windows are gathered per batch by index arithmetic; no N x 201 x 56
array is ever built.

Model G tiles (shared sequence computation, train.py; models.TCN.forward_sequence).  A tile is a
run of T = tile_len consecutive frames of ONE trial, anchored at the trial start: tile k of a trial
with rows [start, end) covers rows [start + k T, min(start + (k + 1) T, end)).  list_tiles() /
CamargoDataset.tiles() list, for a set of selected rows, every tile that contains at least one of
them (first row, trial, k, number of selected rows in it) plus, per selected row, its tile and
offset in the tile.  DeviceData.gather_tiles(first, T, halo) returns the inputs of rows first - halo
.. first + T - 1 + halo of each tile's own trial, positions outside [start, end) clamped to start or
end - 1 (EDGE REPLICATION, the same values gather_windows(padding='replicate') puts into a window),
the row index of each of the T output positions (clamped into the trial) and the mask of the
positions that exist in the trial (the last tile of a trial may be shorter than T).  The TCN
output at tile position j is then the centre output of the window of row first + j.

Non-finite inputs: to_device() replaces non-finite standardised inputs by 0 and lists the rows
(DeviceData.x_nonfinite_rows); train.py refuses to run if any such row is a selected
(train/val/test) row, so these zeros can only enter as TCN context frames.

Runs with numpy 1.26/2.3, pandas 2.2/2.3 and torch 2.5/2.11 (torch is imported only by
to_device() and DeviceData).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPLIT_CODES = {'train': 0, 'val': 1, 'test_primary': 2, 'test_secondary': 3, 'excluded': -1}
SPLIT_NAMES = {code: name for name, code in SPLIT_CODES.items()}
EVAL_SPLITS = ('val', 'test_primary', 'test_secondary')
MODE_NAMES = ('treadmill', 'levelground', 'ramp', 'stair')
TARGET_NAMES = ('hip_flexion_r', 'knee_angle_r', 'ankle_angle_r')
N_TARGETS = 3
N_WRENCH = 6
N_EXTRA = N_TARGETS + N_TARGETS * N_WRENCH      # model D: tau0n (3) + Bg flattened (18)
# Named subsets of the 21 extra columns (exp_physinputs, camargo/PRE_SPEC.md A11, dimitrov D5):
# 'all' = tau0n + Bg (the model-D input), 'tau0' = tau0n only, 'Bg' = the 18 Bg entries only.
EXTRA_SETS = {'none': None, 'all': slice(0, N_EXTRA), 'tau0': slice(0, N_TARGETS),
              'Bg': slice(N_TARGETS, N_EXTRA)}


def extra_set(extra):
    """Canonical name of an extra-column choice: True -> 'all', False/None -> 'none', or a key of
    EXTRA_SETS unchanged."""
    if extra is True:
        return 'all'
    if extra is False or extra is None:
        return 'none'
    if isinstance(extra, str) and extra in EXTRA_SETS:
        return extra
    raise ValueError(f'extra must be a bool or one of {tuple(EXTRA_SETS)}, got {extra!r}')


def n_extra_cols(extra):
    """Number of extra columns appended to the 48 features for the choice `extra`."""
    sl = EXTRA_SETS[extra_set(extra)]
    return 0 if sl is None else sl.stop - sl.start
WINDOW = 201
HALF_WINDOW = (WINDOW - 1) // 2
WINDOW_PADDING = 'replicate'
STD_FLOOR = 1e-6
CHUNK = 1 << 20
DEVICE_FIELDS = ('X', 'Y', 'tau0n', 'Bg', 'w_bw')
FRAME_KEYS = ('valid', 'stance', 'subj', 'mode', 'cond', 'label_id', 'trial_id', 'split')
FILES = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy', 'frames.npz', 'trials.csv',
         'meta.json')


def split_code(split):
    """Split code from a code (0, 1, 2, 3, -1) or a name ('train', 'val', 'test_primary',
    'test_secondary', 'excluded')."""
    if isinstance(split, (bool, np.bool_)):
        raise TypeError('split must be a code or a name, not a bool')
    if isinstance(split, (int, np.integer)):
        code = int(split)
        if code not in SPLIT_NAMES:
            raise ValueError(f'unknown split code {code}; codes are {sorted(SPLIT_NAMES)}')
        return code
    if isinstance(split, str):
        name = split.strip().lower()
        if name in SPLIT_CODES:
            return SPLIT_CODES[name]
        raise ValueError(f'unknown split {split!r}; names are {sorted(SPLIT_CODES)}')
    raise TypeError(f'split must be an int code or a name, got {type(split).__name__}')


def subject_name(code):
    """'AB06' from the frames.subj number 6."""
    return 'AB%02d' % int(code)


class CamargoDataset:
    """dataset_v1 arrays (memory-mapped when mmap=True) plus row selection and input scaling.

    Attributes: root, X, Y, tau0n, Bg, w_bw (np arrays or read-only memmaps), frames (dict of
    in-memory arrays from frames.npz), trials (pandas DataFrame), meta (dict), norm_mean and
    norm_std (float32, std floored at 1e-6), norm_floored (names of the features whose
    meta.norm.std is at the floor; a WARNING is printed when there are any), trial_start and
    trial_n (int64 per trial).
    """

    def __init__(self, root, mmap=True):
        self.root = os.path.abspath(root)
        missing = [f for f in FILES if not os.path.exists(os.path.join(self.root, f))]
        if missing:
            raise FileNotFoundError(f'{self.root}: missing {missing}')
        self.mmap = bool(mmap)
        mmap_mode = 'r' if mmap else None
        self.X = self._npy('X.npy', mmap_mode)
        self.Y = self._npy('Y.npy', mmap_mode)
        self.tau0n = self._npy('tau0n.npy', mmap_mode)
        self.Bg = self._npy('Bg.npy', mmap_mode)
        self.w_bw = self._npy('w_bw.npy', mmap_mode)
        with np.load(os.path.join(self.root, 'frames.npz'), allow_pickle=False) as z:
            self.frames = {k: np.asarray(z[k]) for k in z.files}
        self.trials = pd.read_csv(os.path.join(self.root, 'trials.csv'))
        with open(os.path.join(self.root, 'meta.json')) as f:
            self.meta = json.load(f)
        self._check()
        norm = self.meta['norm']
        self.norm_mean = np.asarray(norm['mean'], dtype=np.float32)
        self.norm_std = np.maximum(np.asarray(norm['std'], dtype=np.float32), np.float32(STD_FLOOR))
        raw_std = np.asarray(norm['std'], dtype=np.float64)
        names = self.feature_names or [f'x{i}' for i in range(raw_std.size)]
        self.norm_floored = [nm for nm, s in zip(names, raw_std) if not s > STD_FLOOR * (1 + 1e-6)]
        if self.norm_floored:
            print(f'WARNING: {self.root}: meta.json norm.std is at the floor {STD_FLOOR:g} for '
                  f'{", ".join(self.norm_floored)} (constant over the training frames); the '
                  'standardised values of other subjects become huge: fit for code tests only',
                  file=sys.stderr, flush=True)
        self.trial_start = self.trials['start_row'].to_numpy(dtype=np.int64)
        self.trial_n = self.trials['n_frames'].to_numpy(dtype=np.int64)
        self._finite_y = None
        self._extra_stats = None

    def _npy(self, name, mmap_mode):
        return np.load(os.path.join(self.root, name), mmap_mode=mmap_mode, allow_pickle=False)

    def _check(self):
        if self.X.ndim != 2:
            raise ValueError(f'X.npy must be 2-D, has shape {self.X.shape}')
        n, d = self.X.shape
        want = {'Y': (n, N_TARGETS), 'tau0n': (n, N_TARGETS), 'Bg': (n, N_TARGETS, N_WRENCH),
                'w_bw': (n, N_WRENCH)}
        for name, shape in want.items():
            got = tuple(getattr(self, name).shape)
            if got != shape:
                raise ValueError(f'{name}.npy has shape {got}, expected {shape}')
        for k in FRAME_KEYS:
            if k not in self.frames:
                raise ValueError(f'frames.npz lacks {k!r}')
            if self.frames[k].shape != (n,):
                raise ValueError(f'frames.npz {k!r} has shape {self.frames[k].shape}, expected ({n},)')
        norm = self.meta.get('norm') or {}
        for k in ('mean', 'std'):
            if len(norm.get(k, ())) != d:
                raise ValueError(f'meta.json norm.{k} has {len(norm.get(k, ()))} values, X has {d} columns')
        names = self.meta.get('feature_names')
        if names is not None and len(names) != d:
            raise ValueError(f'meta.json feature_names has {len(names)} names, X has {d} columns')
        for c in ('trial_id', 'start_row', 'n_frames'):
            if c not in self.trials.columns:
                raise ValueError(f'trials.csv lacks column {c!r}')
        t = len(self.trials)
        if t == 0:
            raise ValueError('trials.csv has no rows')
        tid = self.trials['trial_id'].to_numpy(dtype=np.int64)
        start = self.trials['start_row'].to_numpy(dtype=np.int64)
        nfr = self.trials['n_frames'].to_numpy(dtype=np.int64)
        if not np.array_equal(tid, np.arange(t)):
            raise ValueError('trials.csv trial_id must be 0 .. T-1 in row order')
        if (nfr < 0).any():
            raise ValueError('trials.csv n_frames must be >= 0')
        expect = np.concatenate([[0], np.cumsum(nfr)[:-1]])
        if not np.array_equal(start, expect):
            k = int(np.flatnonzero(start != expect)[0])
            raise ValueError(f'trials.csv start_row not contiguous at trial {k}: {start[k]} != {expect[k]}')
        if int(nfr.sum()) != n:
            raise ValueError(f'trials.csv n_frames sum to {int(nfr.sum())}, arrays have {n} rows')
        if not np.array_equal(self.frames['trial_id'].astype(np.int64), np.repeat(np.arange(t), nfr)):
            raise ValueError('frames.npz trial_id disagrees with trials.csv start_row / n_frames')

    # ------------------------------------------------------------------ sizes and names
    @property
    def n_frames(self):
        return int(self.X.shape[0])

    @property
    def n_features(self):
        return int(self.X.shape[1])

    @property
    def n_trials(self):
        return int(len(self.trials))

    @property
    def feature_names(self):
        return list(self.meta.get('feature_names') or [])

    @property
    def target_names(self):
        return list(self.meta.get('target_names') or TARGET_NAMES)

    # ------------------------------------------------------------------ row selection
    @property
    def finite_y(self):
        """(N,) bool: all three targets finite."""
        if self._finite_y is None:
            out = np.empty(self.n_frames, dtype=bool)
            for a in range(0, self.n_frames, CHUNK):
                b = min(self.n_frames, a + CHUNK)
                out[a:b] = np.isfinite(np.asarray(self.Y[a:b])).all(axis=1)
            self._finite_y = out
        return self._finite_y

    def indices(self, split, require_finite_y=True):
        """Increasing int32 rows of a split (code or name) with valid == True (and finite Y)."""
        code = split_code(split)
        mask = (self.frames['split'] == code) & self.frames['valid'].astype(bool)
        if require_finite_y:
            mask &= self.finite_y
        return np.flatnonzero(mask).astype(np.int32)

    def subject_ids(self, rows):
        """frames.subj (int16, e.g. 6 for AB06) of the rows, for per-subject metrics."""
        return self.frames['subj'][np.asarray(rows)]

    def stance(self, rows):
        """frames.stance (= stance_r) of the rows as bool; swing = ~stance."""
        return self.frames['stance'][np.asarray(rows)].astype(bool)

    # ------------------------------------------------------------------ inputs
    def normalise(self, x):
        """(x - norm.mean) / norm.std in float32."""
        return (np.asarray(x, dtype=np.float32) - self.norm_mean) / self.norm_std

    normalize = normalise

    def features(self, rows):
        """(n, 56) float32 standardised features of the rows."""
        return self.normalise(self.X[np.asarray(rows)])

    def extra_raw(self, rows):
        """(n, 21) float32: tau0n (3) then Bg flattened row-major (18), unscaled."""
        rows = np.asarray(rows)
        t0 = np.asarray(self.tau0n[rows], dtype=np.float32)
        bg = np.asarray(self.Bg[rows], dtype=np.float32).reshape(rows.shape[0], N_TARGETS * N_WRENCH)
        return np.concatenate([t0, bg], axis=1)

    def _extra_raw_slice(self, a, b):
        t0 = np.asarray(self.tau0n[a:b], dtype=np.float32)
        bg = np.asarray(self.Bg[a:b], dtype=np.float32).reshape(b - a, N_TARGETS * N_WRENCH)
        return np.concatenate([t0, bg], axis=1)

    def extra_stats(self):
        """(mean, std) float32 (21,) of extra_raw over split-0 rows with valid and finite Y."""
        if self._extra_stats is None:
            rows = self.indices(0)
            if rows.size == 0:
                raise ValueError('no split-0 rows with valid frames and finite Y for the model-D statistics')
            total = np.zeros(N_EXTRA)
            for a in range(0, rows.size, CHUNK):
                total += self.extra_raw(rows[a:a + CHUNK]).astype(np.float64).sum(axis=0)
            mean = total / rows.size
            sq = np.zeros(N_EXTRA)
            for a in range(0, rows.size, CHUNK):
                dev = self.extra_raw(rows[a:a + CHUNK]).astype(np.float64) - mean
                sq += (dev * dev).sum(axis=0)
            std = np.maximum(np.sqrt(sq / rows.size), STD_FLOOR)
            self._extra_stats = (mean.astype(np.float32), std.astype(np.float32))
        return self._extra_stats

    def extra_features(self, rows, extra=True):
        """(n, 21) float32 standardised model-D extras (or the columns of the set `extra`)."""
        sl = EXTRA_SETS[extra_set(extra)]
        if sl is None:
            return np.zeros((np.asarray(rows).shape[0], 0), dtype=np.float32)
        mean, std = self.extra_stats()
        return ((self.extra_raw(rows) - mean) / std)[:, sl]

    def model_inputs(self, rows, extra=False):
        """Standardised inputs of the rows: (n, 48), or (n, 48 + k) with the k extra columns of
        `extra` appended (True / 'all': the 21 model-D columns; 'tau0': 3; 'Bg': 18)."""
        x = self.features(rows)
        xs = extra_set(extra)
        if xs != 'none':
            x = np.concatenate([x, self.extra_features(rows, xs)], axis=1)
        return x

    # ------------------------------------------------------------------ windows (model G)
    def trial_bounds(self, rows):
        """[start, end) rows of each row's own trial (int64 arrays)."""
        rows = np.asarray(rows, dtype=np.int64)
        tid = self.frames['trial_id'][rows].astype(np.int64)
        start = self.trial_start[tid]
        return start, start + self.trial_n[tid]

    def window_rows(self, centre, half=HALF_WINDOW):
        """numpy reference: (rows (n, 2 half + 1) int64 clamped to the own trial, inside mask)."""
        c = np.asarray(centre, dtype=np.int64)
        start, end = self.trial_bounds(c)
        raw = c[:, None] + np.arange(-half, half + 1, dtype=np.int64)[None, :]
        inside = (raw >= start[:, None]) & (raw < end[:, None])
        rows = np.minimum(np.maximum(raw, start[:, None]), end[:, None] - 1)
        return rows, inside

    def tiles(self, rows, tile_len):
        """Tiles (model G) containing at least one of the rows; see list_tiles()."""
        return list_tiles(rows, self.frames['trial_id'], self.trial_start,
                          self.trial_start + self.trial_n, tile_len)

    def window_clipped(self, centre, half=HALF_WINDOW):
        """(n,) bool: the centred window of 2 half + 1 frames extends beyond the own trial."""
        c = np.asarray(centre, dtype=np.int64)
        start, end = self.trial_bounds(c)
        return (c - half < start) | (c + half > end - 1)

    # ------------------------------------------------------------------ device copies
    def to_device(self, device, fields=DEVICE_FIELDS, extra=False, windows=True, chunk=CHUNK):
        """Resident torch tensors of all N rows (DeviceData).

        fields: subset of ('X', 'Y', 'tau0n', 'Bg', 'w_bw').  'X' is stored standardised; with
        extra=True it has the 21 standardised model-D columns appended.  windows=True also stores
        trial_id per row and trial_start / trial_end per trial for window gathering.  Arrays are
        copied in chunks of `chunk` rows, so no second full host copy is made.  extra may also be
        a set name ('none', 'tau0', 'Bg', 'all'; see EXTRA_SETS).
        """
        import torch
        dev = torch.device(device)
        fields = tuple(fields)
        unknown = sorted(set(fields) - set(DEVICE_FIELDS))
        if unknown:
            raise ValueError(f'unknown fields {unknown}; choose from {DEVICE_FIELDS}')
        n = self.n_frames
        dd = DeviceData(dev)
        xs = extra_set(extra)
        sl = EXTRA_SETS[xs]
        if 'X' in fields:
            width = self.n_features + n_extra_cols(xs)
            X = torch.empty((n, width), dtype=torch.float32, device=dev)
            mean = torch.from_numpy(self.norm_mean.copy()).to(dev)
            std = torch.from_numpy(self.norm_std.copy()).to(dev)
            if sl is not None:
                em, es = self.extra_stats()
                em = torch.from_numpy(em[sl].copy()).to(dev)
                es = torch.from_numpy(es[sl].copy()).to(dev)
            bad = []
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                xc = (torch.from_numpy(np.array(self.X[a:b], dtype=np.float32)).to(dev) - mean) / std
                if sl is not None:
                    ec = (torch.from_numpy(np.ascontiguousarray(self._extra_raw_slice(a, b)[:, sl])).to(dev) - em) / es
                    xc = torch.cat([xc, ec], dim=1)
                fin = torch.isfinite(xc)
                row_ok = fin.all(dim=1)
                if not bool(row_ok.all()):
                    bad.append(torch.nonzero(~row_ok).flatten().cpu().numpy().astype(np.int64) + a)
                    xc = torch.where(fin, xc, torch.zeros_like(xc))
                X[a:b] = xc
            dd.X = X
            dd.extra = xs != 'none'
            dd.extra_set = xs
            dd.x_nonfinite_rows = np.concatenate(bad) if bad else np.zeros(0, dtype=np.int64)
        for name in ('Y', 'tau0n', 'Bg', 'w_bw'):
            if name in fields:
                arr = getattr(self, name)
                t = torch.empty(tuple(arr.shape), dtype=torch.float32, device=dev)
                for a in range(0, n, chunk):
                    b = min(n, a + chunk)
                    t[a:b] = torch.from_numpy(np.array(arr[a:b], dtype=np.float32)).to(dev)
                setattr(dd, name, t)
        if windows:
            dd.trial_id = torch.from_numpy(self.frames['trial_id'].astype(np.int64)).to(dev)
            dd.trial_start = torch.from_numpy(self.trial_start.copy()).to(dev)
            dd.trial_end = torch.from_numpy(self.trial_start + self.trial_n).to(dev)
            # host copies for tile lists (list_tiles); trial_id is a reference, not a copy
            dd.host_trial_id = self.frames['trial_id']
            dd.host_trial_start = self.trial_start.copy()
            dd.host_trial_end = self.trial_start + self.trial_n
        return dd


class DeviceData:
    """Resident torch tensors of one dataset on one device (built by CamargoDataset.to_device).

    X (N, 56 or 77) standardised float32; Y, tau0n, Bg, w_bw float32 as in the files (None if not
    requested); trial_id (N,), trial_start (T,), trial_end (T,) int64 (exclusive end) if windows,
    and their host (numpy) versions host_trial_id, host_trial_start, host_trial_end.
    """

    def __init__(self, device):
        self.device = device
        self.X = self.Y = self.tau0n = self.Bg = self.w_bw = None
        self.extra = False
        self.trial_id = self.trial_start = self.trial_end = None
        self.host_trial_id = self.host_trial_start = self.host_trial_end = None
        self.x_nonfinite_rows = np.zeros(0, dtype=np.int64)

    def tiles(self, rows, tile_len):
        """Tiles (model G) containing at least one of the rows; see list_tiles()."""
        if self.host_trial_id is None:
            raise RuntimeError('tiles need to_device(..., windows=True)')
        return list_tiles(rows, self.host_trial_id, self.host_trial_start, self.host_trial_end,
                          tile_len)

    def gather_tiles(self, tile_rows, tile_len, halo):
        """Inputs of trial-anchored tiles for TCN.forward_sequence.

        tile_rows: int64 tensor (S,) of the tiles' first rows (TileList.first).  Returns
          x        (S, C, tile_len + 2 halo) float32 standardised inputs of rows first - halo ..
                   first + tile_len - 1 + halo, clamped into the tile's own trial (edge replication)
          rows     (S, tile_len) int64 row of each output position, clamped into the trial
          in_trial (S, tile_len) bool: the position exists in the trial (first + j < end)
        Non-finite inputs were already set to 0 by to_device()."""
        import torch
        if self.trial_id is None:
            raise RuntimeError('tiles need to_device(..., windows=True)')
        tid = self.trial_id[tile_rows]
        start = self.trial_start[tid].unsqueeze(1)
        last = (self.trial_end[tid] - 1).unsqueeze(1)
        first = tile_rows.unsqueeze(1)
        offs = torch.arange(-halo, tile_len + halo, dtype=tile_rows.dtype, device=tile_rows.device)
        ctx = torch.minimum(torch.maximum(first + offs.unsqueeze(0), start), last)
        x = self.X[ctx].transpose(1, 2).contiguous()
        raw = first + offs[halo:halo + tile_len].unsqueeze(0)
        in_trial = raw <= last
        rows = torch.minimum(raw, last)
        return x, rows, in_trial

    def rows(self, idx):
        """int64 index tensor on the device."""
        import torch
        return torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.device)

    def window_rows(self, centre, lo=-HALF_WINDOW, hi=HALF_WINDOW):
        """Rows centre+lo .. centre+hi clamped to each centre's own trial (edge replication) and
        the inside-trial mask, both (B, hi - lo + 1); centre is an int64 tensor (B,)."""
        import torch
        if self.trial_id is None:
            raise RuntimeError('windows need to_device(..., windows=True)')
        tid = self.trial_id[centre]
        start = self.trial_start[tid].unsqueeze(1)
        last = (self.trial_end[tid] - 1).unsqueeze(1)
        offs = torch.arange(lo, hi + 1, dtype=centre.dtype, device=centre.device)
        raw = centre.unsqueeze(1) + offs.unsqueeze(0)
        inside = (raw >= start) & (raw <= last)
        rows = torch.minimum(torch.maximum(raw, start), last)
        return rows, inside

    def gather_windows(self, centre, lo=-HALF_WINDOW, hi=HALF_WINDOW, padding=WINDOW_PADDING):
        """(B, C, hi - lo + 1) input windows for Conv1d and the inside mask (B, hi - lo + 1).

        padding='replicate': frames outside the trial repeat its first/last frame (train.py);
        padding='zero': they are zeros and the caller may append the mask as a channel."""
        rows, inside = self.window_rows(centre, lo, hi)
        x = self.X[rows]
        if padding == 'zero':
            x = x * inside.unsqueeze(2).to(x.dtype)
        elif padding != 'replicate':
            raise ValueError(f"padding must be 'replicate' or 'zero', got {padding!r}")
        return x.transpose(1, 2).contiguous(), inside


class TileList:
    """Trial-anchored tiles of tile_len frames that contain at least one selected row (list_tiles).

    Per tile (increasing first row): first (int64 first row = trial start + k tile_len), trial
    (int64), k (int64 tile index in its trial), end (int64 exclusive end, min(first + tile_len,
    trial end)), n_sel (int64 number of selected rows in the tile, >= 1).  Per selected row (in the
    order given, which must be increasing): row_tile (int64 index into the tile arrays) and
    row_offset (int64 position in the tile, 0 .. tile_len - 1).  rows: the selected rows (int64).
    """

    def __init__(self, rows, first, trial, k, end, n_sel, row_tile, row_offset, tile_len):
        self.rows, self.first, self.trial, self.k, self.end = rows, first, trial, k, end
        self.n_sel, self.row_tile, self.row_offset = n_sel, row_tile, row_offset
        self.tile_len = int(tile_len)

    @property
    def n_tiles(self):
        return int(self.first.size)

    @property
    def n_rows(self):
        return int(self.rows.size)

    def subset(self, tile_idx):
        """TileList of the tiles tile_idx (any order; sorted here) with their selected rows."""
        keep = np.zeros(self.n_tiles, dtype=bool)
        keep[np.asarray(tile_idx, dtype=np.int64)] = True
        row_keep = keep[self.row_tile]
        new_index = np.cumsum(keep) - 1
        return TileList(self.rows[row_keep], self.first[keep], self.trial[keep], self.k[keep],
                        self.end[keep], self.n_sel[keep], new_index[self.row_tile[row_keep]],
                        self.row_offset[row_keep], self.tile_len)


def list_tiles(rows, row_trial, trial_start, trial_end, tile_len):
    """TileList of the tiles of tile_len frames (anchored at each trial's start) that contain at
    least one of `rows` (strictly increasing dataset rows); row_trial = trial id of every dataset row
    (frames.npz trial_id), trial_start / trial_end = [start, end) of every trial."""
    tile_len = int(tile_len)
    if tile_len < 1:
        raise ValueError(f'tile_len must be >= 1, got {tile_len}')
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size > 1 and not (np.diff(rows) > 0).all():
        raise ValueError('list_tiles needs strictly increasing rows')
    trial_start = np.asarray(trial_start, dtype=np.int64)
    trial_end = np.asarray(trial_end, dtype=np.int64)
    tid = np.asarray(row_trial)[rows].astype(np.int64)
    k_row = (rows - trial_start[tid]) // tile_len
    first_row = trial_start[tid] + k_row * tile_len
    # rows increase, so tile first rows are non-decreasing: the tiles are the runs of first_row
    first, row_tile, n_sel = np.unique(first_row, return_inverse=True, return_counts=True)
    row_tile = row_tile.reshape(-1).astype(np.int64)
    if first.size:
        pos = np.searchsorted(first_row, first)
        trial = tid[pos]
        k = k_row[pos]
    else:
        trial = k = np.zeros(0, dtype=np.int64)
    end = np.minimum(first + tile_len, trial_end[trial]) if first.size else np.zeros(0, np.int64)
    return TileList(rows, first.astype(np.int64), trial, k, end.astype(np.int64),
                    n_sel.astype(np.int64), row_tile, rows - first_row, tile_len)


def load_dataset(dir, mmap=True):  # noqa: A002 (name fixed by the task specification)
    """Open dataset_v1 at `dir` (see the module docstring)."""
    return CamargoDataset(dir, mmap=mmap)
