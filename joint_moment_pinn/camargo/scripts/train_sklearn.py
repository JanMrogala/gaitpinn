#!/usr/bin/env python3
"""train_sklearn.py - kernel ridge (models E, H) and gradient boosting (model F) on dataset_v1.

Usage
  python3 -I train_sklearn.py --config CFG.json [--dataset DIR] [--out DIR]
      [--device auto|cuda|cpu] [--max-frames M] [--seed S]
      [--max-epochs N]                      (accepted for interface uniformity, ignored)
      [--krr-backend auto|torch|numpy]      (auto: torch on cuda, numpy on cpu)

Relative --dataset / --out (or the config's dataset / out when not overridden) are resolved
against the current directory; run_config.py always passes absolute paths.

Models (PRE_SPEC "Models"; A1 items 1 and 8; A2 item 5)
  E  RBF kernel ridge -> the three moments (N m/kg).
  H  RBF kernel ridge on the same training subsample -> right-foot wrench w_hat (6, body-weight
     units, fitted on w_bw), then tau = tau0n + Bg @ w_hat (physics layer).
  F  sklearn HistGradientBoostingRegressor, one model per joint.
Inputs of every model: the 56 features of X.npy standardised with meta.json norm (training
statistics; std floored at 1e-6, with a WARNING naming the features at the floor).  Non-finite
standardised inputs (none expected) are set to 0 and counted in metrics.json (n_nonfinite_inputs).
Training pool: split == 0, valid, all three Y finite.  Evaluation rows: split 1 (val),
2 (test_primary), 3 (test_secondary), valid, all three Y finite, increasing row order.

Kernel ridge (sklearn convention (K + alpha I) a = y)
  K_ij = exp(-gamma ||x_i - x_j||^2), gamma = gamma_scale / n_features (normalised features).
  Fitted on a seeded random subsample (np.random.default_rng(seed).choice without replacement,
  sorted) of min(n_sub, --max-frames or all, available) training rows; targets standardised per
  output with the subsample's mean and std and inverted at prediction.
  backend torch (default on cuda): float64 kernel built in row blocks into one n x n buffer,
    in-place Cholesky (torch.linalg.cholesky_ex with out=), torch.cholesky_solve.
  backend numpy (default on cpu, and the fallback when the torch path raises): the same with
    scipy.linalg.cho_factor / cho_solve working in place.
  The n x n phase (20 GB for n = 50 000) holds an exclusive flock on <parent of out>/
  .krr_<SLURM_JOB_ID>.lock (.krr.lock without SLURM; the node-local temp dir if flock fails
  there; CAMARGO_LOCK_DIR overrides), so the NPAR runs of one array task never hold two
  kernels on the shared GPU (or in RAM) at once.
  Training fit uses the identity K a = y - alpha a; solve_residual_rel re-evaluates
  (K + alpha I) a - y with the prediction code on up to 2000 random training rows.  It must be
  <= 1e-6 (RESIDUAL_TOL; NaN fails): a torch (GPU) fit above it is refitted once with the numpy
  backend, and a fit still above it stops the run (exit status 3, no done.txt).
  Prediction: batches of 50 000 query rows, training columns in blocks of 8192 (torch) or 4096
  (numpy) to bound memory (50 000 x 8192 float64 = 3.3 GB).
  H additionally saves what_<set>.npy (float32, n x 6) next to pred_<set>.npy.

Gradient boosting (F)
  HistGradientBoostingRegressor(loss='squared_error', max_iter, learning_rate, max_leaf_nodes,
  early_stopping=False, warm_start=True, random_state=seed), one per joint, fitted on ALL training
  rows (PRE_SPEC A1 item 8: only kernel ridge is subsampled; hparams n_sub = null; a number, or
  --max-frames for pilots, caps the rows with the seeded sampling rule above).  Early stopping uses
  the validation subjects (split 1 rows, the rows of the selection metric), as the MLPs do: trees
  are added in warm-start blocks of es_block (100) iterations, the validation MSE of the joint is
  computed after every iteration (staged_predict), and fitting stops once n_iter_no_change (20)
  consecutive iterations bring no strict improvement or max_iter is reached; the predictions are
  those of the best iteration (best_iter per joint in metrics.json; the trees after it are unused).
  scikit-learn's own early stopping is not used: it validates on a random 10 % of the training
  frames, and fit(X_val=...) needs scikit-learn >= 1.7 (LUMI has 1.6).  OpenMP threads:
  CAMARGO_HGB_THREADS if set, else cores - (NPAR - 1) when NPAR > 1 and OMP_NUM_THREADS is unset
  (GPU runs sharing the job keep a core each).  curve.csv of F: epoch = boosting iteration (1 ..
  iterations fitted), train_loss = mean over joints of the training MSE on a fixed seeded subsample
  of at most 50 000 fitted rows, val_rmse = pooled RMSE over the three joints on the validation
  subjects at that iteration, seconds = cumulative fit seconds summed over the joints (resolution:
  one warm-start block); per-joint columns train_mse_<joint>, val_mse_<joint> are empty after that
  joint's last fitted iteration, and the pooled columns carry its last value forward.  The selection
  metric uses each joint's best iteration, so it can be lower than every pooled curve value.

Outputs in --out (RUN OUTPUT FORMAT): config.json (first; the config with the overrides applied:
seed, dataset, out (absolute), effective hparams, plus 'overrides' = the command-line values given,
max_frames and 'resolved' = paths, device, backend, host, SLURM ids), idx_<set>.npy int32,
pred_<set>.npy float32 (n, 3) N m/kg, curve.csv (header only for E and H), metrics.json,
done.txt (last; a stale done.txt is removed at start).
metrics.json: <set>.<all|stance|swing>.<joint|pooled> RMSE in N m/kg with n (frames), as train.py
writes them; pooled = sqrt(mean squared error over the three joints and all frames), computed from
the saved float32 predictions; selection_metric = val.all.pooled; best_epoch = null (no epochs; F:
hgb.best_iter per joint); train_seconds = fit time (without lock wait, loading and prediction; F:
including the validation passes of early stopping); n_params = kernel coefficients (n_fit x
outputs) or the leaves of the trees up to each joint's best iteration; n_train_frames = rows
actually fitted; device 'cuda' or 'cpu' (as train.py).  The log prints validation RMSE only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import contextlib
import csv
import datetime
import json
import math
import platform
import socket
import tempfile
import time

import numpy as np

TARGET_NAMES = ('hip_flexion_r', 'knee_angle_r', 'ankle_angle_r')
EVAL_SETS = (('val', 1), ('test_primary', 2), ('test_secondary', 3))
TRAIN_SPLIT = 0
STD_FLOOR = 1e-6
CURVE_HEADER = ('epoch', 'train_loss', 'val_rmse', 'seconds')
PRED_BATCH = 50000
FIT_ROW_BLOCK = 4096
COL_BLOCK = {'torch': 8192, 'numpy': 4096}
RESIDUAL_ROWS = 2000
RESIDUAL_TOL = 1e-6
HGB_CURVE_ROWS = 50000
MODELS = ('E', 'F', 'H')
DEFAULT_HP = {
    'E': {'n_sub': 50000},
    'H': {'n_sub': 50000},
    'F': {'n_sub': None, 'n_iter_no_change': 20, 'es_block': 100},
}
REQUIRED_HP = {
    'E': ('alpha', 'gamma_scale'),
    'H': ('alpha', 'gamma_scale'),
    'F': ('max_iter', 'learning_rate', 'max_leaf_nodes'),
}


def log(msg):
    print('[%s] %s' % (datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), msg), flush=True)


def clean_json(o):
    """Make an object JSON-safe: numpy scalars to Python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean_json(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def save_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(clean_json(obj), f, indent=1, allow_nan=False)
        f.write('\n')
    os.replace(tmp, path)


def save_npy(path, arr):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Kernel ridge (E, H) and HGB (F) runs on dataset_v1.')
    ap.add_argument('--config', required=True, help='run config JSON')
    ap.add_argument('--dataset', default=None, help='dataset_v1 directory (overrides config)')
    ap.add_argument('--out', default=None, help='run output directory (overrides config)')
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--max-frames', type=int, default=None,
                    help='cap on the number of training rows (seeded random subsample)')
    ap.add_argument('--seed', type=int, default=None, help='overrides the config seed')
    ap.add_argument('--max-epochs', type=int, default=None, help='ignored (no epochs here)')
    ap.add_argument('--krr-backend', default='auto', choices=('auto', 'torch', 'numpy'))
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- data

def load_dataset(ddir):
    with open(os.path.join(ddir, 'meta.json')) as f:
        meta = json.load(f)
    X = np.load(os.path.join(ddir, 'X.npy'), mmap_mode='r', allow_pickle=False)
    Y = np.array(np.load(os.path.join(ddir, 'Y.npy'), mmap_mode='r', allow_pickle=False),
                 dtype=np.float32)
    with np.load(os.path.join(ddir, 'frames.npz'), allow_pickle=False) as fz:
        frames = {k: np.array(fz[k]) for k in fz.files}
    n = X.shape[0]
    if X.ndim != 2 or Y.shape != (n, 3):
        raise SystemExit('dataset shapes: X %s, Y %s' % (X.shape, Y.shape))
    for k in ('valid', 'stance', 'split'):
        if k not in frames or frames[k].shape != (n,):
            raise SystemExit('frames.npz: %s missing or wrong shape' % k)
    mean = np.asarray(meta['norm']['mean'], dtype=np.float64)
    std = np.maximum(np.asarray(meta['norm']['std'], dtype=np.float64), STD_FLOOR)
    if mean.shape != (X.shape[1],) or std.shape != (X.shape[1],):
        raise SystemExit('meta.norm has %d/%d entries, X has %d features'
                         % (mean.size, std.size, X.shape[1]))
    raw_std = np.asarray(meta['norm']['std'], dtype=np.float64)
    names = meta.get('feature_names') or ['x%d' % i for i in range(raw_std.size)]
    floored = [nm for nm, s in zip(names, raw_std) if not s > STD_FLOOR * (1 + 1e-6)]
    if floored:
        log('WARNING: meta.json norm.std is at the floor %g for %s (constant over the training '
            'frames); the standardised values of other subjects become huge: fit for code tests '
            'only' % (STD_FLOOR, ', '.join(floored)))
    tn = meta.get('target_names')
    if tn is not None and tuple(tn) != TARGET_NAMES:
        raise SystemExit('meta.target_names %s != %s' % (tn, TARGET_NAMES))
    return {'dir': ddir, 'meta': meta, 'X': X, 'Y': Y, 'frames': frames,
            'mean': mean, 'std': std, 'n': n}


def load_rows(ddir, name, rows):
    arr = np.load(os.path.join(ddir, name), mmap_mode='r', allow_pickle=False)
    return np.asarray(arr[rows], dtype=np.float64)


def row_sets(ds):
    fr = ds['frames']
    usable = fr['valid'].astype(bool) & np.isfinite(ds['Y']).all(axis=1)
    split = fr['split'].astype(np.int64)
    pool = np.flatnonzero(usable & (split == TRAIN_SPLIT))
    evals = {name: np.flatnonzero(usable & (split == code)) for name, code in EVAL_SETS}
    return pool, evals


def subsample(pool, n_fit, seed):
    if n_fit >= pool.size:
        return pool.copy()
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(pool.size, size=n_fit, replace=False))
    return pool[pick]


def features(ds, rows):
    xr = np.asarray(ds['X'][rows], dtype=np.float64)
    xr -= ds['mean']
    xr /= ds['std']
    bad = ~np.isfinite(xr)
    nbad = int(bad.sum())
    if nbad:
        xr[bad] = 0.0
    return np.ascontiguousarray(xr), nbad


def rmse_summary(pred, y, stance):
    """Per-joint and pooled RMSE (N m/kg) for all, stance and swing frames."""
    out = {}
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    stance = np.asarray(stance, dtype=bool)
    for sub, m in (('all', np.ones(len(y), dtype=bool)), ('stance', stance), ('swing', ~stance)):
        n = int(m.sum())
        d = {}
        if n == 0:
            for j in TARGET_NAMES:
                d[j] = None
            d['pooled'] = None
        else:
            e2 = (pred[m] - y[m]) ** 2
            for jj, j in enumerate(TARGET_NAMES):
                d[j] = float(np.sqrt(e2[:, jj].mean()))
            d['pooled'] = float(np.sqrt(e2.mean()))
        d['n'] = n
        out[sub] = d
    return out


# ----------------------------------------------------------------------------- locking

@contextlib.contextmanager
def exclusive_lock(paths):
    """flock on the first of paths that supports it; yields {'wait': seconds, 'path': lock file
    or None}.  Proceeds unlocked (with a warning) if no path supports flock."""
    if isinstance(paths, str):
        paths = [paths]
    t0 = time.time()
    f = None
    used = None
    try:
        import fcntl
    except ImportError as e:
        fcntl = None
        log('WARNING: no lock: %s' % e)
    for path in (paths if fcntl is not None else []):
        try:
            f = open(path, 'a+')
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            used = path
            break
        except OSError as e:
            log('WARNING: lock %s unusable: %s' % (path, e))
            if f is not None:
                f.close()
            f = None
    if f is None and fcntl is not None:
        log('WARNING: running the kernel phase without a lock')
    try:
        yield {'wait': time.time() - t0, 'path': used}
    finally:
        if f is not None:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            finally:
                f.close()


def lock_paths_for(out_dir):
    """Candidate lock files shared by the runs of one array task (one GPU): CAMARGO_LOCK_DIR if
    set; else the results directory (parent of out; shared by every container instance) and,
    if flock fails there, the node-local temp dir.  Keyed on SLURM_JOB_ID when present."""
    job = os.environ.get('SLURM_JOB_ID')
    name = ('.krr_%s.lock' % job) if job else '.krr.lock'
    if os.environ.get('CAMARGO_LOCK_DIR'):
        return [os.path.join(os.environ['CAMARGO_LOCK_DIR'], name)]
    return [os.path.join(os.path.dirname(os.path.abspath(out_dir)), name),
            os.path.join(tempfile.gettempdir(), name)]


# ----------------------------------------------------------------------------- kernel ridge

class KernelRidgeRBF:
    """RBF kernel ridge, (K + alpha I) a = y_std, targets standardised per output."""

    def __init__(self, alpha, gamma, backend, device):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.backend = backend
        self.device = device
        self.inplace_cholesky = None
        self.fallback_reason = None

    # --- fit
    def fit(self, xn, yraw, lock_paths):
        yraw = np.asarray(yraw, dtype=np.float64)
        self.mu = yraw.mean(axis=0)
        sd = yraw.std(axis=0)
        sd[~(sd > 1e-12)] = 1.0
        self.sd = sd
        ys = (yraw - self.mu) / self.sd
        self.n = xn.shape[0]
        with exclusive_lock(lock_paths) as lk:
            self.lock_wait_seconds = lk['wait']
            self.lock_path = lk['path']
            t0 = time.time()
            if self.backend == 'torch':
                try:
                    coef = self._fit_torch(xn, ys)
                except Exception as e:  # e.g. GPU solver failure: numpy fallback
                    self.fallback_reason = '%s: %s' % (type(e).__name__, e)
                    log('WARNING: torch kernel ridge failed (%s); numpy fallback'
                        % self.fallback_reason)
                    self._release_torch()
                    self.backend = 'numpy'
                    coef = self._fit_numpy(xn, ys)
            else:
                coef = self._fit_numpy(xn, ys)
            self.fit_seconds = time.time() - t0
        self.coef = coef
        self.xtr = xn
        self.sq = np.einsum('ij,ij->i', xn, xn)
        if self.backend == 'torch':
            import torch
            dev = torch.device(self.device)
            self._t_x = torch.from_numpy(xn).to(dev, torch.float64)
            self._t_sq = (self._t_x * self._t_x).sum(1)
            self._t_coef = torch.from_numpy(np.ascontiguousarray(coef)).to(dev, torch.float64)
        # fitted values on the training rows: K a = y - alpha a (exact for the solved system)
        self.fitted = (ys - self.alpha * coef) * self.sd + self.mu
        self._ys = ys
        return self

    def solve_residual(self, seed):
        """Relative residual ||(K + alpha I) a - y|| / ||y|| on up to RESIDUAL_ROWS rows."""
        rng = np.random.default_rng(seed + 7919)
        r = np.sort(rng.choice(self.n, size=min(self.n, RESIDUAL_ROWS), replace=False))
        k_a = self.predict_std(self.xtr[r])
        res = k_a + self.alpha * self.coef[r] - self._ys[r]
        den = float(np.linalg.norm(self._ys[r]))
        return float(np.linalg.norm(res)) / den if den > 0 else float(np.linalg.norm(res))

    def _kernel_torch(self, xt, sq):
        import torch
        n = xt.shape[0]
        k = torch.empty((n, n), dtype=torch.float64, device=xt.device)
        for i0 in range(0, n, FIT_ROW_BLOCK):
            i1 = min(n, i0 + FIT_ROW_BLOCK)
            blk = k[i0:i1]
            torch.matmul(xt[i0:i1], xt.t(), out=blk)
            blk.mul_(-2.0).add_(sq[i0:i1, None]).add_(sq[None, :]).clamp_(min=0.0)
            blk.mul_(-self.gamma).exp_()
        k.diagonal().fill_(1.0 + self.alpha)
        return k

    def _fit_torch(self, xn, ys):
        import torch
        dev = torch.device(self.device)
        xt = torch.from_numpy(xn).to(dev, torch.float64)
        sq = (xt * xt).sum(1)
        k = self._kernel_torch(xt, sq)
        ptr = k.data_ptr()
        info = torch.empty((), dtype=torch.int32, device=dev)
        inplace = True
        try:
            chol, info = torch.linalg.cholesky_ex(k, out=(k, info))
        except RuntimeError as e:  # out= aliasing refused: rebuild, allocate the factor (2 n^2)
            log('in-place cholesky_ex failed (%s); rebuilding the kernel, separate factor' % e)
            inplace = False
            del k
            self._release_torch()
            k = self._kernel_torch(xt, sq)
            chol, info = torch.linalg.cholesky_ex(k)
            del k
            k = None
        code = int(info.item())
        if code != 0:
            raise RuntimeError('Cholesky failed (info=%d)' % code)
        self.inplace_cholesky = bool(inplace and chol.data_ptr() == ptr)
        yt = torch.from_numpy(np.ascontiguousarray(ys)).to(dev, torch.float64)
        coef = torch.cholesky_solve(yt, chol).cpu().numpy()
        del k, chol, yt, xt, sq
        self._release_torch()
        return coef

    def _release_torch(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _fit_numpy(self, xn, ys):
        from scipy.linalg import cho_factor, cho_solve
        n = xn.shape[0]
        sq = np.einsum('ij,ij->i', xn, xn)
        k = np.empty((n, n), dtype=np.float64)
        for i0 in range(0, n, FIT_ROW_BLOCK):
            i1 = min(n, i0 + FIT_ROW_BLOCK)
            blk = k[i0:i1]
            np.matmul(xn[i0:i1], xn.T, out=blk)
            blk *= -2.0
            blk += sq[i0:i1, None]
            blk += sq[None, :]
            np.maximum(blk, 0.0, out=blk)
            blk *= -self.gamma
            np.exp(blk, out=blk)
        np.fill_diagonal(k, 1.0 + self.alpha)
        # k.T is Fortran-ordered (same matrix up to rounding): LAPACK factorises it in place
        c, low = cho_factor(k.T, lower=True, overwrite_a=True, check_finite=False)
        self.inplace_cholesky = bool(np.shares_memory(c, k))
        if not np.all(np.isfinite(np.diag(c))):
            raise RuntimeError('numpy Cholesky produced non-finite values')
        coef = cho_solve((c, low), ys, check_finite=False)
        del k, c
        return coef

    # --- predict
    def predict_std(self, xq):
        xq = np.ascontiguousarray(xq, dtype=np.float64)
        m = self.coef.shape[1]
        out = np.empty((xq.shape[0], m), dtype=np.float64)
        if xq.shape[0] == 0:
            return out
        if self.backend == 'torch':
            import torch
            dev = torch.device(self.device)
            cs = COL_BLOCK['torch']
            for q0 in range(0, xq.shape[0], PRED_BATCH):
                q1 = min(xq.shape[0], q0 + PRED_BATCH)
                xb = torch.from_numpy(xq[q0:q1]).to(dev, torch.float64)
                sqb = (xb * xb).sum(1)
                acc = torch.zeros((q1 - q0, m), dtype=torch.float64, device=dev)
                for c0 in range(0, self.n, cs):
                    c1 = min(self.n, c0 + cs)
                    kb = torch.matmul(xb, self._t_x[c0:c1].t())
                    kb.mul_(-2.0).add_(sqb[:, None]).add_(self._t_sq[None, c0:c1])
                    kb.clamp_(min=0.0).mul_(-self.gamma).exp_()
                    acc.addmm_(kb, self._t_coef[c0:c1])
                    del kb
                out[q0:q1] = acc.cpu().numpy()
        else:
            cs = COL_BLOCK['numpy']
            for q0 in range(0, xq.shape[0], PRED_BATCH):
                q1 = min(xq.shape[0], q0 + PRED_BATCH)
                xb = xq[q0:q1]
                sqb = np.einsum('ij,ij->i', xb, xb)
                acc = np.zeros((q1 - q0, m), dtype=np.float64)
                for c0 in range(0, self.n, cs):
                    c1 = min(self.n, c0 + cs)
                    kb = xb @ self.xtr[c0:c1].T
                    kb *= -2.0
                    kb += sqb[:, None]
                    kb += self.sq[None, c0:c1]
                    np.maximum(kb, 0.0, out=kb)
                    kb *= -self.gamma
                    np.exp(kb, out=kb)
                    acc += kb @ self.coef[c0:c1]
                    del kb
                out[q0:q1] = acc
        return out

    def predict(self, xq):
        return self.predict_std(xq) * self.sd + self.mu


# ----------------------------------------------------------------------------- HGB

def n_leaves_of(est, n_iter=None):
    """Leaves of the trees of the first n_iter iterations (all when None)."""
    total = 0
    preds = est._predictors if n_iter is None else est._predictors[:int(n_iter)]
    for it in preds:
        for p in it:
            try:
                total += int(p.get_n_leaf_nodes())
            except AttributeError:
                total += int(np.asarray(p.nodes['is_leaf']).sum())
    return total


def predict_at(est, x, n_iter):
    """Prediction of a fitted HGB after n_iter (>= 1) boosting iterations, via staged_predict."""
    if x.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    for i, p in enumerate(est.staged_predict(x), start=1):
        if i == n_iter:
            return np.array(p, dtype=np.float64, copy=True)
    raise RuntimeError('HGB has fewer than %d iterations' % n_iter)


def fit_hgb_joint(xtr, ytr, xva, yva, xcur, ycur, hp, seed):
    """Fit one joint with early stopping on the validation subjects (see the docstring).

    Warm-start blocks of es_block iterations; after each block the validation MSE of every new
    iteration is computed with staged_predict; strict improvement resets the patience counter;
    fitting stops after n_iter_no_change iterations without improvement (or at max_iter).
    Returns a dict with the estimator, best_iter, the per-iteration curves and timings."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    max_iter = int(hp['max_iter'])
    blk = max(1, int(hp['es_block']))
    patience = max(1, int(hp['n_iter_no_change']))
    if xva.shape[0] == 0:
        raise SystemExit('model F early-stops on the validation subjects: no validation rows')
    est = HistGradientBoostingRegressor(
        loss='squared_error', max_iter=min(blk, max_iter), learning_rate=float(hp['learning_rate']),
        max_leaf_nodes=int(hp['max_leaf_nodes']), early_stopping=False, warm_start=True,
        random_state=seed)
    val_mse, tr_mse, marks = [], [], []
    best, best_iter, bad, best_val_pred = math.inf, 0, 0, None
    stop_reason, stop_iter, fit_s, done = None, None, 0.0, 0
    while True:
        target = min(max_iter, done + blk)
        est.set_params(max_iter=target)
        t1 = time.time()
        est.fit(xtr, ytr)
        n_now = int(est.n_iter_)
        for i, p in enumerate(est.staged_predict(xva), start=1):
            if i <= done:
                continue
            m = float(np.mean((p - yva) ** 2))
            val_mse.append(m)
            if stop_reason is None:
                if m < best:
                    best, best_iter, bad = m, i, 0
                    best_val_pred = np.array(p, dtype=np.float64, copy=True)
                else:
                    bad += 1
                    if bad >= patience:
                        stop_reason, stop_iter = 'early_stopping', i
        for i, p in enumerate(est.staged_predict(xcur), start=1):
            if i > done:
                tr_mse.append(float(np.mean((p - ycur) ** 2)))
        fit_s += time.time() - t1
        marks.append((n_now, fit_s))
        if stop_reason is not None:
            break
        if n_now >= max_iter:
            stop_reason, stop_iter = 'max_iter', n_now
            break
        if n_now < target:      # HGB could not add trees (e.g. no split left)
            stop_reason, stop_iter = 'no_further_trees', n_now
            break
        done = n_now
    if best_iter < 1:
        raise RuntimeError('HGB fitted no iteration with a finite validation MSE')
    return {'est': est, 'best_iter': best_iter, 'best_val_mse': best, 'best_val_pred': best_val_pred,
            'n_iter_fitted': int(est.n_iter_), 'stop_reason': stop_reason, 'stop_iter': stop_iter,
            'val_mse': val_mse, 'train_mse': tr_mse, 'marks': marks, 'fit_seconds': fit_s}


def hgb_threads():
    """OpenMP threads for HGB: CAMARGO_HGB_THREADS if set; else, when NPAR > 1 runs share the
    job and OMP_NUM_THREADS is unset, cores - (NPAR - 1) so the GPU runs beside it keep a core
    each.  Returns (threads or None, threadpool limiter or None)."""
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_cpu = os.cpu_count() or 1
    want = None
    if os.environ.get('CAMARGO_HGB_THREADS'):
        want = max(1, int(os.environ['CAMARGO_HGB_THREADS']))
    elif not os.environ.get('OMP_NUM_THREADS'):
        try:
            npar = int(os.environ.get('NPAR', '1'))
        except ValueError:
            npar = 1
        if npar > 1:
            want = max(1, n_cpu - (npar - 1))
    if want is None:
        return None, None
    try:
        from threadpoolctl import threadpool_limits
        lim = threadpool_limits(limits=want, user_api='openmp')
        log('HGB OpenMP threads limited to %d (%d cores visible)' % (want, n_cpu))
        return want, lim
    except Exception as e:  # threadpoolctl missing: run with the default
        log('WARNING: could not limit OpenMP threads: %s' % e)
        return None, None


def write_curve_krr(path):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        csv.writer(f).writerow(CURVE_HEADER)
    os.replace(tmp, path)


def write_curve_hgb(path, fits):
    """fits: per joint the dict of fit_hgb_joint (train_mse, val_mse per iteration, marks)."""
    t_len = max(len(f['val_mse']) for f in fits)
    header = list(CURVE_HEADER) + ['train_mse_' + j for j in TARGET_NAMES] \
        + ['val_mse_' + j for j in TARGET_NAMES]

    def secs(f, i):
        k = min(i, len(f['val_mse']))
        for n_end, s in f['marks']:
            if n_end >= k:
                return s
        return f['marks'][-1][1]

    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for i in range(1, t_len + 1):
            tr_c = [f['train_mse'][min(i, len(f['train_mse'])) - 1] for f in fits]
            va_c = [f['val_mse'][min(i, len(f['val_mse'])) - 1] for f in fits]
            tr_j = ['%.8g' % f['train_mse'][i - 1] if i <= len(f['train_mse']) else '' for f in fits]
            va_j = ['%.8g' % f['val_mse'][i - 1] if i <= len(f['val_mse']) else '' for f in fits]
            w.writerow([i, '%.8g' % float(np.mean(tr_c)),
                        '%.8g' % float(np.sqrt(max(0.0, float(np.mean(va_c))))),
                        '%.3f' % float(sum(secs(f, i) for f in fits))] + tr_j + va_j)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- main

def resolve(p):
    return os.path.abspath(os.path.expanduser(p))


def pick_device(req):
    if req == 'cpu':
        return 'cpu', None
    try:
        import torch
        avail = torch.cuda.is_available()
    except Exception as e:  # torch missing or broken
        if req == 'cuda':
            raise SystemExit('--device cuda requested but torch is unusable: %s' % e)
        return 'cpu', None
    if avail:
        return 'cuda', torch.cuda.get_device_name(0)
    if req == 'cuda':
        raise SystemExit('--device cuda requested but torch.cuda.is_available() is False')
    return 'cpu', None


def versions():
    v = {'python': platform.python_version(), 'numpy': np.__version__}
    for mod in ('scipy', 'sklearn', 'torch'):
        if mod in sys.modules:
            v[mod] = getattr(sys.modules[mod], '__version__', '?')
    return v



def resource_usage(device):
    """Reporting only (dimitrov/PRE_SPEC.md Secondary outcomes S2 and S10, Amendment D3): peak host RSS of this
    process (ru_maxrss, kB on Linux), the peak device memory allocated/reserved by torch on a GPU device, the
    SLURM ids and NPAR (runs sharing the GPU) for joining sacct records.  Never used by the training."""
    out = {'peak_rss_kb': None, 'peak_device_memory_bytes': None, 'peak_device_memory_reserved_bytes': None,
           'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
           'slurm_array': '%s_%s' % (os.environ.get('SLURM_ARRAY_JOB_ID', ''), os.environ.get('SLURM_ARRAY_TASK_ID', '')),
           'npar': os.environ.get('NPAR'), 'host': platform.node()}
    try:
        import resource
        out['peak_rss_kb'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        if str(device).startswith('cuda') and torch.cuda.is_available():
            out['peak_device_memory_bytes'] = int(torch.cuda.max_memory_allocated(device))
            out['peak_device_memory_reserved_bytes'] = int(torch.cuda.max_memory_reserved(device))
    except Exception:  # noqa: BLE001
        pass
    return out


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    cfg_path = resolve(args.config)
    with open(cfg_path) as f:
        cfg = json.load(f)
    model = str(cfg.get('model'))
    if model not in MODELS:
        raise SystemExit('train_sklearn.py handles models %s, config has %r' % (MODELS, model))
    seed = int(args.seed if args.seed is not None else cfg.get('seed', 0))
    dataset = resolve(args.dataset if args.dataset is not None else cfg['dataset'])
    out = resolve(args.out if args.out is not None else cfg['out'])
    run_name = cfg.get('run_name') or os.path.basename(out)
    os.makedirs(out, exist_ok=True)
    done_path = os.path.join(out, 'done.txt')
    if os.path.exists(done_path):
        os.remove(done_path)

    hp = dict(DEFAULT_HP[model])
    hp.update(cfg.get('hparams') or {})
    missing = [k for k in REQUIRED_HP[model] if hp.get(k) is None]
    if missing:
        raise SystemExit('config %s: missing hparams %s' % (cfg_path, missing))
    if args.max_frames is not None and args.max_frames < 1:
        raise SystemExit('--max-frames must be >= 1')

    if model == 'F':
        device, device_name = 'cpu', None
    else:
        device, device_name = pick_device(args.device)
    backend = args.krr_backend
    if backend == 'auto':
        backend = 'torch' if device.startswith('cuda') else 'numpy'
    if backend == 'torch':
        import torch
        torch.manual_seed(seed)
    import random
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))

    overrides = {k: v for k, v in (('dataset', args.dataset), ('out', args.out),
                                    ('device', args.device if args.device != 'auto' else None),
                                    ('max_frames', args.max_frames), ('seed', args.seed),
                                    ('max_epochs', args.max_epochs),
                                    ('krr_backend', args.krr_backend
                                     if args.krr_backend != 'auto' else None))
                 if v is not None}
    # the config used = the config with the overrides applied (as train.py writes it)
    cfg_out = dict(cfg)
    cfg_out.update({'seed': seed, 'dataset': dataset, 'out': out, 'hparams': hp})
    cfg_out['overrides'] = overrides
    cfg_out['max_frames'] = args.max_frames
    cfg_out['resolved'] = {
        'script': os.path.basename(__file__), 'config_file': cfg_path, 'dataset': dataset,
        'out': out, 'device': device, 'device_name': device_name,
        'krr_backend': backend if model in ('E', 'H') else None, 'argv': sys.argv,
        'host': socket.gethostname(), 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_array': '%s_%s' % (os.environ.get('SLURM_ARRAY_JOB_ID', ''),
                                  os.environ.get('SLURM_ARRAY_TASK_ID', '')),
        'started': datetime.datetime.now().isoformat(timespec='seconds'),
    }
    if args.max_epochs is not None:
        cfg_out['resolved']['note'] = '--max-epochs is ignored by train_sklearn.py'
    with open(os.path.join(dataset, 'meta.json')) as f:
        cfg_out['dataset_created'] = json.load(f).get('created')   # the build stamp, as train.py records it
    save_json(os.path.join(out, 'config.json'), cfg_out)
    log('run %s model %s seed %d device %s backend %s dataset %s'
        % (run_name, model, seed, device, backend if model != 'F' else 'sklearn', dataset))

    # ---- data
    t0 = time.time()
    ds = load_dataset(dataset)
    pool, evals = row_sets(ds)
    if pool.size == 0:
        raise SystemExit('no training rows (split 0, valid, finite Y)')
    cap = pool.size if args.max_frames is None else min(args.max_frames, pool.size)
    n_fit = int(cap if hp.get('n_sub') is None else min(int(hp['n_sub']), cap))
    if model == 'F' and hp.get('validation_fraction') is not None:
        log('WARNING: hparams.validation_fraction is ignored: F early-stops on the validation '
            'subjects')
    rows = subsample(pool, n_fit, seed)
    xtr, nbad_tr = features(ds, rows)
    stance = ds['frames']['stance'].astype(bool)
    xev, nbad_ev = {}, 0
    for name, idx in evals.items():
        xev[name], nb = features(ds, idx)
        nbad_ev += nb
    load_seconds = time.time() - t0
    n_features = xtr.shape[1]
    log('training pool %d rows, fitted subsample %d; eval rows %s; loaded in %.1f s'
        % (pool.size, n_fit, {k: int(v.size) for k, v in evals.items()}, load_seconds))
    if nbad_tr or nbad_ev:
        log('WARNING: %d non-finite standardised inputs set to 0' % (nbad_tr + nbad_ev))

    metrics = {'run_name': run_name, 'model': model, 'config_id': cfg.get('config_id'),
               'seed': seed}
    extra = {}
    preds = {}
    curve_path = os.path.join(out, 'curve.csv')

    if model in ('E', 'H'):
        gamma = float(hp['gamma_scale']) / n_features
        if model == 'E':
            ytr = np.asarray(ds['Y'][rows], dtype=np.float64)
        else:
            ytr = load_rows(dataset, 'w_bw.npy', rows)
            ok = np.isfinite(ytr).all(axis=1)
            if not ok.all():
                log('WARNING: %d fitted rows with non-finite w_bw dropped' % int((~ok).sum()))
                rows, xtr, ytr = rows[ok], xtr[ok], ytr[ok]
            extra['n_dropped_nonfinite_w'] = int((~ok).sum())
        krr = KernelRidgeRBF(hp['alpha'], gamma, backend, device)
        krr.fit(xtr, ytr, lock_paths_for(out))
        log('kernel ridge fitted: n=%d outputs=%d backend=%s in %.1f s (lock wait %.1f s)'
            % (krr.n, ytr.shape[1], krr.backend, krr.fit_seconds, krr.lock_wait_seconds))
        t1 = time.time()
        resid = krr.solve_residual(seed)
        first_fit = None
        if not resid <= RESIDUAL_TOL and krr.backend == 'torch':
            first_fit = {'backend': 'torch', 'solve_residual_rel': resid,
                         'fit_seconds': krr.fit_seconds}
            log('WARNING: torch kernel ridge solve residual %.3g > %g: refitting with numpy'
                % (resid, RESIDUAL_TOL))
            krr._release_torch()
            krr = KernelRidgeRBF(hp['alpha'], gamma, 'numpy', 'cpu')
            krr.fit(xtr, ytr, lock_paths_for(out))
            resid = krr.solve_residual(seed)
            t1 = time.time()
        if not resid <= RESIDUAL_TOL:
            log('ERROR: kernel ridge solve residual %.3g > %g with backend %s: fit not trusted, '
                'no predictions written' % (resid, RESIDUAL_TOL, krr.backend))
            return 3
        out_hat = {name: krr.predict(xev[name]) for name in xev}
        predict_seconds = time.time() - t1
        if model == 'E':
            for name in out_hat:
                preds[name] = out_hat[name]
            fit_tau = krr.fitted
        else:
            for name, idx in evals.items():
                w_hat32 = out_hat[name].astype(np.float32)
                save_npy(os.path.join(out, 'what_%s.npy' % name), w_hat32)
                preds[name] = (load_rows(dataset, 'tau0n.npy', idx)
                               + np.einsum('nij,nj->ni', load_rows(dataset, 'Bg.npy', idx),
                                           w_hat32.astype(np.float64)))
            fit_tau = (load_rows(dataset, 'tau0n.npy', rows)
                       + np.einsum('nij,nj->ni', load_rows(dataset, 'Bg.npy', rows), krr.fitted))
        train_seconds = krr.fit_seconds
        n_params = int(krr.coef.size)
        n_train = int(krr.n)
        write_curve_krr(curve_path)
        extra['krr'] = {
            'alpha': float(hp['alpha']), 'gamma_scale': float(hp['gamma_scale']),
            'gamma': gamma, 'n_features': n_features, 'n_outputs': int(ytr.shape[1]),
            'fit_target': 'Y' if model == 'E' else 'w_bw',
            'backend': krr.backend, 'fallback_reason': krr.fallback_reason,
            'inplace_cholesky': krr.inplace_cholesky, 'solve_residual_rel': resid,
            'solve_residual_tol': RESIDUAL_TOL, 'first_fit_refitted': first_fit,
            'lock_wait_seconds': krr.lock_wait_seconds, 'lock_path': krr.lock_path,
            'target_mean': krr.mu, 'target_std': krr.sd,
        }
        extra['train_fit'] = rmse_summary(fit_tau.astype(np.float32), ds['Y'][rows],
                                          stance[rows])
        log('solve residual %.2e; prediction %.1f s' % (resid, predict_seconds))
    else:
        threads, limiter = hgb_threads()
        ytr = np.asarray(ds['Y'][rows], dtype=np.float64)
        yva = np.asarray(ds['Y'][evals['val']], dtype=np.float64)
        rng_c = np.random.default_rng([seed, 3])
        cur = np.sort(rng_c.choice(rows.size, size=min(HGB_CURVE_ROWS, rows.size), replace=False))
        xcur = np.ascontiguousarray(xtr[cur])
        for name in xev:
            preds[name] = np.zeros((xev[name].shape[0], 3), dtype=np.float64)
        n_iter, best_iter, stop, leaves, fit_s, fits = {}, {}, {}, {}, {}, []
        predict_seconds = 0.0
        for j, tn in enumerate(TARGET_NAMES):
            f = fit_hgb_joint(xtr, ytr[:, j], xev['val'], yva[:, j], xcur, ytr[cur, j], hp, seed)
            fits.append(f)
            est = f['est']
            fit_s[tn] = f['fit_seconds']
            n_iter[tn] = f['n_iter_fitted']
            best_iter[tn] = f['best_iter']
            stop[tn] = f['stop_reason']
            leaves[tn] = n_leaves_of(est, f['best_iter'])
            t1 = time.time()
            preds['val'][:, j] = f['best_val_pred']
            for name in xev:
                if name != 'val' and xev[name].shape[0]:
                    preds[name][:, j] = predict_at(est, xev[name], f['best_iter'])
            predict_seconds += time.time() - t1
            log('HGB %s: best iteration %d of %d fitted (%s), leaves %d, fit %.1f s, validation MSE '
                '%.5g' % (tn, f['best_iter'], f['n_iter_fitted'], f['stop_reason'], leaves[tn],
                          fit_s[tn], f['best_val_mse']))
            f['est'] = None
            f['best_val_pred'] = None
            del est
        if limiter is not None:
            (getattr(limiter, 'restore_original_limits', None) or limiter.unregister)()
        train_seconds = float(sum(fit_s.values()))
        n_params = int(sum(leaves.values()))
        n_train = int(rows.size)
        write_curve_hgb(curve_path, fits)
        extra['hgb'] = {
            'n_iter': n_iter, 'best_iter': best_iter, 'stop_reason': stop, 'n_leaves': leaves,
            'fit_seconds': fit_s, 'max_iter': int(hp['max_iter']),
            'learning_rate': float(hp['learning_rate']),
            'max_leaf_nodes': int(hp['max_leaf_nodes']), 'early_stopping':
                'validation subjects (split 1 rows), patience n_iter_no_change, warm-start blocks of '
                'es_block iterations; sklearn early_stopping=False',
            'n_iter_no_change': int(hp['n_iter_no_change']), 'es_block': int(hp['es_block']),
            'random_state': seed, 'n_val_rows': int(evals['val'].size),
            'curve_train_rows': int(cur.size),
            'curve_val_set': 'validation subjects (split 1 rows)',
            'openmp_threads': threads,
        }

    # ---- outputs
    for name, idx in evals.items():
        p32 = np.asarray(preds[name], dtype=np.float32).reshape(-1, 3)
        save_npy(os.path.join(out, 'idx_%s.npy' % name), idx.astype(np.int32))
        save_npy(os.path.join(out, 'pred_%s.npy' % name), p32)
        metrics[name] = rmse_summary(p32, ds['Y'][idx], stance[idx])
    metrics['selection_metric'] = metrics['val']['all']['pooled']
    metrics['best_epoch'] = None
    metrics['train_seconds'] = train_seconds
    metrics['n_params'] = n_params
    metrics['device'] = device
    metrics['device_name'] = device_name
    metrics['n_train_frames'] = n_train
    metrics['n_train_pool'] = int(pool.size)
    metrics['n_eval_frames'] = {k: int(v.size) for k, v in evals.items()}
    metrics['n_nonfinite_inputs'] = int(nbad_tr + nbad_ev)
    metrics['load_seconds'] = load_seconds
    metrics['predict_seconds'] = predict_seconds
    metrics.update(extra)
    metrics['versions'] = versions()
    metrics['total_seconds'] = time.time() - t_start
    metrics['finished'] = datetime.datetime.now().isoformat(timespec='seconds')
    metrics['resources'] = resource_usage(device)   # reporting only (dimitrov/PRE_SPEC.md D3)
    save_json(os.path.join(out, 'metrics.json'), metrics)
    sm = metrics['selection_metric']
    log('done %s: val pooled RMSE %s N m/kg (test-condition metrics are in metrics.json, not '
        'printed), total %.1f s' % (run_name, 'n/a' if sm is None else '%.4f' % sm,
                                    metrics['total_seconds']))
    with open(done_path + '.tmp', 'w') as f:
        f.write('%s %s\n' % (run_name, metrics['finished']))
    os.replace(done_path + '.tmp', done_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
