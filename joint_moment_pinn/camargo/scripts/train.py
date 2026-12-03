#!/usr/bin/env python3
"""Train and evaluate one torch model (A, B, C, D, G or the oracle) on dataset_v1.

    python -I train.py --config CFG.json [--dataset D] [--out O] [--device auto|cuda|cpu]
                       [--max-epochs E] [--max-frames M] [--seed S]
                       [--root R] [--threads T] [--no-resume]

CFG = {run_name, model, seed, config_id, hparams, dataset, out}; values given on the command line
override it.  Relative dataset/out paths are resolved against --root (default: the current
directory).  Models E, F and H are fitted by the scikit-learn trainer, not here.

Training (PRE_SPEC Models section, A1 item 1).  Rows: frames with valid == True and finite Y only
(data_loading.indices).  Inputs: the 56 features standardised with meta.norm; D also the 21
standardised tau0n/Bg values; G a centred 201-frame window of the same trial (edge replication at
trial ends, see data_loading.py).  A-D and G: AdamW (weight decay hparams.wd, constant learning
rate hparams.lr); A-D on mini-batches of hparams.batch training rows from a seeded shuffle per
epoch (last batch smaller), G on tiles (below); loss = MSE on Y in N m/kg (B through tau = tau0n +
Bg w_hat; C plus lam * mean((tau_hat - tau0n - Bg w_hat)^2)).  After every epoch: pooled RMSE on all validation
rows; training stops after hparams.patience epochs without a strict improvement or after
hparams.max_epochs epochs, and the best epoch's weights are restored for prediction.
--max-frames M trains A-D on a seeded random subsample of M training rows and G on whole tiles
holding >= M training rows (below); validation and test rows are never subsampled.  --max-epochs overrides hparams.max_epochs.  Seeds: python, numpy, torch
(all devices); the training subsample and the shuffles come from numpy Generators seeded with
[seed, 1] and [seed, 2].

Model G (shared sequence computation; models.TCN.forward_sequence, data_loading tiles).  The TCN
output of a row is the centre output of its 201-frame window; with halo = (receptive field - 1) / 2
<= 100 (levels <= 4 at kernel 5; larger halos are refused) it equals a valid convolution stack over
rows t - halo .. t + halo of the own trial (edge-replicated), so the frames of a trial are computed
once per tile instead of once per window.  Tiles: T = hparams.tile_len (default 64) consecutive
frames of one trial, anchored at the trial start (tile k = rows [start + k T, min(start + (k + 1) T,
end))); the network sees each tile with halo context frames on both sides (T + 2 halo frames).  An
epoch is every tile that contains at least one training row, in a fresh seeded permutation
(Generator [seed, 2]); a step takes hparams.batch // T tiles (16 for batch 1024: 1024 frames per
step, of which about 904 are training rows on average in dataset_v1, because 22 % of the tiles
are partly filled; a step is 16 runs of consecutive frames from at most 16 trials, not 1024
independent rows, and an epoch is 7227 steps; the last step smaller).  Loss per step = MSE averaged over the training rows inside the step's
tiles only (rows with unknown wrench, rows of other splits and the context frames contribute
nothing); curve.csv train_loss = sum(step loss x training rows of the step) / training rows of the
epoch.  --max-frames M for G takes whole tiles in a seeded permutation (Generator [seed, 1]) until
they hold >= M training rows; the training rows are then the training rows of those tiles.
Prediction (validation after every epoch, final val/test predictions): the tiles containing the
requested rows, hparams.eval_batch // T tiles per forward pass (default eval_batch 16384); every
row gets the output at its position in its tile, identical up to float rounding to the window
computation of models.TCN.forward() with the same weights (tests/test_g_training.py).
Environment variable CAMARGO_TCN_CONV=gemm computes G's convolutions as matrix products instead of
nn.Conv1d calls (models.valid_conv_gemm; same model and parameters, same outputs up to float
rounding; default 'conv'); recorded as tcn_conv_impl in config.json and metrics.json and part of
the resume fingerprint.

Convolutions use deterministic algorithms (set_conv_determinism():
torch.backends.cudnn.deterministic = True, benchmark = False; on ROCm builds these flags reach
MIOpen; recorded as 'determinism' in metrics.json and config.json; environment variable
CAMARGO_DETERMINISTIC=0 switches it off).  Only model G has convolutions.  With the earlier window
implementation of G, on a CUDA GPU (RTX 3050, synthetic data, 3 epochs) two identical G runs
without the flags gave predictions that differed by up to 9e-4 and 3e-2 N m/kg in two tests; with
them two runs, and a run resumed after epoch 1, were bitwise identical (the tile computation was
tested on the CPU only: repeated and resumed runs bitwise identical).  A-D (matrix products only)
are bitwise unchanged by the flags, and every model is reproducible on the CPU.  Not tested on
LUMI's MI250X: should MIOpen ignore the flag, repeated and resumed G runs on the GPU are not
reproducible (differences of that size in short runs).  On the GPU, X, Y (and tau0n, Bg for B,
C) and the index arrays stay resident; batches are gathered on the device (no DataLoader).

Outputs in OUT (each written atomically; done.txt last):
  config.json   the config used: CFG with overrides applied, effective hparams, 'overrides'
                (command-line values given), 'resolved' paths/device, fingerprint, versions
  curve.csv     epoch, train_loss (mean loss over the epoch's training rows), val_rmse (pooled),
                seconds (cumulative training seconds, including the validation passes); header
                only for the oracle
  metrics.json  for 'val', 'test_primary', 'test_secondary', and subsets 'all', 'stance',
                'swing' (frames.stance): {'n': frames, <joint>: RMSE over the subset's frames,
                'pooled': sqrt(mean squared error over the three joints and all frames)} in
                N m/kg (null when the subset is empty); best_epoch, train_seconds, n_params,
                device, n_train_frames, selection_metric (= val all pooled), plus extras
                (G: receptive_field, input_offsets, window, window_padding, window_clipped,
                tile_len, tiles_per_step, halo, steps_per_epoch, n_tiles_train, n_tiles_eval,
                eval_tiles_per_batch, tcn_conv_impl)
  pred_<split>.npy (n, 3) float32 N m/kg and idx_<split>.npy (n,) int32 increasing dataset rows,
                aligned row by row, for split in val, test_primary, test_secondary
  model.pt      best state_dict (torch models only)
  done.txt      run name and finish time
Resume: after every epoch OUT/ckpt.pt holds the whole training state; a rerun whose fingerprint
(model, effective hparams, seed, max_frames, dataset identity, source of data_loading.py,
models.py and train.py) matches continues from it (--no-resume starts afresh).  It is deleted
just before done.txt is written.  Test hook: environment variable
CAMARGO_TRAIN_STOP_AFTER_EPOCH=k exits with code 75 after epoch k's checkpoint.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402
import models as M  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_SPLITS = DL.EVAL_SPLITS
SUBSETS = ('all', 'stance', 'swing')
SOURCES = ('data_loading.py', 'models.py', 'train.py')
DEFAULT_EVAL_BATCH = {'G': 16384}      # G: rows per forward pass = eval_batch // tile_len tiles
MLP_EVAL_BATCH = 65536
CHECK_CHUNK = 1 << 20
STOP_ENV = 'CAMARGO_TRAIN_STOP_AFTER_EPOCH'
DETERMINISM_ENV = 'CAMARGO_DETERMINISTIC'
TCN_CONV_ENV = 'CAMARGO_TCN_CONV'
STOP_EXIT_CODE = 75
CURVE_HEADER = 'epoch,train_loss,val_rmse,seconds'


def log(msg):
    print(msg, flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='run config JSON')
    p.add_argument('--dataset', help='dataset_v1 directory (overrides CFG.dataset)')
    p.add_argument('--out', help='output directory (overrides CFG.out)')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), help='default auto')
    p.add_argument('--max-epochs', type=int, help='overrides hparams.max_epochs')
    p.add_argument('--max-frames', type=int, help='A-D: seeded random subsample of M training rows; G: whole tiles holding >= M training rows')
    p.add_argument('--seed', type=int, help='overrides CFG.seed')
    p.add_argument('--root', help='base of relative dataset/out paths (default: current directory)')
    p.add_argument('--threads', type=int, help='torch CPU threads (default 4 on cpu, 2 on cuda)')
    p.add_argument('--no-resume', action='store_true', help='ignore an existing ckpt.pt')
    a = p.parse_args(argv)
    if a.max_epochs is not None and a.max_epochs < 0:
        p.error('--max-epochs must be >= 0')
    if a.max_frames is not None and a.max_frames < 1:
        p.error('--max-frames must be >= 1')
    if a.seed is not None and a.seed < 0:
        p.error('--seed must be >= 0')
    if a.threads is not None and a.threads < 1:
        p.error('--threads must be >= 1')
    return a


# ---------------------------------------------------------------------------------- utilities
def resolve_path(path, root):
    path = os.path.expanduser(str(path))
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(root, path))


def pick_device(name):
    name = name or 'auto'
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('--device cuda requested but torch.cuda.is_available() is False')
    return torch.device(name)


def set_conv_determinism():
    """Deterministic convolution algorithms (cuDNN; MIOpen on ROCm builds), no autotuning.  Only
    model G has convolutions.  CAMARGO_DETERMINISTIC=0 (or false/no/off) leaves deterministic off.
    Returns the state recorded in metrics.json and config.json."""
    env = os.environ.get(DETERMINISM_ENV)
    on = (env or '1').strip().lower() not in ('0', 'false', 'no', 'off')
    torch.backends.cudnn.deterministic = on
    torch.backends.cudnn.benchmark = False
    hip = getattr(torch.version, 'hip', None)
    cuda = getattr(torch.version, 'cuda', None)
    backend = f'miopen (rocm {hip})' if hip else (f'cudnn (cuda {cuda})' if cuda else 'cpu-only build')
    return {'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
            'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
            'gpu_conv_backend': backend, DETERMINISM_ENV: env}


def seed_everything(seed):
    """Seeds python, numpy and torch (all devices) and sets the convolution determinism flags;
    returns set_conv_determinism()'s state."""
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return set_conv_determinism()


def clean_json(obj):
    """numpy scalars/arrays -> python; non-finite floats -> None (valid JSON)."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _tmp(path):
    return f'{path}.tmp{os.getpid()}'


def write_text(path, text):
    tmp = _tmp(path)
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def write_json(path, obj):
    write_text(path, json.dumps(clean_json(obj), indent=2) + '\n')


def write_npy(path, arr):
    tmp = _tmp(path)
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


def torch_save(obj, path):
    tmp = _tmp(path)
    torch.save(obj, tmp)
    os.replace(tmp, path)


def code_hash():
    h = hashlib.sha256()
    for name in SOURCES:
        with open(os.path.join(HERE, name), 'rb') as f:
            h.update(name.encode())
            h.update(f.read())
    return h.hexdigest()[:16]


def tcn_conv_impl():
    """Convolution implementation of model G from CAMARGO_TCN_CONV ('conv' default, or 'gemm')."""
    impl = (os.environ.get(TCN_CONV_ENV) or 'conv').strip().lower()
    if impl not in M.CONV_IMPLS:
        raise ValueError(f'{TCN_CONV_ENV}={impl!r}: choose from {M.CONV_IMPLS}')
    return impl


def fingerprint_of(name, hp, seed, max_frames, ds):
    src = {'model': name, 'hparams': hp, 'seed': seed, 'max_frames': max_frames,
           'data': {'created': ds.meta.get('created'), 'schema': ds.meta.get('schema_version'),
                    'n_frames': ds.n_frames, 'n_trials': ds.n_trials},
           'code': code_hash(), 'cudnn_deterministic': bool(torch.backends.cudnn.deterministic)}
    if name == 'G':
        src['tcn_conv_impl'] = tcn_conv_impl()
    return hashlib.sha256(json.dumps(clean_json(src), sort_keys=True).encode()).hexdigest()[:16]


def compute_metrics(pred, y, stance, target_names):
    """RMSE per joint and pooled for all, stance and swing frames (float64 arithmetic)."""
    err = np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    stance = np.asarray(stance, dtype=bool)
    out = {}
    for subset, mask in (('all', np.ones(err.shape[0], dtype=bool)), ('stance', stance),
                         ('swing', ~stance)):
        e2 = err[mask] ** 2
        d = {'n': int(e2.shape[0])}
        if e2.shape[0] == 0:
            d.update({j: None for j in target_names})
            d['pooled'] = None
        else:
            per = np.sqrt(e2.mean(axis=0))
            d.update({j: float(per[k]) for k, j in enumerate(target_names)})
            d['pooled'] = float(np.sqrt(e2.mean()))
        out[subset] = d
    return out


# ---------------------------------------------------------------------------------- torch runs
def make_batch(model, dd, rows):
    """Model inputs of the rows (int64 tensor on the device): x, tau0n, Bg (None if unused)."""
    if model.windowed:
        x, _ = dd.gather_windows(rows, *model.window_offsets)
    else:
        x = dd.X[rows]
    if model.needs_physics:
        return x, dd.tau0n[rows], dd.Bg[rows]
    return x, None, None


class TilePlan:
    """Model G prediction plan for a set of rows: the tiles containing them (data_loading
    TileList), batches of eval_tiles tiles, and for every row its index in the flattened
    (tiles x tile_len) output of its batch.  Built on the host once per row set."""

    def __init__(self, dd, rows, tile_len, eval_tiles):
        rows = np.asarray(rows, dtype=np.int64)
        self.n = int(rows.size)
        self.uniq, self.inverse = rows, None
        if rows.size > 1 and not (np.diff(rows) > 0).all():
            self.uniq, inv = np.unique(rows, return_inverse=True)
            self.inverse = torch.as_tensor(inv.reshape(-1).astype(np.int64), device=dd.device)
        self.tiles = dd.tiles(self.uniq, tile_len)
        self.tile_len, self.eval_tiles = int(tile_len), int(eval_tiles)
        tl = self.tiles
        self.first_t = dd.rows(tl.first)
        self.local_t = dd.rows((tl.row_tile % self.eval_tiles) * self.tile_len + tl.row_offset)
        starts = np.arange(0, tl.n_tiles, self.eval_tiles)
        r_lo = np.searchsorted(tl.row_tile, starts, side='left')
        r_hi = np.searchsorted(tl.row_tile, starts + self.eval_tiles, side='left')
        self.batches = [(int(a), int(min(a + self.eval_tiles, tl.n_tiles)), int(lo), int(hi))
                        for a, lo, hi in zip(starts, r_lo, r_hi)]

    @property
    def n_tiles(self):
        return self.tiles.n_tiles


def eval_tiles_of(model, eval_batch):
    """Tiles per prediction forward pass of model G: eval_batch // tile_len (at least 1)."""
    return max(1, int(eval_batch) // int(model.tile_len))


@torch.no_grad()
def predict_tiles(model, dd, plan):
    """G predictions (n, 3) of plan's rows, in plan's row order, through TCN.forward_sequence."""
    halo, T = model.net.halo, plan.tile_len
    out = torch.empty((plan.tiles.n_rows, DL.N_TARGETS), dtype=torch.float32, device=dd.device)
    for ta, tb, ra, rb in plan.batches:
        x, _, _ = dd.gather_tiles(plan.first_t[ta:tb], T, halo)
        y = model.predict_sequence(x).reshape(-1, DL.N_TARGETS)
        out[ra:rb] = y[plan.local_t[ra:rb]]
    return out if plan.inverse is None else out[plan.inverse]


@torch.no_grad()
def predict_rows(model, dd, rows_t, eval_batch, plan=None):
    """Predictions (n, 3) for the rows (int64 tensor).  G (model.sequential): tile-based through a
    TilePlan (built here from rows_t unless given); A-D: batches of eval_batch rows."""
    was_training = model.training
    model.eval()
    if getattr(model, 'sequential', False):
        if plan is None:
            plan = TilePlan(dd, rows_t.cpu().numpy(), model.tile_len, eval_tiles_of(model, eval_batch))
        out = predict_tiles(model, dd, plan)
        model.train(was_training)
        return out
    out = torch.empty((rows_t.shape[0], DL.N_TARGETS), dtype=torch.float32, device=dd.device)
    for a in range(0, rows_t.shape[0], eval_batch):
        r = rows_t[a:a + eval_batch]
        x, t0, bg = make_batch(model, dd, r)
        out[a:a + r.shape[0]] = model.predict(x, t0, bg)
    model.train(was_training)
    return out


def sequence_loss(pred, y, mask, n_sel):
    """MSE over the masked (selected training) positions only: pred, y (S, T, 3), mask (S, T) bool,
    n_sel = number of True entries (host int).  Masked-out targets (NaN for unknown wrench) are
    replaced by 0 before the difference, so they reach neither the loss nor the gradient."""
    m = mask.unsqueeze(-1)
    y = torch.where(m, y, torch.zeros_like(y))
    d = (pred - y) * m.to(pred.dtype)
    return (d * d).sum() / float(n_sel * pred.shape[-1])


def tile_step(model, opt, dd, first_t, tile_len, train_mask, n_sel):
    """One G optimiser step on the tiles starting at first_t (int64 tensor); loss = MSE over the
    training rows (train_mask, bool over all N rows) inside the tiles; n_sel = their number."""
    x, rows, in_trial = dd.gather_tiles(first_t, tile_len, model.net.halo)
    pred = model.predict_sequence(x)
    loss = sequence_loss(pred, dd.Y[rows], train_mask[rows] & in_trial, n_sel)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss


def step_counts(n_sel_perm, tiles_per_step):
    """Training rows per step for tiles taken in order, tiles_per_step at a time (host)."""
    if n_sel_perm.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.add.reduceat(n_sel_perm.astype(np.int64), np.arange(0, n_sel_perm.size, tiles_per_step))


def pooled_rmse(pred, y):
    if pred.shape[0] == 0:
        return float('nan')
    d = pred.double() - y.double()
    return float(torch.sqrt(torch.mean(d * d)))


def state_copy(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def check_finite_rows(tensor, rows, chunk=CHECK_CHUNK):
    """Number of the given rows of a device tensor with any non-finite entry."""
    bad = 0
    for a in range(0, rows.size, chunk):
        r = torch.as_tensor(rows[a:a + chunk].astype(np.int64), device=tensor.device)
        v = tensor[r].reshape(r.shape[0], -1)
        bad += int((~torch.isfinite(v).all(dim=1)).sum())
    return bad


def train_torch(name, hp, ds, idx, device, seed, max_frames, out_dir, fingerprint, resume):
    train_rows = idx['train']
    if train_rows.size == 0:
        raise ValueError('no training rows (split 0, valid, finite Y)')
    if idx['val'].size == 0:
        raise ValueError('no validation rows (split 1, valid, finite Y); early stopping needs them')
    physics = name in ('B', 'C')
    windowed = name == 'G'
    tiles = None
    if windowed:
        tile_len = int(hp['tile_len'])
        halo = M.tcn_halo(hp['kernel'], hp['levels'])
        if halo > hp['window'] // 2:
            raise ValueError(f'model G: receptive field {2 * halo + 1} (levels {hp["levels"]}, kernel '
                             f'{hp["kernel"]}) exceeds the window {hp["window"]}: the window zero '
                             'padding enters the output and the shared sequence computation of '
                             'train.py does not apply (levels <= 4 at kernel 5)')
        tiles_per_step = hp['batch'] // tile_len
        if tiles_per_step < 1:
            raise ValueError(f'model G: batch {hp["batch"]} < tile_len {tile_len}')
        if hp['batch'] % tile_len:
            log(f'note: batch {hp["batch"]} is not a multiple of tile_len {tile_len}: '
                f'{tiles_per_step} tiles = {tiles_per_step * tile_len} frames per step')
        tiles = ds.tiles(train_rows, tile_len)
        if max_frames is not None and max_frames < train_rows.size:
            rng_sub = np.random.default_rng([seed, 1])
            order = rng_sub.permutation(tiles.n_tiles)
            cum = np.cumsum(tiles.n_sel[order])
            n_take = int(np.searchsorted(cum, max_frames, side='left')) + 1
            n_all = tiles.n_tiles
            tiles = tiles.subset(order[:n_take])
            train_rows = tiles.rows.astype(np.int32)
            log(f'training subsample (whole tiles, seeded): {tiles.n_tiles} of {n_all} tiles with '
                f'{train_rows.size} of {idx["train"].size} training rows (--max-frames {max_frames})')
        log(f'G tiles: tile_len {tile_len}, halo {halo} (input {tile_len + 2 * halo} frames per tile), '
            f'{tiles_per_step} tiles per step; training: {tiles.n_tiles} tiles with {tiles.n_rows} '
            f'training rows ({tiles.n_rows / max(1, tiles.n_tiles):.1f} per tile), '
            f'{math.ceil(tiles.n_tiles / tiles_per_step)} steps per epoch')
    elif max_frames is not None and max_frames < train_rows.size:
        rng_sub = np.random.default_rng([seed, 1])
        pick = rng_sub.choice(train_rows.size, size=max_frames, replace=False)
        train_rows = np.sort(train_rows[pick]).astype(np.int32)
        log(f'training subsample: {train_rows.size} of {idx["train"].size} rows (seeded)')
    fields = ('X', 'Y') + (('tau0n', 'Bg') if physics else ())
    extra = M.extra_of(name, hp)      # 'all' for D, 'none' otherwise, unless hparams['extra'] says so
    t0 = time.time()
    dd = ds.to_device(device, fields=fields, extra=extra, windows=windowed)
    log(f'resident on {device}: {", ".join(fields)}'
        + (f' (+{DL.n_extra_cols(extra)} physics input columns: extra={extra})' if extra != 'none' else '')
        + (' + trial index arrays' if windowed else '') + f'; X {tuple(dd.X.shape)} in {time.time() - t0:.1f} s')
    used = np.concatenate([train_rows] + [idx[s] for s in EVAL_SPLITS])
    bad = np.intersect1d(dd.x_nonfinite_rows, used)
    if bad.size:
        raise ValueError(f'{bad.size} selected rows have non-finite inputs, e.g. rows {bad[:5].tolist()}')
    if dd.x_nonfinite_rows.size:
        log(f'note: {dd.x_nonfinite_rows.size} unselected rows had non-finite inputs; set to 0 '
            '(they can enter only as TCN context frames)')
    if physics:
        for nm in ('tau0n', 'Bg'):
            nb = check_finite_rows(getattr(dd, nm), used)
            if nb:
                raise ValueError(f'{nb} selected rows have non-finite {nm}')
    info = {'extra_inputs': extra, 'n_extra_cols': int(DL.n_extra_cols(extra))}
    if windowed:
        half = hp['window'] // 2
        info['window_clipped'] = {s: int(ds.window_clipped(r, half).sum()) for s, r in
                                  (('train', train_rows),) + tuple((s, idx[s]) for s in EVAL_SPLITS)}
        log(f'centre rows whose {hp["window"]}-frame window extends beyond the own trial (edge '
            f'replication): {info["window_clipped"]}')

    torch.manual_seed(seed)
    model = M.build_model(name, hp, in_dim=int(dd.X.shape[1])).to(device)
    n_params = M.count_params(model)
    log('model ' + M.describe(model))
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    eval_batch = int(hp.get('eval_batch', DEFAULT_EVAL_BATCH.get(name, MLP_EVAL_BATCH)))
    batch, patience, max_epochs = hp['batch'], hp['patience'], hp['max_epochs']
    seq = bool(getattr(model, 'sequential', False))
    plans = {}
    if seq:
        if model.net.halo != halo:
            raise RuntimeError(f'TCN halo {model.net.halo} != tcn_halo {halo}')
        model.conv_impl = tcn_conv_impl()
        log(f'G convolutions: {model.conv_impl} ({TCN_CONV_ENV}={os.environ.get(TCN_CONV_ENV)})')
        eval_tiles = eval_tiles_of(model, eval_batch)
        t0 = time.time()
        plans = {s: TilePlan(dd, idx[s], tile_len, eval_tiles) for s in EVAL_SPLITS}
        tile_first_t = dd.rows(tiles.first)
        tile_n_sel = tiles.n_sel
        train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool, device=device)
        train_mask[dd.rows(train_rows)] = True
        log(f'G prediction tiles ({eval_tiles} per forward pass): '
            + ', '.join(f'{s} {plans[s].n_tiles}' for s in EVAL_SPLITS)
            + f' ({time.time() - t0:.1f} s)')
        info.update({'tile_len': tile_len, 'tiles_per_step': tiles_per_step, 'halo': halo,
                     'n_tiles_train': tiles.n_tiles,
                     'steps_per_epoch': int(math.ceil(tiles.n_tiles / tiles_per_step)),
                     'n_tiles_eval': {s: plans[s].n_tiles for s in EVAL_SPLITS},
                     'eval_tiles_per_batch': eval_tiles, 'tcn_conv_impl': model.conv_impl})

    rng_shuffle = np.random.default_rng([seed, 2])
    best_state, best_val, best_epoch, bad_epochs = None, float('inf'), 0, 0
    curve, train_seconds, start_epoch, stop_reason, resumed_from = [], 0.0, 0, None, None
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if os.path.exists(ckpt_path):
        if not resume:
            os.remove(ckpt_path)
            log('removed ckpt.pt (--no-resume)')
        else:
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
            if ck.get('fingerprint') != fingerprint:
                log(f'ckpt.pt fingerprint {ck.get("fingerprint")} != {fingerprint}: starting afresh')
                os.remove(ckpt_path)
            else:
                model.load_state_dict(ck['model'])
                opt.load_state_dict(ck['opt'])
                best_state = ck['best_state']
                best_val, best_epoch = float(ck['best_val']), int(ck['best_epoch'])
                bad_epochs, start_epoch = int(ck['bad_epochs']), int(ck['epoch'])
                curve = [list(r) for r in ck['curve']]
                train_seconds = float(ck['train_seconds'])
                stop_reason = ck.get('stop_reason') or None
                rng_shuffle.bit_generator.state = json.loads(ck['rng_shuffle'])
                torch.set_rng_state(ck['torch_rng'])
                resumed_from = start_epoch
                log(f'resumed from ckpt.pt after epoch {start_epoch} (best {best_val:.6g} at epoch {best_epoch})')

    train_t = None if seq else dd.rows(train_rows)
    val_t = dd.rows(idx['val'])
    y_val = dd.Y[val_t]
    n_tr = int(train_rows.size)
    stop_after = os.environ.get(STOP_ENV)
    stop_after = int(stop_after) if stop_after else None
    model.train()
    for epoch in range(start_epoch + 1, max_epochs + 1):
        if stop_reason is not None or bad_epochs >= patience:
            break
        t_ep = time.time()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        part_sums = {}
        if seq:
            # G: every tile with >= 1 training row once per epoch, tiles_per_step tiles per step;
            # training rows per step from the host tile list (no device synchronisation per step)
            perm_np = rng_shuffle.permutation(tiles.n_tiles)
            perm = torch.from_numpy(perm_np).to(device)
            n_step = step_counts(tile_n_sel[perm_np], tiles_per_step)
            for si, a in enumerate(range(0, tiles.n_tiles, tiles_per_step)):
                nb = int(n_step[si])
                if nb == 0:
                    continue
                loss = tile_step(model, opt, dd, tile_first_t[perm[a:a + tiles_per_step]], tile_len,
                                 train_mask, nb)
                loss_sum += loss.detach().double() * nb
        else:
            perm = torch.from_numpy(rng_shuffle.permutation(n_tr)).to(device)
            for a in range(0, n_tr, batch):
                r = train_t[perm[a:a + batch]]
                x, tb, bb = make_batch(model, dd, r)
                loss, parts = model.loss(x, dd.Y[r], tb, bb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                nb = r.shape[0]
                loss_sum += loss.detach().double() * nb
                for k, v in parts.items():
                    part_sums[k] = part_sums.get(k, 0.0) + v.detach().double() * nb
        train_loss = float(loss_sum) / n_tr
        val_rmse = pooled_rmse(predict_rows(model, dd, val_t, eval_batch, plans.get('val')), y_val)
        train_seconds += time.time() - t_ep
        if math.isfinite(val_rmse) and val_rmse < best_val:
            best_val, best_epoch, bad_epochs = val_rmse, epoch, 0
            best_state = state_copy(model)
        else:
            bad_epochs += 1
        curve.append([epoch, train_loss, val_rmse, train_seconds])
        parts_txt = ''
        if len(part_sums) > 1:
            parts_txt = '  ' + ' '.join(f'{k} {float(v) / n_tr:.6g}' for k, v in part_sums.items())
        log(f'epoch {epoch:3d}/{max_epochs}  train_loss {train_loss:.6g}  val_rmse {val_rmse:.6g}  '
            f'best {best_val:.6g} (epoch {best_epoch}){parts_txt}  {train_seconds:.1f} s')
        if not math.isfinite(train_loss):
            stop_reason = 'non_finite_training_loss'
            log('non-finite training loss: training stops; the best epoch so far is used')
        torch_save({'fingerprint': fingerprint, 'epoch': epoch, 'model': model.state_dict(),
                    'opt': opt.state_dict(), 'best_state': best_state, 'best_val': best_val,
                    'best_epoch': best_epoch, 'bad_epochs': bad_epochs, 'curve': curve,
                    'train_seconds': train_seconds, 'stop_reason': stop_reason or '',
                    'rng_shuffle': json.dumps(rng_shuffle.bit_generator.state),
                    'torch_rng': torch.get_rng_state()}, ckpt_path)
        if stop_after is not None and epoch == stop_after:
            log(f'{STOP_ENV}={stop_after}: exiting after the checkpoint (test hook)')
            sys.exit(STOP_EXIT_CODE)
        if stop_reason is not None:
            break
    if stop_reason is None:
        stop_reason = 'early_stopping' if bad_epochs >= patience else 'max_epochs'
    epochs_run = len(curve)
    if best_state is not None:
        model.load_state_dict(best_state)
    preds = {}
    for s in EVAL_SPLITS:
        preds[s] = predict_rows(model, dd, dd.rows(idx[s]), eval_batch,
                                plans.get(s)).cpu().numpy().astype(np.float32)
    info.update({'best_epoch': int(best_epoch), 'epochs_run': int(epochs_run),
                 'stop_reason': stop_reason, 'train_seconds': float(train_seconds),
                 'n_params': n_params, 'n_train_frames': n_tr, 'best_val_rmse_epoch': best_val,
                 'resumed_from_epoch': resumed_from, 'eval_batch': eval_batch})
    if windowed:
        info.update({'receptive_field': int(model.net.receptive_field),
                     'input_offsets': list(model.net.offsets), 'window': int(hp['window']),
                     'window_padding': DL.WINDOW_PADDING})
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return preds, curve, info, model_state


def run_oracle(ds, idx, chunk=CHECK_CHUNK):
    """tau = tau0n + Bg @ w_bw in float64 through models.Oracle; no learning."""
    model = M.build_model('oracle', {}, ds.n_features)
    preds = {}
    for s in EVAL_SPLITS:
        rows = idx[s]
        out = np.empty((rows.size, DL.N_TARGETS), dtype=np.float32)
        for a in range(0, rows.size, chunk):
            r = rows[a:a + chunk]
            t0 = torch.from_numpy(np.array(ds.tau0n[r], dtype=np.float64))
            bg = torch.from_numpy(np.array(ds.Bg[r], dtype=np.float64))
            w = torch.from_numpy(np.array(ds.w_bw[r], dtype=np.float64))
            out[a:a + r.size] = model(t0, bg, w).numpy().astype(np.float32)
        preds[s] = out
    info = {'best_epoch': 0, 'epochs_run': 0, 'stop_reason': 'no_training', 'train_seconds': 0.0,
            'n_params': M.count_params(model), 'n_train_frames': 0}
    return preds, [], info, None


# ---------------------------------------------------------------------------------- main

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
        if str(device).startswith('cuda') and torch.cuda.is_available():
            out['peak_device_memory_bytes'] = int(torch.cuda.max_memory_allocated(device))
            out['peak_device_memory_reserved_bytes'] = int(torch.cuda.max_memory_reserved(device))
    except Exception:  # noqa: BLE001
        pass
    return out


def main(argv=None):
    args = parse_args(argv)
    t_total = time.time()
    cfg_path = os.path.abspath(args.config)
    with open(cfg_path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or 'model' not in cfg:
        raise ValueError(f'{cfg_path}: the config needs a "model" key')
    name = str(cfg['model'])
    overrides = {}
    for key in ('dataset', 'out', 'seed'):
        val = getattr(args, key)
        if val is not None:
            overrides[key] = val
            cfg[key] = val
    for key in ('max_epochs', 'max_frames', 'device', 'root', 'threads'):
        val = getattr(args, key)
        if val is not None:
            overrides[key] = val
    if args.no_resume:
        overrides['no_resume'] = True
    for key in ('dataset', 'out'):
        if not cfg.get(key):
            raise ValueError(f'no {key}: give it in the config or with --{key}')
    seed = int(cfg.get('seed', 0))
    if seed < 0:
        raise ValueError(f'seed must be >= 0, got {seed}')
    hp = M.resolve_hparams(name, cfg.get('hparams') or {})
    if args.max_epochs is not None and name != 'oracle':
        hp['max_epochs'] = int(args.max_epochs)
    max_frames = None if name == 'oracle' else args.max_frames
    config_id = cfg.get('config_id')
    run_name = cfg.get('run_name') or f'{name}_{config_id}_s{seed}'
    root = os.path.abspath(args.root) if args.root else os.getcwd()
    dataset_dir = resolve_path(cfg['dataset'], root)
    out_dir = resolve_path(cfg['out'], root)
    os.makedirs(out_dir, exist_ok=True)
    done_path = os.path.join(out_dir, 'done.txt')
    if os.path.exists(done_path):
        os.remove(done_path)
        log('removed an existing done.txt (this run rewrites the outputs)')

    device = torch.device('cpu') if name == 'oracle' else pick_device(args.device)
    threads = args.threads or (2 if device.type == 'cuda' else 4)
    torch.set_num_threads(threads)
    determinism = seed_everything(seed)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor() or 'cpu'
    log(f'run {run_name}: model {name} config {config_id} seed {seed}')
    log(f'hparams {json.dumps(hp)}; overrides {json.dumps(overrides)}')
    log(f'device {device} ({device_name}); torch threads {threads}; torch {torch.__version__}, '
        f'numpy {np.__version__}, python {platform.python_version()}; deterministic convolutions '
        f'{determinism["cudnn_deterministic"]} ({determinism["gpu_conv_backend"]})')
    log(f'dataset {dataset_dir}\nout {out_dir}')

    t0 = time.time()
    ds = DL.load_dataset(dataset_dir, mmap=True)
    idx = {s: ds.indices(s) for s in ('train',) + EVAL_SPLITS}
    log(f'dataset: {ds.n_frames} frames, {ds.n_trials} trials, {ds.n_features} features; rows with '
        'valid frames and finite Y: ' + ', '.join(f'{s} {idx[s].size}' for s in idx)
        + f' ({time.time() - t0:.1f} s)')
    fingerprint = fingerprint_of(name, hp, seed, max_frames, ds)
    config_out = dict(cfg)
    config_out.update({
        'run_name': run_name, 'model': name, 'seed': seed, 'config_id': config_id, 'hparams': hp,
        'dataset': cfg['dataset'], 'out': cfg['out'], 'overrides': overrides,
        'max_frames': max_frames,
        'resolved': {'config_file': cfg_path, 'dataset': dataset_dir, 'out': out_dir,
                     'root': root, 'device': str(device), 'device_name': device_name,
                     'threads': threads},
        'fingerprint': fingerprint,
        'dataset_created': ds.meta.get('created'),
        'determinism': determinism,
        **({'tcn_conv_impl': tcn_conv_impl()} if name == 'G' else {}),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'torch': torch.__version__}})
    write_json(os.path.join(out_dir, 'config.json'), config_out)

    if name == 'oracle':
        preds, curve, info, model_state = run_oracle(ds, idx)
    else:
        preds, curve, info, model_state = train_torch(name, hp, ds, idx, device, seed, max_frames,
                                                      out_dir, fingerprint, not args.no_resume)

    lines = [CURVE_HEADER] + [f'{int(e)},{tl:.10g},{vr:.10g},{sec:.4f}' for e, tl, vr, sec in curve]
    write_text(os.path.join(out_dir, 'curve.csv'), '\n'.join(lines) + '\n')
    metrics = {'run_name': run_name, 'model': name, 'config_id': config_id, 'seed': seed,
               'units': 'N m/kg', 'target_names': ds.target_names}
    for s in EVAL_SPLITS:
        rows = idx[s]
        pred = preds[s]
        if pred.shape != (rows.size, DL.N_TARGETS) or pred.dtype != np.float32:
            raise RuntimeError(f'prediction for {s} has shape {pred.shape} {pred.dtype}')
        write_npy(os.path.join(out_dir, f'idx_{s}.npy'), rows.astype(np.int32))
        write_npy(os.path.join(out_dir, f'pred_{s}.npy'), pred)
        metrics[s] = compute_metrics(pred, np.asarray(ds.Y[rows], dtype=np.float32), ds.stance(rows),
                                     ds.target_names)
    metrics['selection_metric'] = metrics['val']['all']['pooled']
    for key in ('best_epoch', 'train_seconds', 'n_params', 'n_train_frames'):
        metrics[key] = info.pop(key)
    metrics['device'] = str(device)
    metrics['device_name'] = device_name
    metrics['determinism'] = determinism
    metrics.update(info)
    metrics['total_seconds'] = time.time() - t_total
    metrics['fingerprint'] = fingerprint
    metrics['resources'] = resource_usage(device)   # reporting only (dimitrov/PRE_SPEC.md D3)
    if name != 'oracle':
        sel, ep = metrics['selection_metric'], metrics.get('best_val_rmse_epoch')
        if sel is not None and ep is not None and math.isfinite(ep) and abs(sel - ep) > 1e-6:
            log(f'warning: val pooled RMSE of the restored weights {sel:.8g} differs from the '
                f'best epoch value {ep:.8g}')
    write_json(os.path.join(out_dir, 'metrics.json'), metrics)
    if model_state is not None:
        torch_save(model_state, os.path.join(out_dir, 'model.pt'))
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    log('val ' + ' '.join(f'{k} {v:.6g}' for k, v in metrics['val']['all'].items() if k != 'n' and v is not None))
    log('test_primary / test_secondary: ' + ', '.join(f'{metrics[s]["all"]["n"]} frames' for s in
                                                     ('test_primary', 'test_secondary'))
        + ' (their metrics are in metrics.json and not printed: blinding until the final evaluation)')
    log(f'best epoch {metrics["best_epoch"]}, {metrics["n_params"]} parameters, '
        f'{metrics["train_seconds"]:.1f} s training, {metrics["total_seconds"]:.1f} s total')
    write_text(done_path, f'{run_name} {datetime.datetime.now().isoformat(timespec="seconds")}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
