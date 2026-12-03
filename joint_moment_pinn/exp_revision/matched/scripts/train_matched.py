#!/usr/bin/env python3
"""train_matched.py - train and evaluate one run of the matched physics-layer experiment (PRE_SPEC.md sections 5.1,
6, 6.1, 16.6).

    python3 -I -B train_matched.py --config CFG.json [--dataset D] [--out O] [--device auto|cuda|cpu]
                                   [--max-epochs E] [--max-frames M] [--seed S] [--root R] [--threads T] [--no-resume]

CFG = {run_name, arm, model, seed, config_id, hparams, dataset, out, experiment}; the CLI is the CLI of
camargo/scripts/train.py.  Models A, B, D, G (camargo) and GB (models_matched.SeqHardPINN); extras none, tau0, Bg,
all, seg, segperm (data_loading_matched).

Two training paths
  Epoch path (hparams without val_every_rows, or val_every_rows null): the code path of camargo/scripts/train.py
    unchanged - validation after every epoch, `patience` epochs without a strict improvement, at most `max_epochs`
    epochs, best-epoch weights restored, the old curve.csv header (epoch,train_loss,val_rmse,seconds) and the
    best_epoch / epochs_run keys.  Gate C1 tests it bitwise against train.py for A, B, D, G and G extra 'all'
    (predictions, indices, curve columns, best_epoch, epochs_run, stop_reason, model.pt).  Differences from train.py:
    a fingerprint mismatch on resume is refused (exit 3) instead of starting afresh; the test blocks go to
    test_metrics.json instead of metrics.json; test_level (code 4) is predicted as a fourth split; metrics.json adds
    cadence 'epoch', steps_to_best, n_attempts; GB is supported; no test-split name shares a log line with a float.
  Row path (section 6.1; every run of this experiment): val_every_rows = R, patience_checks, max_checks.  The training
    stream is the epoch-ordered step sequence of train.py (epoch e draws rng_shuffle.permutation from
    default_rng([seed, 2]); MLP steps take `batch` rows of the permutation, the last smaller; TCN steps take
    P = batch // tile_len tiles, n_s = step_counts(tile_n_sel[perm], P)[i] training rows; a slice with n_s = 0 is
    skipped but counted in step_in_epoch).  rows_seen = cumulative n_s.  Immediately after the step at which
    rows_seen // R > checks_done, exactly one check: validation (pooled RMSE on all validation rows, timed), checks_done
    += 1, train_loss = sum(loss n_s) / sum(n_s) since the previous check, best/bad-check update (strict improvement of a
    finite value), a curve.csv row, the stop decision (non-finite train_loss -> 'non_finite_training_loss', else
    bad_checks >= patience_checks -> 'early_stopping', else checks_done >= max_checks -> 'max_checks'), and ckpt.pt
    (written after the stop decision, so a resume after the final check finishes without training).  Nothing happens
    at an epoch boundary.  --max-epochs and --max-frames are refused, and so is batch > R, and so is a G or GB run
    whose convolution implementation is not gemm (CAMARGO_TCN_CONV=gemm, PRE_SPEC 6).

GB (section 5.1): TCN -> w_hat (6) per tile position; tau = tau0n[rows] + einsum(Bg[rows], w_hat) with tau0n and Bg
gathered at the tile OUTPUT rows (gather_tiles `rows`) and set to 0 outside the loss mask before the einsum (training:
training rows inside the trial; prediction: positions inside the trial).  Training, validation, early stopping and
prediction all go through this tile computation.  GB's eval batch is G's (16,384 rows = 256 tiles per pass).

Outputs in OUT (each atomic; done.txt last)
  config.json      train.py's config plus arm, experiment, child_digest, cadence, ignored_hparams (row mode:
                   ["patience", "max_epochs"], which resolve_hparams fills with its defaults and the row path ignores),
                   build (sha256 of every training-side source and their combined hash = the build stamp)
  curve.csv        epoch path: epoch,train_loss,val_rmse,seconds; row path:
                   check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds (one row per check)
  metrics.json     'val' block (subsets all/stance/swing), selection_metric (= val all pooled), run information,
                   the section 6.1 keys (cadence, val_every_rows, patience_checks, max_checks, best_check, checks_run,
                   rows_seen_at_best, rows_seen_total, steps_to_best, steps_run, epochs_started, epoch_frac_at_best,
                   best_val_rmse_check, val_seconds_total, val_seconds_mean, resumed_from_check, n_attempts,
                   stop_reason; best_epoch and epochs_run null in row mode), n_tiles_train, steps_per_check_mean,
                   resources.  NO test block.
  test_metrics.json  test_primary, test_secondary, test_level blocks (never printed, never in log.txt)
  pred_<split>.npy (n, 3) float32, idx_<split>.npy (n,) int32 for val, test_primary, test_secondary, test_level
  wrench_<split>.npy (n, 6) float32 for B and GB when experiment.write_wrench is true
  model.pt, done.txt
stdout (log.txt under run_config_matched.py) holds validation numbers and test-split FRAME COUNTS only: no line naming
test_primary, test_secondary or test_level carries a float (gate C1 scans this).

Resume.  Epoch path: train.py's ckpt.pt (after every epoch) plus steps_run/steps_to_best/n_attempts.  Row path: after
every check ckpt.pt holds the fingerprint, model and optimiser state, best_state, best_val, best_check, bad_checks,
checks_done, rows_seen, steps_run, rows_seen_at_best, steps_to_best, curve rows, train_seconds, val_seconds,
stop_reason, the current epoch, step_in_epoch (slices of the current epoch already passed), rng_epoch_start (the
rng_shuffle state BEFORE the current epoch's permutation was drawn) and the torch RNG state.  A resume redraws the
current epoch's permutation from rng_epoch_start and continues at step_in_epoch (a check on an epoch's last step stores
step_in_epoch = the epoch's step count, so the resume skips the epoch and starts the next, as the uninterrupted run
does).  The fingerprint = model, effective hparams, seed, max_frames, dataset identity (created, schema, sizes,
child_digest), the build stamp, the determinism flag and the TCN convolution implementation; a mismatch on resume
exits 3, never restarting silently.  n_attempts = lines of OUT/attempts.txt (one per start; reset by --no-resume or
when a finished run is rerun); resumed_from_check = checks_done of the checkpoint resumed from.

Test hooks (environment variables)
  CAMARGO_TRAIN_STOP_AFTER_EPOCH=k  epoch path: exit 75 after epoch k's checkpoint (train.py's hook)
  CAMARGO_TRAIN_STOP_AFTER_CHECK=k  row path: exit 75 after check k's checkpoint
  CAMARGO_TEST_VAL_SEQUENCE=<file>  row path: the value used for the best/patience decision at check k is line k of
                                    the file (floats; '#' comments); the validation pass still runs; recorded in
                                    metrics.json as test_val_sequence (gate C1b)
  CAMARGO_TEST_TRACE_DIR=<dir>      writes <dir>/init_state.pt (weights right after construction) and
                                    <dir>/batches.txt (per executed step: epoch, slice index, n_s, sha256[:16] of the
                                    step's row indices (MLP) or tile first rows (TCN)) (gate C3)
CAMARGO_TCN_CONV (conv|gemm) and CAMARGO_DETERMINISTIC act as in train.py (model G and GB).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402  (camargo, unchanged)
import models as M  # noqa: E402  (camargo, unchanged)
import train as T  # noqa: E402  (camargo train.py, unchanged; functions reused)
import data_loading_matched as DLM  # noqa: E402
import models_matched as MM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_SPLITS = DLM.EVAL_SPLITS
TEST_SPLITS = DLM.TEST_SPLITS
SUBSETS = T.SUBSETS
DEFAULT_EVAL_BATCH = {'G': 16384, 'GB': 16384}
MLP_EVAL_BATCH = T.MLP_EVAL_BATCH
STOP_ENV_EPOCH = T.STOP_ENV
STOP_ENV_CHECK = 'CAMARGO_TRAIN_STOP_AFTER_CHECK'
VAL_SEQ_ENV = 'CAMARGO_TEST_VAL_SEQUENCE'
TRACE_ENV = 'CAMARGO_TEST_TRACE_DIR'
STOP_EXIT_CODE = T.STOP_EXIT_CODE
FINGERPRINT_EXIT_CODE = 3
CURVE_HEADER_EPOCH = T.CURVE_HEADER
CURVE_HEADER_ROWS = 'check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds'
MATCHED_SOURCES = ('matched_common.py', 'models_matched.py', 'data_loading_matched.py', 'train_matched.py')
CAMARGO_SOURCES = ('data_loading.py', 'models.py', 'train.py')
EXPERIMENT_NAME = 'matched-1'


def log(msg):
    print(msg, flush=True)


class FingerprintMismatch(SystemExit):
    pass


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True, help='run config JSON')
    p.add_argument('--dataset', help='child directory (overrides CFG.dataset)')
    p.add_argument('--out', help='output directory (overrides CFG.out)')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), help='default auto')
    p.add_argument('--max-epochs', type=int, help='epoch path only: overrides hparams.max_epochs (refused in row mode)')
    p.add_argument('--max-frames', type=int, help='epoch path only (refused in row mode); as train.py')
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


# ---------------------------------------------------------------------------------- files and stamps
def write_json(path, obj):
    """JSON with sort_keys=True, indent=1, atomic (the trainer rewrites its own outputs, so overwrite is allowed)."""
    MC.write_json_atomic(path, T.clean_json(obj), overwrite=True)


def build_stamp():
    """sha256 of every training-side source (matched modules next to this file, camargo modules where imported from)
    and a combined hash: the build stamp of config.json and part of the fingerprint."""
    files = {}
    for name in MATCHED_SOURCES:
        files[name] = MC.sha256_file(os.path.join(HERE, name))
    for mod in (DL, M, T):
        files[os.path.basename(mod.__file__)] = MC.sha256_file(mod.__file__)
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode())
        h.update(files[name].encode())
    return {'sources': files, 'code_sha256': h.hexdigest()}


def is_tcn(name):
    return name in MM.TCN_MODELS


def fingerprint_of(name, hp, seed, max_frames, ds, stamp):
    src = {'model': name, 'hparams': hp, 'seed': seed, 'max_frames': max_frames,
           'data': {'created': ds.meta.get('created'), 'schema': ds.meta.get('schema_version'),
                    'n_frames': ds.n_frames, 'n_trials': ds.n_trials, 'child_digest': ds.meta.get('child_digest')},
           'code': stamp['code_sha256'], 'cudnn_deterministic': bool(torch.backends.cudnn.deterministic)}
    if is_tcn(name):
        src['tcn_conv_impl'] = T.tcn_conv_impl()
    return hashlib.sha256(json.dumps(T.clean_json(src), sort_keys=True).encode()).hexdigest()[:16]


def read_val_sequence():
    path = os.environ.get(VAL_SEQ_ENV)
    if not path:
        return None, None
    vals = []
    with open(path) as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if line:
                vals.append(float(line))
    return vals, os.path.abspath(path)


class Trace:
    """CAMARGO_TEST_TRACE_DIR hook: initial weights and a per-step digest of the batch order (gate C3)."""

    def __init__(self):
        d = os.environ.get(TRACE_ENV)
        self.dir = os.path.abspath(d) if d else None
        self.f = None
        if self.dir:
            os.makedirs(self.dir, exist_ok=True)
            self.f = open(os.path.join(self.dir, 'batches.txt'), 'a')

    def init_state(self, model):
        if self.dir:
            torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                       os.path.join(self.dir, 'init_state.pt'))

    def step(self, epoch, si, nb, idx_t):
        if self.f is not None:
            a = idx_t.detach().cpu().numpy().astype(np.int64)
            self.f.write('%d %d %d %s\n' % (epoch, si, nb, hashlib.sha256(a.tobytes()).hexdigest()[:16]))

    def close(self):
        if self.f is not None:
            self.f.close()
            self.f = None


# ---------------------------------------------------------------------------------- GB tile computation
def gb_tile_step(model, opt, dd, first_t, tile_len, train_mask, n_sel):
    """One GB optimiser step on the tiles starting at first_t: loss = MSE over the training rows inside the tiles
    (train.py's sequence_loss), tau0n/Bg gathered at the tile output rows and zeroed outside the loss mask."""
    x, rows, in_trial = dd.gather_tiles(first_t, tile_len, model.net.halo)
    mask = train_mask[rows] & in_trial
    pred = model.predict_sequence(x, dd.tau0n[rows], dd.Bg[rows], mask=mask)
    loss = T.sequence_loss(pred, dd.Y[rows], mask, n_sel)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss


@torch.no_grad()
def predict_tiles_gb(model, dd, plan, what='tau'):
    """GB outputs of plan's rows in plan's row order through the tile path: what='tau' (n, 3) or 'wrench' (n, 6).
    The output dtype follows the model (float32 in training; float64 in the C2 test)."""
    halo, tl = model.net.halo, plan.tile_len
    width = DL.N_TARGETS if what == 'tau' else DL.N_WRENCH
    out = None
    for ta, tb, ra, rb in plan.batches:
        x, rows, in_trial = dd.gather_tiles(plan.first_t[ta:tb], tl, halo)
        if what == 'tau':
            y = model.predict_sequence(x, dd.tau0n[rows], dd.Bg[rows], mask=in_trial)
        else:
            y = model.wrench_sequence(x)
        y = y.reshape(-1, width)
        if out is None:
            out = torch.empty((plan.tiles.n_rows, width), dtype=y.dtype, device=dd.device)
        out[ra:rb] = y[plan.local_t[ra:rb]]
    if out is None:
        out = torch.empty((0, width), dtype=torch.float32, device=dd.device)
    return out if plan.inverse is None else out[plan.inverse]


def _plan_for(model, dd, rows_t, eval_batch, plan):
    if plan is None:
        plan = T.TilePlan(dd, rows_t.cpu().numpy(), model.tile_len, T.eval_tiles_of(model, eval_batch))
    return plan


@torch.no_grad()
def predict_rows_m(model, dd, rows_t, eval_batch, plan=None):
    """Predictions (n, 3): GB through the GB tile path; A, B, D, G through train.py's predict_rows (unchanged)."""
    if not isinstance(model, MM.SeqHardPINN):
        return T.predict_rows(model, dd, rows_t, eval_batch, plan)
    was_training = model.training
    model.eval()
    out = predict_tiles_gb(model, dd, _plan_for(model, dd, rows_t, eval_batch, plan), 'tau')
    model.train(was_training)
    return out


@torch.no_grad()
def predict_wrench(model, dd, rows_t, eval_batch, plan=None):
    """The 6 outputs before the physics layer (n, 6): B batched MLP(x); GB tile path."""
    was_training = model.training
    model.eval()
    if isinstance(model, MM.SeqHardPINN):
        out = predict_tiles_gb(model, dd, _plan_for(model, dd, rows_t, eval_batch, plan), 'wrench')
    else:
        out = torch.empty((rows_t.shape[0], DL.N_WRENCH), dtype=torch.float32, device=dd.device)
        for a in range(0, rows_t.shape[0], eval_batch):
            r = rows_t[a:a + eval_batch]
            x, _, _ = T.make_batch(model, dd, r)
            out[a:a + r.shape[0]] = model.wrench(x)
    model.train(was_training)
    return out


# ---------------------------------------------------------------------------------- training
def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def train_torch(name, hp, ds, idx, device, seed, max_frames, out_dir, fingerprint, resume, n_attempts):
    """Section 6.1 / train.py train_torch: setup identical to train.py, then the epoch path or the row path."""
    rowmode = MM.row_mode(hp)
    train_rows = idx['train']
    if train_rows.size == 0:
        raise ValueError('no training rows (split 0, valid, finite Y)')
    if idx['val'].size == 0:
        raise ValueError('no validation rows (split 1, valid, finite Y); early stopping needs them')
    physics = name in MM.PHYSICS_MODELS
    windowed = is_tcn(name)
    tiles = tiles_per_step = None
    if windowed:
        tile_len = int(hp['tile_len'])
        halo = M.tcn_halo(hp['kernel'], hp['levels'])
        if halo > hp['window'] // 2:
            raise ValueError(f'model {name}: receptive field {2 * halo + 1} (levels {hp["levels"]}, kernel '
                             f'{hp["kernel"]}) exceeds the window {hp["window"]}: the shared sequence computation '
                             'does not apply (levels <= 4 at kernel 5)')
        tiles_per_step = hp['batch'] // tile_len
        if tiles_per_step < 1:
            raise ValueError(f'model {name}: batch {hp["batch"]} < tile_len {tile_len}')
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
        log(f'{name} tiles: tile_len {tile_len}, halo {halo} (input {tile_len + 2 * halo} frames per tile), '
            f'{tiles_per_step} tiles per step; training: {tiles.n_tiles} tiles with {tiles.n_rows} '
            f'training rows, {math.ceil(tiles.n_tiles / tiles_per_step)} steps per epoch')
    elif max_frames is not None and max_frames < train_rows.size:
        rng_sub = np.random.default_rng([seed, 1])
        pick = rng_sub.choice(train_rows.size, size=max_frames, replace=False)
        train_rows = np.sort(train_rows[pick]).astype(np.int32)
        log(f'training subsample: {train_rows.size} of {idx["train"].size} rows (seeded)')
    fields = ('X', 'Y') + (('tau0n', 'Bg') if physics else ())
    extra = MM.extra_of(name, hp)
    t0 = time.time()
    dd = ds.to_device(device, fields=fields, extra=extra, windows=windowed)
    log(f'resident on {device}: {", ".join(fields)}'
        + (f' (+{DLM.n_extra_cols(extra)} extra input columns: extra={extra})' if extra != 'none' else '')
        + (' + trial index arrays' if windowed else '') + f'; X {tuple(dd.X.shape)}')
    log(f'device copy took {time.time() - t0:.1f} s')
    used = np.concatenate([train_rows] + [idx[s] for s in EVAL_SPLITS])
    bad = np.intersect1d(dd.x_nonfinite_rows, used)
    if bad.size:
        raise ValueError(f'{bad.size} selected rows have non-finite inputs, e.g. rows {bad[:5].tolist()}')
    if dd.x_nonfinite_rows.size:
        log(f'note: {dd.x_nonfinite_rows.size} unselected rows had non-finite inputs; set to 0 '
            '(they can enter only as TCN context frames)')
    if physics:
        for nm in ('tau0n', 'Bg'):
            nb = T.check_finite_rows(getattr(dd, nm), used)
            if nb:
                raise ValueError(f'{nb} selected rows have non-finite {nm}')
    info = {'extra_inputs': extra, 'n_extra_cols': int(DLM.n_extra_cols(extra))}
    if windowed:
        half = hp['window'] // 2
        info['window_clipped'] = {s: int(ds.window_clipped(r, half).sum()) for s, r in
                                  (('train', train_rows),) + tuple((s, idx[s]) for s in EVAL_SPLITS)}
        log(f'centre rows whose {hp["window"]}-frame window extends beyond the own trial (edge replication): '
            + ', '.join(f'{k} {v}' for k, v in info['window_clipped'].items()))

    torch.manual_seed(seed)
    model = MM.build_model_matched(name, hp, in_dim=int(dd.X.shape[1])).to(device)
    n_params = M.count_params(model)
    trace = Trace()
    trace.init_state(model)
    log('model ' + MM.describe(model))
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    eval_batch = int(hp.get('eval_batch', DEFAULT_EVAL_BATCH.get(name, MLP_EVAL_BATCH)))
    batch = hp['batch']
    seq = bool(getattr(model, 'sequential', False))
    plans = {}
    tile_first_t = tile_n_sel = train_mask = None
    if seq:
        if model.net.halo != halo:
            raise RuntimeError(f'TCN halo {model.net.halo} != tcn_halo {halo}')
        model.conv_impl = T.tcn_conv_impl()
        log(f'{name} convolutions: {model.conv_impl} ({T.TCN_CONV_ENV}={os.environ.get(T.TCN_CONV_ENV)})')
        eval_tiles = T.eval_tiles_of(model, eval_batch)
        t0 = time.time()
        plans = {s: T.TilePlan(dd, idx[s], tile_len, eval_tiles) for s in EVAL_SPLITS}
        tile_first_t = dd.rows(tiles.first)
        tile_n_sel = tiles.n_sel
        train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool, device=device)
        train_mask[dd.rows(train_rows)] = True
        log(f'{name} prediction tiles ({eval_tiles} per forward pass): '
            + ', '.join(f'{s} {plans[s].n_tiles}' for s in EVAL_SPLITS))
        log(f'tile plans took {time.time() - t0:.1f} s')
        info.update({'tile_len': tile_len, 'tiles_per_step': tiles_per_step, 'halo': halo,
                     'n_tiles_train': tiles.n_tiles,
                     'steps_per_epoch': int(math.ceil(tiles.n_tiles / tiles_per_step)),
                     'n_tiles_eval': {s: plans[s].n_tiles for s in EVAL_SPLITS},
                     'eval_tiles_per_batch': eval_tiles, 'tcn_conv_impl': model.conv_impl})
    else:
        info['n_tiles_train'] = None

    def tile_step(first_t, nb):
        if isinstance(model, MM.SeqHardPINN):
            return gb_tile_step(model, opt, dd, first_t, tile_len, train_mask, nb)
        return T.tile_step(model, opt, dd, first_t, tile_len, train_mask, nb)

    rng_shuffle = np.random.default_rng([seed, 2])
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    ck = None
    if os.path.exists(ckpt_path):
        if not resume:
            os.remove(ckpt_path)
            log('removed ckpt.pt (--no-resume)')
        else:
            ck = load_checkpoint(ckpt_path)
            if ck.get('fingerprint') != fingerprint:
                log(f'ckpt.pt fingerprint {ck.get("fingerprint")} != {fingerprint}: refused (exit '
                    f'{FINGERPRINT_EXIT_CODE}); delete ckpt.pt or use --no-resume to start afresh')
                raise FingerprintMismatch(FINGERPRINT_EXIT_CODE)
            if bool(ck.get('row_mode', False)) != rowmode:
                log('ckpt.pt was written by the other cadence path: refused')
                raise FingerprintMismatch(FINGERPRINT_EXIT_CODE)

    train_t = None if seq else dd.rows(train_rows)
    val_t = dd.rows(idx['val'])
    y_val = dd.Y[val_t]
    n_tr = int(train_rows.size)
    common = dict(name=name, hp=hp, model=model, opt=opt, dd=dd, device=device, plans=plans, seq=seq,
                  tiles=tiles, tiles_per_step=tiles_per_step, tile_first_t=tile_first_t, tile_n_sel=tile_n_sel,
                  train_t=train_t, val_t=val_t, y_val=y_val, n_tr=n_tr, batch=batch, eval_batch=eval_batch,
                  rng_shuffle=rng_shuffle, ckpt_path=ckpt_path, ck=ck, fingerprint=fingerprint, trace=trace,
                  tile_step=tile_step, n_attempts=n_attempts)
    try:
        if rowmode:
            run = _train_rows(**common)
        else:
            run = _train_epochs(**common)
    finally:
        trace.close()
    best_state = run.pop('best_state')
    if best_state is not None:
        model.load_state_dict(best_state)
    preds, wrenches = {}, {}
    for s in EVAL_SPLITS:
        rows_t = dd.rows(idx[s])
        preds[s] = predict_rows_m(model, dd, rows_t, eval_batch, plans.get(s)).cpu().numpy().astype(np.float32)
        if physics:
            wrenches[s] = predict_wrench(model, dd, rows_t, eval_batch, plans.get(s)).cpu().numpy().astype(np.float32)
    info.update(run)
    info.update({'n_params': n_params, 'n_train_frames': n_tr, 'eval_batch': eval_batch})
    if windowed:
        info.update({'receptive_field': int(model.net.receptive_field),
                     'input_offsets': list(model.net.offsets), 'window': int(hp['window']),
                     'window_padding': DL.WINDOW_PADDING})
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return preds, wrenches, info, model_state


def _ckpt_common(model, opt, best_state, fingerprint, curve, train_seconds, stop_reason, n_attempts):
    return {'fingerprint': fingerprint, 'model': model.state_dict(), 'opt': opt.state_dict(),
            'best_state': best_state, 'curve': curve, 'train_seconds': train_seconds,
            'stop_reason': stop_reason or '', 'torch_rng': torch.get_rng_state(), 'n_attempts': int(n_attempts)}


def _train_epochs(name, hp, model, opt, dd, device, plans, seq, tiles, tiles_per_step, tile_first_t, tile_n_sel,
                  train_t, val_t, y_val, n_tr, batch, eval_batch, rng_shuffle, ckpt_path, ck, fingerprint, trace,
                  tile_step, n_attempts):
    """The per-epoch path of camargo train.py (train_torch's loop), unchanged except for GB and the step count."""
    if os.environ.get(VAL_SEQ_ENV):
        raise ValueError(f'{VAL_SEQ_ENV} applies to the row path only')
    patience, max_epochs = hp['patience'], hp['max_epochs']
    best_state, best_val, best_epoch, bad_epochs = None, float('inf'), 0, 0
    curve, train_seconds, start_epoch, stop_reason, resumed_from = [], 0.0, 0, None, None
    steps_run, steps_to_best = 0, 0
    if ck is not None:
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
        steps_run, steps_to_best = int(ck.get('steps_run', 0)), int(ck.get('steps_to_best', 0))
        resumed_from = start_epoch
        log(f'resumed from ckpt.pt after epoch {start_epoch} (best {best_val:.6g} at epoch {best_epoch})')
    stop_after = os.environ.get(STOP_ENV_EPOCH)
    stop_after = int(stop_after) if stop_after else None
    model.train()
    for epoch in range(start_epoch + 1, max_epochs + 1):
        if stop_reason is not None or bad_epochs >= patience:
            break
        t_ep = time.time()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        part_sums = {}
        if seq:
            perm_np = rng_shuffle.permutation(tiles.n_tiles)
            perm = torch.from_numpy(perm_np).to(device)
            n_step = T.step_counts(tile_n_sel[perm_np], tiles_per_step)
            for si, a in enumerate(range(0, tiles.n_tiles, tiles_per_step)):
                nb = int(n_step[si])
                if nb == 0:
                    continue
                first = tile_first_t[perm[a:a + tiles_per_step]]
                trace.step(epoch, si, nb, first)
                loss = tile_step(first, nb)
                loss_sum += loss.detach().double() * nb
                steps_run += 1
        else:
            perm = torch.from_numpy(rng_shuffle.permutation(n_tr)).to(device)
            for si, a in enumerate(range(0, n_tr, batch)):
                r = train_t[perm[a:a + batch]]
                trace.step(epoch, si, int(r.shape[0]), r)
                x, tb, bb = T.make_batch(model, dd, r)
                loss, parts = model.loss(x, dd.Y[r], tb, bb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                nb = r.shape[0]
                loss_sum += loss.detach().double() * nb
                for k, v in parts.items():
                    part_sums[k] = part_sums.get(k, 0.0) + v.detach().double() * nb
                steps_run += 1
        train_loss = float(loss_sum) / n_tr
        val_rmse = T.pooled_rmse(predict_rows_m(model, dd, val_t, eval_batch, plans.get('val')), y_val)
        train_seconds += time.time() - t_ep
        if math.isfinite(val_rmse) and val_rmse < best_val:
            best_val, best_epoch, bad_epochs = val_rmse, epoch, 0
            best_state = T.state_copy(model)
            steps_to_best = steps_run
        else:
            bad_epochs += 1
        curve.append([epoch, train_loss, val_rmse, train_seconds])
        log(f'epoch {epoch:3d}/{max_epochs}  train_loss {train_loss:.6g}  val_rmse {val_rmse:.6g}  '
            f'best {best_val:.6g} (epoch {best_epoch})  {train_seconds:.1f} s')
        if not math.isfinite(train_loss):
            stop_reason = 'non_finite_training_loss'
            log('non-finite training loss: training stops; the best epoch so far is used')
        ckd = _ckpt_common(model, opt, best_state, fingerprint, curve, train_seconds, stop_reason, n_attempts)
        ckd.update({'row_mode': False, 'epoch': epoch, 'best_val': best_val, 'best_epoch': best_epoch,
                    'bad_epochs': bad_epochs, 'rng_shuffle': json.dumps(rng_shuffle.bit_generator.state),
                    'steps_run': steps_run, 'steps_to_best': steps_to_best})
        T.torch_save(ckd, ckpt_path)
        if stop_after is not None and epoch == stop_after:
            log(f'{STOP_ENV_EPOCH}={stop_after}: exiting after the checkpoint (test hook)')
            sys.exit(STOP_EXIT_CODE)
        if stop_reason is not None:
            break
    if stop_reason is None:
        stop_reason = 'early_stopping' if bad_epochs >= patience else 'max_epochs'
    return {'best_state': best_state, 'curve': curve, 'cadence': 'epoch',
            'best_epoch': int(best_epoch), 'epochs_run': int(len(curve)), 'stop_reason': stop_reason,
            'train_seconds': float(train_seconds), 'best_val_rmse_epoch': best_val,
            'resumed_from_epoch': resumed_from, 'steps_run': steps_run, 'steps_to_best': steps_to_best,
            'best_check': None, 'checks_run': None, 'rows_seen_at_best': None, 'steps_per_check_mean': None,
            'resumed_from_check': None}


def _train_rows(name, hp, model, opt, dd, device, plans, seq, tiles, tiles_per_step, tile_first_t, tile_n_sel,
                train_t, val_t, y_val, n_tr, batch, eval_batch, rng_shuffle, ckpt_path, ck, fingerprint, trace,
                tile_step, n_attempts):
    """Section 6.1: validation every R training rows of the epoch-ordered stream; see the module docstring."""
    R = int(hp['val_every_rows'])
    patience_checks, max_checks = int(hp['patience_checks']), int(hp['max_checks'])
    if batch > R:
        raise ValueError(f'row mode: rows per step can exceed R (batch {batch} > val_every_rows {R})')
    val_seq, val_seq_path = read_val_sequence()
    if val_seq is not None:
        log(f'{VAL_SEQ_ENV}: the best/patience decisions use {len(val_seq)} scripted validation values (test hook)')
    st = {'best_val': float('inf'), 'best_check': 0, 'bad_checks': 0, 'checks_done': 0, 'rows_seen': 0,
          'steps_run': 0, 'rows_seen_at_best': 0, 'steps_to_best': 0, 'train_seconds': 0.0,
          'val_seconds': 0.0, 'epoch': 0, 'step_in_epoch': 0, 'rng_epoch_start': None}
    best_state, curve, stop_reason, resumed_from = None, [], None, None
    pending_resume = False
    if ck is not None:
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        best_state = ck['best_state']
        curve = [list(r) for r in ck['curve']]
        stop_reason = ck.get('stop_reason') or None
        for k in ('best_check', 'bad_checks', 'checks_done', 'rows_seen', 'steps_run', 'rows_seen_at_best',
                  'steps_to_best', 'epoch', 'step_in_epoch'):
            st[k] = int(ck[k])
        for k in ('best_val', 'train_seconds', 'val_seconds'):
            st[k] = float(ck[k])
        st['rng_epoch_start'] = ck['rng_epoch_start']
        rng_shuffle.bit_generator.state = json.loads(ck['rng_epoch_start'])
        torch.set_rng_state(ck['torch_rng'])
        resumed_from = st['checks_done']
        pending_resume = True
        log(f'resumed from ckpt.pt after check {st["checks_done"]} (epoch {st["epoch"]}, step {st["step_in_epoch"]}'
            f' of it; best {st["best_val"]:.6g} at check {st["best_check"]})')
    stop_after = os.environ.get(STOP_ENV_CHECK)
    stop_after = int(stop_after) if stop_after else None

    interval_loss = torch.zeros((), dtype=torch.float64, device=device)
    interval_rows = 0
    t_mark = time.time()
    model.train()

    def do_check():
        nonlocal interval_loss, interval_rows, t_mark, best_state, stop_reason
        tv = time.time()
        val_rmse = T.pooled_rmse(predict_rows_m(model, dd, val_t, eval_batch, plans.get('val')), y_val)
        if val_seq is not None:
            if st['checks_done'] >= len(val_seq):
                raise ValueError(f'{VAL_SEQ_ENV}: no value for check {st["checks_done"] + 1}')
            val_rmse = float(val_seq[st['checks_done']])
        val_sec = time.time() - tv
        st['checks_done'] += 1
        k = st['checks_done']
        train_loss = float(interval_loss) / interval_rows
        now = time.time()
        st['train_seconds'] += now - t_mark
        st['val_seconds'] += val_sec
        if math.isfinite(val_rmse) and val_rmse < st['best_val']:
            st['best_val'], st['best_check'], st['bad_checks'] = val_rmse, k, 0
            st['rows_seen_at_best'], st['steps_to_best'] = st['rows_seen'], st['steps_run']
            best_state = T.state_copy(model)
        else:
            st['bad_checks'] += 1
        curve.append([k, st['rows_seen'], st['steps_run'], st['epoch'], st['rows_seen'] / n_tr, train_loss,
                      val_rmse, st['train_seconds'], val_sec])
        log(f'check {k:3d}/{max_checks}  rows {st["rows_seen"]}  epoch {st["epoch"]}  train_loss {train_loss:.6g}  '
            f'val_rmse {val_rmse:.6g}  best {st["best_val"]:.6g} (check {st["best_check"]})  '
            f'{st["train_seconds"]:.1f} s')
        if not math.isfinite(train_loss):
            stop_reason = 'non_finite_training_loss'
            log('non-finite training loss: training stops; the best check so far is used')
        elif st['bad_checks'] >= patience_checks:
            stop_reason = 'early_stopping'
        elif k >= max_checks:
            stop_reason = 'max_checks'
        ckd = _ckpt_common(model, opt, best_state, fingerprint, curve, st['train_seconds'], stop_reason, n_attempts)
        ckd.update({'row_mode': True, **{key: st[key] for key in (
            'best_val', 'best_check', 'bad_checks', 'checks_done', 'rows_seen', 'steps_run', 'rows_seen_at_best',
            'steps_to_best', 'val_seconds', 'epoch', 'step_in_epoch', 'rng_epoch_start')}})
        T.torch_save(ckd, ckpt_path)
        interval_loss = torch.zeros((), dtype=torch.float64, device=device)
        interval_rows = 0
        t_mark = time.time()
        if stop_after is not None and k == stop_after:
            log(f'{STOP_ENV_CHECK}={stop_after}: exiting after the checkpoint (test hook)')
            sys.exit(STOP_EXIT_CODE)

    while stop_reason is None:
        if pending_resume:
            pending_resume = False
            epoch, start_step = st['epoch'], st['step_in_epoch']
            rng_state = st['rng_epoch_start']           # the generator was set to it above
        else:
            epoch, start_step = st['epoch'] + 1, 0
            rng_state = json.dumps(rng_shuffle.bit_generator.state)
        st['epoch'], st['rng_epoch_start'] = epoch, rng_state
        if seq:
            perm_np = rng_shuffle.permutation(tiles.n_tiles)
            perm = torch.from_numpy(perm_np).to(device)
            n_step = T.step_counts(tile_n_sel[perm_np], tiles_per_step)
            unit = tiles_per_step
        else:
            perm = torch.from_numpy(rng_shuffle.permutation(n_tr)).to(device)
            n_step = np.array([min(batch, n_tr - a) for a in range(0, n_tr, batch)], dtype=np.int64)
            unit = batch
        st['step_in_epoch'] = start_step
        for si in range(start_step, int(n_step.size)):
            nb = int(n_step[si])
            a = si * unit
            if nb == 0:
                st['step_in_epoch'] = si + 1
                continue
            if seq:
                first = tile_first_t[perm[a:a + tiles_per_step]]
                trace.step(epoch, si, nb, first)
                loss = tile_step(first, nb)
            else:
                r = train_t[perm[a:a + batch]]
                trace.step(epoch, si, nb, r)
                x, tb, bb = T.make_batch(model, dd, r)
                loss, _parts = model.loss(x, dd.Y[r], tb, bb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            interval_loss += loss.detach().double() * nb
            interval_rows += nb
            st['rows_seen'] += nb
            st['steps_run'] += 1
            st['step_in_epoch'] = si + 1
            if st['rows_seen'] // R > st['checks_done']:
                do_check()
                if stop_reason is not None:
                    break
    checks = st['checks_done']
    vsec = [r[8] for r in curve]
    return {'best_state': best_state, 'curve': curve, 'cadence': 'rows',
            'val_every_rows': R, 'patience_checks': patience_checks, 'max_checks': max_checks,
            'best_epoch': None, 'epochs_run': None, 'stop_reason': stop_reason,
            'train_seconds': float(st['train_seconds']), 'best_check': st['best_check'], 'checks_run': checks,
            'rows_seen_at_best': st['rows_seen_at_best'], 'rows_seen_total': st['rows_seen'],
            'steps_to_best': st['steps_to_best'], 'steps_run': st['steps_run'], 'epochs_started': st['epoch'],
            'epoch_frac_at_best': st['rows_seen_at_best'] / n_tr, 'best_val_rmse_check': st['best_val'],
            'val_seconds_total': float(sum(vsec)), 'val_seconds_mean': float(np.mean(vsec)) if vsec else None,
            'steps_per_check_mean': st['steps_run'] / checks if checks else None,
            'resumed_from_check': resumed_from, 'resumed_from_epoch': None,
            'test_val_sequence': val_seq_path}


# ---------------------------------------------------------------------------------- main
def count_attempts(out_dir, reset):
    """Append one line to OUT/attempts.txt (reset first if asked) and return the number of lines."""
    path = os.path.join(out_dir, 'attempts.txt')
    if reset and os.path.exists(path):
        os.remove(path)
    with open(path, 'a') as f:
        f.write('%s pid %d host %s\n' % (datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                                         os.getpid(), platform.node()))
    with open(path) as f:
        return sum(1 for line in f if line.strip())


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
    hp = MM.resolve_hparams_matched(name, cfg.get('hparams') or {})
    rowmode = MM.row_mode(hp)
    if rowmode:
        if args.max_epochs is not None:
            raise SystemExit('--max-epochs is refused in row mode (val_every_rows is set; PRE_SPEC 6.1)')
        if args.max_frames is not None:
            raise SystemExit('--max-frames is refused in row mode (val_every_rows is set; PRE_SPEC 6.1)')
        if hp['batch'] > hp['val_every_rows']:
            raise SystemExit(f'row mode: batch {hp["batch"]} > val_every_rows {hp["val_every_rows"]} (refused)')
        if is_tcn(name) and T.tcn_conv_impl() != 'gemm':
            raise SystemExit(f'row mode: model {name} needs {T.TCN_CONV_ENV}=gemm (PRE_SPEC 6: gemm convolutions '
                             f'enforced), got {T.tcn_conv_impl()!r} (refused)')
    elif args.max_epochs is not None:
        hp['max_epochs'] = int(args.max_epochs)
    max_frames = args.max_frames
    config_id = cfg.get('config_id')
    run_name = cfg.get('run_name') or f'{name}_{config_id}_s{seed}'
    root = os.path.abspath(args.root) if args.root else os.getcwd()
    dataset_dir = T.resolve_path(cfg['dataset'], root)
    out_dir = T.resolve_path(cfg['out'], root)
    os.makedirs(out_dir, exist_ok=True)
    done_path = os.path.join(out_dir, 'done.txt')
    rerun = os.path.exists(done_path)
    if rerun:
        os.remove(done_path)
        log('removed an existing done.txt (this run rewrites the outputs)')
    n_attempts = count_attempts(out_dir, reset=args.no_resume or rerun)

    device = T.pick_device(args.device)
    threads = args.threads or (2 if device.type == 'cuda' else 4)
    torch.set_num_threads(threads)
    determinism = T.seed_everything(seed)
    device_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor() or 'cpu'
    log(f'run {run_name}: model {name} arm {cfg.get("arm")} config {config_id} seed {seed}; cadence '
        f'{"rows" if rowmode else "epoch"}')
    log(f'hparams {json.dumps(hp)}; overrides {json.dumps(overrides)}')
    log(f'device {device} ({device_name}); torch threads {threads}; torch {torch.__version__}, '
        f'numpy {np.__version__}, python {platform.python_version()}; deterministic convolutions '
        f'{determinism["cudnn_deterministic"]} ({determinism["gpu_conv_backend"]})')
    log(f'dataset {dataset_dir}\nout {out_dir}')

    t0 = time.time()
    ds = DLM.load_dataset(dataset_dir, mmap=True)
    idx = {s: ds.indices(s) for s in ('train',) + EVAL_SPLITS}
    log(f'dataset: {ds.n_frames} frames, {ds.n_trials} trials, {ds.n_features} features')
    log('usable rows (valid frames, finite Y): ' + ', '.join(f'{s} {idx[s].size}' for s in idx))
    log(f'dataset opened in {time.time() - t0:.1f} s')
    stamp = build_stamp()
    fingerprint = fingerprint_of(name, hp, seed, max_frames, ds, stamp)
    ignored = list(MM.IGNORED_IN_ROW_MODE) if rowmode else []
    config_out = dict(cfg)
    config_out.update({
        'run_name': run_name, 'model': name, 'seed': seed, 'config_id': config_id, 'hparams': hp,
        'dataset': cfg['dataset'], 'out': cfg['out'], 'overrides': overrides, 'max_frames': max_frames,
        'arm': cfg.get('arm', (cfg.get('experiment') or {}).get('arm')),
        'experiment': cfg.get('experiment'),
        'child_digest': ds.meta.get('child_digest'),
        'cadence': 'rows' if rowmode else 'epoch',
        'ignored_hparams': ignored,
        'build': stamp,
        'resolved': {'config_file': cfg_path, 'dataset': dataset_dir, 'out': out_dir, 'root': root,
                     'device': str(device), 'device_name': device_name, 'threads': threads},
        'fingerprint': fingerprint,
        'dataset_created': ds.meta.get('created'),
        'determinism': determinism,
        **({'tcn_conv_impl': T.tcn_conv_impl()} if is_tcn(name) else {}),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__}})
    write_json(os.path.join(out_dir, 'config.json'), config_out)

    try:
        preds, wrenches, info, model_state = train_torch(name, hp, ds, idx, device, seed, max_frames, out_dir,
                                                         fingerprint, not args.no_resume, n_attempts)
    except FingerprintMismatch as e:
        return int(e.code)

    curve = info.pop('curve')
    if info['cadence'] == 'rows':
        lines = [CURVE_HEADER_ROWS] + ['%d,%d,%d,%d,%.10g,%.10g,%.10g,%.4f,%.4f' % tuple(r) for r in curve]
    else:
        lines = [CURVE_HEADER_EPOCH] + [f'{int(e)},{tl:.10g},{vr:.10g},{sec:.4f}' for e, tl, vr, sec in curve]
    T.write_text(os.path.join(out_dir, 'curve.csv'), '\n'.join(lines) + '\n')
    metrics = {'run_name': run_name, 'model': name, 'arm': config_out['arm'], 'config_id': config_id, 'seed': seed,
               'units': 'N m/kg', 'target_names': ds.target_names, 'experiment_name': EXPERIMENT_NAME}
    test_metrics = {'run_name': run_name, 'model': name, 'arm': config_out['arm'], 'config_id': config_id,
                    'seed': seed, 'units': 'N m/kg', 'target_names': ds.target_names}
    write_wrench = bool((cfg.get('experiment') or {}).get('write_wrench')) and name in MM.PHYSICS_MODELS
    for s in EVAL_SPLITS:
        rows = idx[s]
        pred = preds[s]
        if pred.shape != (rows.size, DL.N_TARGETS) or pred.dtype != np.float32:
            raise RuntimeError(f'prediction for {s} has shape {pred.shape} {pred.dtype}')
        T.write_npy(os.path.join(out_dir, f'idx_{s}.npy'), rows.astype(np.int32))
        T.write_npy(os.path.join(out_dir, f'pred_{s}.npy'), pred)
        if write_wrench:
            T.write_npy(os.path.join(out_dir, f'wrench_{s}.npy'), wrenches[s])
        block = T.compute_metrics(pred, np.asarray(ds.Y[rows], dtype=np.float32), ds.stance(rows), ds.target_names)
        (test_metrics if s in TEST_SPLITS else metrics)[s] = block
    metrics['selection_metric'] = metrics['val']['all']['pooled']
    for key in ('train_seconds', 'n_params', 'n_train_frames'):
        metrics[key] = info.pop(key)
    metrics['device'] = str(device)
    metrics['device_name'] = device_name
    metrics['determinism'] = determinism
    metrics.update(info)
    metrics['n_attempts'] = n_attempts
    metrics['write_wrench'] = write_wrench
    metrics['total_seconds'] = time.time() - t_total
    metrics['fingerprint'] = fingerprint
    metrics['build_code_sha256'] = stamp['code_sha256']
    metrics['resources'] = T.resource_usage(device)
    sel = metrics['selection_metric']
    ref = metrics.get('best_val_rmse_check') if info['cadence'] == 'rows' else metrics.get('best_val_rmse_epoch')
    if sel is not None and ref is not None and math.isfinite(ref) and abs(sel - ref) > 1e-6 \
            and metrics.get('test_val_sequence') is None:
        log(f'warning: val pooled RMSE of the restored weights {sel:.8g} differs from the best check/epoch value '
            f'{ref:.8g}')
    write_json(os.path.join(out_dir, 'metrics.json'), metrics)
    write_json(os.path.join(out_dir, 'test_metrics.json'), test_metrics)
    if model_state is not None:
        T.torch_save(model_state, os.path.join(out_dir, 'model.pt'))
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    log('val ' + ' '.join(f'{k} {v:.6g}' for k, v in metrics['val']['all'].items() if k != 'n' and v is not None))
    log('test frames (metrics in test_metrics.json, not printed: blinding until the final evaluation): '
        + ', '.join(f'{s} {test_metrics[s]["all"]["n"]}' for s in TEST_SPLITS))
    if info['cadence'] == 'rows':
        log(f'best check {metrics["best_check"]} of {metrics["checks_run"]} ({metrics["stop_reason"]}), '
            f'{metrics["n_params"]} parameters, {metrics["train_seconds"]:.1f} s training')
    else:
        log(f'best epoch {metrics["best_epoch"]}, {metrics["n_params"]} parameters, '
            f'{metrics["train_seconds"]:.1f} s training')
    log(f'{metrics["total_seconds"]:.1f} s total')
    T.write_text(done_path, f'{run_name} {datetime.datetime.now().isoformat(timespec="seconds")}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
