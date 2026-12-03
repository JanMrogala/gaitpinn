#!/usr/bin/env python3
"""Forward passes of the stored hard-ID PINN runs (model B) for PRE_SPEC.md Amendment A10.

    python -I -B infer_a10.py [--runs RUN ...] [--results DIR] [--dataset DIR] [--out DIR]
                              [--splits SPLIT ...] [--batch 65536] [--device auto|cuda|cpu]
                              [--threads T] [--expected-created STAMP] [--overwrite]

Amendment A10 item 5 (variant B, the reference) and item 7(b).  Defaults: the runs
B_h512_d3_lr1e-3_s0, _s1 and _s2 under camargo_data/lumi_results_a7, the dataset
camargo_data/dataset_a7 and the output root camargo_data/infer_a10 (paths in the project directory
of this script), the splits val, test_primary and test_secondary.  For every run and split:

1. config.json (json.load): model 'B', run_name, config_id and seed as in the directory name,
   done.txt present, dataset_created equal to the dataset's meta.json created stamp, which must be
   2026-10-22T17:41:00Z (the dataset_a7 build of Amendment A9); hparams through
   models.resolve_hparams.
2. The network as train.py builds it: models.build_model('B', hparams, in_dim=48) (HardPINN: MLP ->
   w_hat (6) -> tau = tau0n + Bg w_hat); model.pt (the best-epoch state_dict that train.py writes)
   through torch.load(map_location=device, weights_only=True) and load_state_dict(strict=True);
   model.eval(), no gradients, float32 matrix products at the 'highest' precision (no TF32).
3. Rows: idx_<split>.npy of the run (int32, strictly increasing), which must equal the usable rows of
   the split (valid frame and finite Y; data_loading.CamargoDataset.indices).  Inputs:
   (X - meta.norm.mean) / max(meta.norm.std, 1e-6) in float32, computed with torch on the device by
   the expression of CamargoDataset.to_device (elementwise, so gathering the split's rows first
   changes no value); tau0n and Bg as float32 tensors.  A row with a non-finite input, tau0n or Bg
   stops the script (train.py refuses such rows).
4. y = train.predict_rows(model, ...) on the split's rows in the order of idx_<split>.npy, in batches
   of --batch rows (65536 = the evaluation batch of training for B): the prediction code of training,
   HardPINN.predict = tau0n + einsum('bij,bj->bi', Bg, net(x)).  w_hat = HardPINN.wrench(x) = net(x)
   on the same batches: (n, 6), the right-foot wrench in the pelvis-heading frame of A9, forces in
   body weights and moments in body weights x m.
5. Reproduction check (A10 item 5): the maximum and the mean of |y - pred_<split>.npy| over the
   n x 3 entries, and the same for y64 = tau0n + Bg w_hat recomputed in float64 from the saved
   float32 w_hat (the way an evaluation combines the wrench with the physics map).  Both maxima must
   be below 1e-4 N m/kg.  Also recorded: whether y equals tau0n + Bg w_hat of the same batches on the
   device bit for bit.

Outputs in OUT/<run>/ (each file written atomically): wrench_<split>.npy (float32 (n, 6), rows in the
order of idx_<split>.npy), idx_<split>.npy (a byte copy of the run's file; md5 of source and copy in
repro.json), repro.json (per split: n, the differences, device, torch version, times; provenance of
the run files and of the code) and log.txt (the printed lines of the run).

Blinding (A10 item 7(b)).  About test_primary and test_secondary the script prints frame counts and
the reproduction differences of step 5 only, and stores nothing else that is a number about these
rows except times and file digests; it compares no prediction with a target on them.  On the
validation split it also reports the pooled RMSE of the recomputed and of the stored prediction, the
numpy-against-torch difference of the standardised inputs and the predict-against-wrench difference.

Exit status: 0 when every split of every run reproduces; 3 when a maximum is at or above 1e-4
(repro.json says reproduced false; the wrench file is still written for the investigation and is not
to be used by the evaluation); 2 when an output exists and --overwrite is not given; other non-zero
on errors.  Files fetched from LUMI are untrusted: np.load(allow_pickle=False), json.load,
torch.load(weights_only=True).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402
import evaluate as EV  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_RESULTS = os.path.join(PROJECT, 'camargo_data', 'lumi_results_a7')
DEFAULT_DATASET = os.path.join(PROJECT, 'camargo_data', 'dataset_a7')
DEFAULT_OUT = os.path.join(PROJECT, 'camargo_data', 'infer_a10')
DEFAULT_RUNS = tuple(f'B_h512_d3_lr1e-3_s{s}' for s in (0, 1, 2))
EXPECTED_CREATED = '2026-10-22T17:41:00Z'
MODEL = 'B'
N_INPUTS = 48
SPLITS = DL.EVAL_SPLITS                    # ('val', 'test_primary', 'test_secondary')
VAL = 'val'
TOL = 1e-4                                 # N m/kg, A10 item 5
HOST_CHUNK = 1 << 20                       # rows gathered from the memory-mapped arrays at a time
EXIT_EXISTS = 2
EXIT_NOT_REPRODUCED = 3
CODE_FILES = ('infer_a10.py', 'models.py', 'data_loading.py', 'train.py', 'evaluate.py')
SPEC = 'PRE_SPEC.md Amendment A10 item 5 (variant B, the reference) and item 7(b)'
DEFINITIONS = {
    'max_abs_diff': 'maximum over the n x 3 entries of |y - pred|, y = HardPINN.predict through '
                    'train.predict_rows on this device (float32), pred = the stored pred_<split>.npy '
                    'of the run; N m/kg',
    'mean_abs_diff': 'mean over the n x 3 entries of the same; N m/kg',
    'max_abs_diff_f64_from_saved_wrench': 'the same maximum with y = tau0n + einsum(Bg, w_hat) in '
                                          'float64 from the saved float32 wrench_<split>.npy and the '
                                          'dataset tau0n.npy and Bg.npy',
    'mean_abs_diff_f64_from_saved_wrench': 'the mean of the same',
    'reproduced': 'max_abs_diff and max_abs_diff_f64_from_saved_wrench both below 1e-4 N m/kg '
                  '(A10 item 5)',
    'predict_equals_head_of_saved_wrench_bitwise': 'y equals tau0n + einsum(Bg, w_hat) of the same '
                                                   'batch on the device bit for bit',
    'wrench': 'w_hat = HardPINN.wrench(x) = net(x), (n, 6) float32 in the row order of '
              'idx_<split>.npy: Fx Fy Fz in body weights and Mx My Mz in body weights x m, '
              'right-foot wrench in the pelvis-heading frame of Amendment A9 (the frame of the '
              'dataset w_bw.npy and Bg.npy)',
}


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def utc_of(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def digest(path, algo='md5'):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def code_provenance():
    out = {}
    for name in CODE_FILES:
        p = os.path.join(HERE, name)
        out[name] = {'path': p, 'modified_utc': utc_of(os.stat(p).st_mtime),
                     'sha256': digest(p, 'sha256')}
    return out


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Logger:
    """Prints a line after the wording check of evaluate.check_wording and keeps it."""

    def __init__(self, lines=None):
        self.lines = list(lines or [])

    def __call__(self, msg):
        EV.check_wording(msg)
        print(msg, flush=True)
        self.lines.append(msg)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', nargs='+', default=list(DEFAULT_RUNS),
                   help='run directory names under --results (default: B_h512_d3_lr1e-3_s0, _s1, _s2)')
    p.add_argument('--results', default=DEFAULT_RESULTS, help='root of the stored A7 runs')
    p.add_argument('--dataset', default=DEFAULT_DATASET, help='dataset_a7 directory')
    p.add_argument('--out', default=DEFAULT_OUT, help='output root; files go to OUT/<run>/')
    p.add_argument('--splits', nargs='+', default=list(SPLITS), choices=SPLITS,
                   help='splits to process (default: all three)')
    p.add_argument('--batch', type=int, default=T.MLP_EVAL_BATCH,
                   help=f'rows per forward pass (default {T.MLP_EVAL_BATCH}, the evaluation batch of training)')
    p.add_argument('--device', choices=('auto', 'cuda', 'cpu'), default='auto')
    p.add_argument('--threads', type=int, help='torch CPU threads (default 2 on cuda, 4 on cpu, as train.py)')
    p.add_argument('--expected-created', default=EXPECTED_CREATED,
                   help=f'required meta.json created stamp of the dataset (default {EXPECTED_CREATED})')
    p.add_argument('--overwrite', action='store_true', help='replace existing outputs of a run')
    a = p.parse_args(argv)
    if a.batch < 1:
        p.error('--batch must be >= 1')
    if a.threads is not None and a.threads < 1:
        p.error('--threads must be >= 1')
    for r in a.runs:
        if not r or r != os.path.basename(r) or r in ('.', '..'):
            p.error(f'--runs takes directory names under --results, got {r!r}')
    if len(set(a.runs)) != len(a.runs):
        p.error('--runs lists a run twice')
    a.splits = [s for s in SPLITS if s in set(a.splits)]
    return a


def environment(device, threads):
    cuda = device.type == 'cuda'
    return {'device': str(device),
            'device_name': torch.cuda.get_device_name(device) if cuda else (platform.processor() or 'cpu'),
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'numpy': np.__version__,
            'python': platform.python_version(), 'threads': int(threads),
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'cuda_matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
            'cuda_matmul_fp32_precision': getattr(torch.backends.cuda.matmul, 'fp32_precision', None)}


def load_config(run_dir, run, created):
    """config.json of a finished B run trained on the dataset build `created`; resolved hparams."""
    path = os.path.join(run_dir, 'config.json')
    with open(path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f'{run}: config.json is not a JSON object')
    m = EV.RUN_RE.match(run)
    if not m:
        raise ValueError(f'{run}: the directory name is not <model>_<config_id>_s<seed>')
    if cfg.get('model') != MODEL or m.group(1) != MODEL:
        raise ValueError(f'{run}: model {cfg.get("model")!r} (directory {m.group(1)!r}); this script '
                         'handles model B only (HardPINN.wrench)')
    if cfg.get('run_name') != run:
        raise ValueError(f'{run}: config.json run_name {cfg.get("run_name")!r}')
    if str(cfg.get('config_id')) != m.group(2) or int(cfg.get('seed', -1)) != int(m.group(3)):
        raise ValueError(f'{run}: config.json config_id {cfg.get("config_id")!r} / seed '
                         f'{cfg.get("seed")!r} disagree with the directory name')
    if not os.path.exists(os.path.join(run_dir, 'done.txt')):
        raise ValueError(f'{run}: no done.txt (unfinished run)')
    stamp = cfg.get('dataset_created')
    if stamp is None or str(stamp) != str(created):
        raise ValueError(f'{run}: config.json dataset_created {stamp!r}, the dataset was created {created!r}')
    hp = M.resolve_hparams(MODEL, cfg.get('hparams') or {})
    return cfg, hp, path


def load_model(path, hp, in_dim, device):
    """models.build_model('B', hp, in_dim) with the state_dict of model.pt, in eval mode."""
    model = M.build_model(MODEL, hp, in_dim=in_dim).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f'{path}: not a state_dict of tensors')
    for k, v in state.items():
        if v.dtype != torch.float32:
            raise ValueError(f'{path}: {k} has dtype {v.dtype}, expected float32')
        if not bool(torch.isfinite(v).all()):
            raise ValueError(f'{path}: {k} has non-finite values')
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def gather_split(ds, rows, device, mean_t, std_t, check_numpy):
    """DeviceData with X (standardised as CamargoDataset.to_device does), tau0n and Bg of the rows,
    in the given order; the largest numpy-against-torch difference of the standardised inputs when
    check_numpy, else None."""
    n = int(rows.size)
    dd = DL.DeviceData(device)
    dd.X = torch.empty((n, ds.n_features), dtype=torch.float32, device=device)
    dd.tau0n = torch.empty((n, DL.N_TARGETS), dtype=torch.float32, device=device)
    dd.Bg = torch.empty((n, DL.N_TARGETS, DL.N_WRENCH), dtype=torch.float32, device=device)
    bad_x = bad_t = bad_b = 0
    norm_diff = 0.0 if check_numpy else None
    for a in range(0, n, HOST_CHUNK):
        r = rows[a:a + HOST_CHUNK]
        xr = np.array(ds.X[r], dtype=np.float32)
        xc = (torch.from_numpy(xr).to(device) - mean_t) / std_t        # CamargoDataset.to_device
        bad_x += int((~torch.isfinite(xc).all(dim=1)).sum())
        dd.X[a:a + r.size] = xc
        if check_numpy:
            dn = np.abs(ds.normalise(xr).astype(np.float64) - xc.cpu().numpy().astype(np.float64))
            norm_diff = max(norm_diff, float(np.nanmax(dn)) if dn.size else 0.0)
        t0 = torch.from_numpy(np.array(ds.tau0n[r], dtype=np.float32)).to(device)
        bg = torch.from_numpy(np.array(ds.Bg[r], dtype=np.float32)).to(device)
        bad_t += int((~torch.isfinite(t0).all(dim=1)).sum())
        bad_b += int((~torch.isfinite(bg.reshape(r.size, -1)).all(dim=1)).sum())
        dd.tau0n[a:a + r.size] = t0
        dd.Bg[a:a + r.size] = bg
    if bad_x or bad_t or bad_b:
        raise ValueError(f'{bad_x} rows with non-finite standardised inputs, {bad_t} with non-finite '
                         f'tau0n, {bad_b} with non-finite Bg among the selected rows (train.py refuses them)')
    return dd, norm_diff


def forward(model, dd, n, batch, device, want_head_diff):
    """y through train.predict_rows and w_hat = model.wrench(x) on the same batches; whether y equals
    model.head(tau0n, Bg, w_hat) of every batch bit for bit; the largest such difference if asked."""
    rows_t = torch.arange(n, dtype=torch.int64, device=device)
    y_t = T.predict_rows(model, dd, rows_t, batch)
    w_t = torch.empty((n, DL.N_WRENCH), dtype=torch.float32, device=device)
    bitwise = True
    head_diff = 0.0 if want_head_diff else None
    with torch.no_grad():
        for a in range(0, n, batch):
            r = rows_t[a:a + batch]
            x, t0, bg = T.make_batch(model, dd, r)
            w = model.wrench(x)
            w_t[a:a + r.shape[0]] = w
            yh = model.head(t0, bg, w)
            yb = y_t[a:a + r.shape[0]]
            if not torch.equal(yh, yb):
                bitwise = False
            if want_head_diff:
                head_diff = max(head_diff, float((yh.double() - yb.double()).abs().max()))
    if device.type == 'cuda':
        torch.cuda.synchronize()
    y = y_t.cpu().numpy().astype(np.float32)        # as train.py stores its predictions
    w_hat = w_t.cpu().numpy().astype(np.float32)
    del y_t, w_t
    return y, w_hat, bitwise, head_diff


def f64_from_wrench(ds, rows, w_hat, pred):
    """max and mean |tau0n + Bg w_hat - pred| with float64 arithmetic over the n x 3 entries."""
    mx, total = 0.0, 0.0
    for a in range(0, rows.size, HOST_CHUNK):
        r = rows[a:a + HOST_CHUNK]
        y64 = (np.asarray(ds.tau0n[r], dtype=np.float64)
               + np.einsum('nij,nj->ni', np.asarray(ds.Bg[r], dtype=np.float64),
                           w_hat[a:a + r.size].astype(np.float64)))
        d = np.abs(y64 - pred[a:a + r.size].astype(np.float64))
        mx = max(mx, float(d.max()))
        total += float(d.sum())
    return mx, total / (rows.size * DL.N_TARGETS)


def infer_split(sp, run, run_dir, out_dir, model, ds, want_rows, device, mean_t, std_t, batch, log):
    t_start, started = time.time(), utc_now()
    idx_path = os.path.join(run_dir, f'idx_{sp}.npy')
    pred_path = os.path.join(run_dir, f'pred_{sp}.npy')
    idx = np.load(idx_path, allow_pickle=False)
    if idx.ndim != 1 or idx.dtype != np.int32 or idx.size == 0:
        raise ValueError(f'{run}: idx_{sp}.npy has shape {idx.shape} dtype {idx.dtype}')
    n = int(idx.size)
    if n > 1 and not bool((np.diff(idx) > 0).all()):
        raise ValueError(f'{run}: idx_{sp}.npy is not strictly increasing')
    if not np.array_equal(idx, want_rows):
        raise ValueError(f'{run}: idx_{sp}.npy ({n} rows) differs from the {want_rows.size} usable '
                         f'{sp} rows of the dataset')
    pred = np.load(pred_path, allow_pickle=False)
    if pred.shape != (n, DL.N_TARGETS) or pred.dtype != np.float32:
        raise ValueError(f'{run}: pred_{sp}.npy has shape {pred.shape} dtype {pred.dtype}, '
                         f'expected ({n}, 3) float32')
    n_bad = int((~np.isfinite(pred)).any(axis=1).sum())
    if n_bad:
        raise ValueError(f'{run}: pred_{sp}.npy has {n_bad} rows with non-finite values')
    rows = idx.astype(np.int64)
    is_val = sp == VAL

    t0 = time.time()
    dd, norm_diff = gather_split(ds, rows, device, mean_t, std_t, check_numpy=is_val)
    gather_s = time.time() - t0
    t0 = time.time()
    y, w_hat, bitwise, head_diff = forward(model, dd, n, batch, device, want_head_diff=is_val)
    forward_s = time.time() - t0
    del dd
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if not (np.isfinite(y).all() and np.isfinite(w_hat).all()):
        raise ValueError(f'{run}: non-finite recomputed values on {sp}')

    d = np.abs(y.astype(np.float64) - pred.astype(np.float64))
    max_d, mean_d = float(d.max()), float(d.mean())
    del d
    max64, mean64 = f64_from_wrench(ds, rows, w_hat, pred)
    reproduced = bool(max_d < TOL and max64 < TOL)

    w_path = os.path.join(out_dir, f'wrench_{sp}.npy')
    T.write_npy(w_path, w_hat)
    i_path = os.path.join(out_dir, f'idx_{sp}.npy')
    tmp = T._tmp(i_path)
    shutil.copyfile(idx_path, tmp)
    os.replace(tmp, i_path)
    md5_src, md5_copy = digest(idx_path), digest(i_path)
    if md5_src != md5_copy:
        raise RuntimeError(f'{run}: the copy of idx_{sp}.npy differs from its source')
    w_back = np.load(w_path, allow_pickle=False)
    if w_back.shape != (n, DL.N_WRENCH) or w_back.dtype != np.float32 or not np.array_equal(w_back, w_hat):
        raise RuntimeError(f'{run}: wrench_{sp}.npy does not read back as written')
    if not np.array_equal(np.load(i_path, allow_pickle=False), idx):
        raise RuntimeError(f'{run}: idx_{sp}.npy copy does not read back as its source')

    res = {'n': n, 'max_abs_diff': max_d, 'mean_abs_diff': mean_d,
           'max_abs_diff_f64_from_saved_wrench': max64, 'mean_abs_diff_f64_from_saved_wrench': mean64,
           'tolerance': TOL, 'reproduced': reproduced,
           'predict_equals_head_of_saved_wrench_bitwise': bool(bitwise),
           'idx_equals_usable_rows': True,
           'device': str(device),
           'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else (platform.processor() or 'cpu'),
           'torch': torch.__version__, 'batch': int(batch),
           'started_utc': started, 'finished_utc': utc_now(),
           'seconds': time.time() - t_start, 'seconds_gather': gather_s, 'seconds_forward': forward_s,
           'files': {'idx_source': {'path': idx_path, 'md5': md5_src},
                     'idx_copy': {'path': os.path.basename(i_path), 'md5': md5_copy},
                     'pred_source': {'path': pred_path, 'md5': digest(pred_path)},
                     'wrench': {'path': os.path.basename(w_path), 'md5': digest(w_path),
                                'shape': [n, DL.N_WRENCH], 'dtype': 'float32'}}}
    verdict = ('reproduced (both maxima < 1e-4)' if reproduced
               else 'NOT REPRODUCED (a maximum is >= 1e-4 N m/kg; see repro.json)')
    log(f'  {sp}: {n} rows; recomputed against stored pred_{sp}.npy: max abs diff {max_d:.3e}, '
        f'mean abs diff {mean_d:.3e} N m/kg; float64 from the saved wrench: max {max64:.3e}, '
        f'mean {mean64:.3e}; {verdict}')
    if is_val:
        yv = np.asarray(ds.Y[rows], dtype=np.float64)
        rmse_new = float(np.sqrt(np.mean((y.astype(np.float64) - yv) ** 2)))
        rmse_old = float(np.sqrt(np.mean((pred.astype(np.float64) - yv) ** 2)))
        del yv
        res['validation_only'] = {'pooled_rmse_recomputed': rmse_new, 'pooled_rmse_stored': rmse_old,
                                  'standardised_inputs_numpy_vs_torch_max_abs_diff': norm_diff,
                                  'predict_vs_head_of_wrench_max_abs_diff': head_diff}
        log(f'  {sp} (validation only): pooled RMSE recomputed {rmse_new:.6f}, stored {rmse_old:.6f} '
            f'N m/kg; standardised inputs numpy vs torch max abs diff {norm_diff:.1e}; predict() vs '
            f'tau0n + Bg w_hat bit for bit {bitwise} (max abs diff {head_diff:.1e}); '
            f'{gather_s:.1f} s gather, {forward_s:.2f} s forward')
    return res


def infer_run(run, args, results, out_root, ds, usable, device, mean_t, std_t, env, code, head):
    t_start, started = time.time(), utc_now()
    log = Logger(head.lines)
    run_dir = os.path.join(results, run)
    cfg, hp, cfg_path = load_config(run_dir, run, ds.meta.get('created'))
    pt_path = os.path.join(run_dir, 'model.pt')
    model = load_model(pt_path, hp, ds.n_features, device)
    train_eval_batch = int(hp.get('eval_batch', T.DEFAULT_EVAL_BATCH.get(MODEL, T.MLP_EVAL_BATCH)))
    log(f'run {run}: config {cfg.get("config_id")} seed {cfg.get("seed")}, dataset_created '
        f'{cfg.get("dataset_created")} (equal to the dataset stamp); {M.describe(model)}; batch '
        f'{args.batch} (training evaluation batch {train_eval_batch})')
    if args.batch != train_eval_batch:
        log('  note: --batch differs from the evaluation batch of training, so the matrix products '
            'run over other row groups (float rounding only)')
    out_dir = os.path.join(out_root, run)
    os.makedirs(out_dir, exist_ok=True)
    splits_out = {}
    for sp in args.splits:
        splits_out[sp] = infer_split(sp, run, run_dir, out_dir, model, ds, usable[sp], device,
                                     mean_t, std_t, args.batch, log)
    run_ok = all(v['reproduced'] for v in splits_out.values())
    rec = {'script': 'infer_a10.py', 'spec': SPEC, 'run': run, 'run_dir': run_dir,
           'model': MODEL, 'config_id': cfg.get('config_id'), 'seed': cfg.get('seed'),
           'hparams': hp, 'n_params': M.count_params(model), 'max_frames': cfg.get('max_frames'),
           'fingerprint': cfg.get('fingerprint'), 'trained_on': cfg.get('resolved', {}).get('device_name'),
           'trained_with': cfg.get('versions'),
           'dataset': ds.root, 'dataset_created': ds.meta.get('created'),
           'config_dataset_created': cfg.get('dataset_created'),
           'expected_created': args.expected_created, 'n_inputs': ds.n_features,
           'wrench_frame': (ds.meta.get('wrench_frame') or {}).get('frame'),
           'batch': int(args.batch), 'training_eval_batch': train_eval_batch,
           'tolerance': TOL, 'reproduced': run_ok, 'splits_processed': list(args.splits),
           'definitions': DEFINITIONS, 'environment': env,
           'run_files': {'config.json': {'path': cfg_path, 'md5': digest(cfg_path)},
                         'model.pt': {'path': pt_path, 'md5': digest(pt_path),
                                      'sha256': digest(pt_path, 'sha256')}},
           'code': code, 'started_utc': started, 'finished_utc': utc_now(),
           'seconds': time.time() - t_start, 'peak_rss_mb': peak_rss_mb(),
           'peak_gpu_mb': (torch.cuda.max_memory_allocated(device) / 2 ** 20
                           if device.type == 'cuda' else None),
           'splits': splits_out}
    text = json.dumps(T.clean_json(rec), indent=2) + '\n'
    EV.check_wording(text)
    T.write_text(os.path.join(out_dir, 'repro.json'), text)
    log(f'run {run}: {"reproduced on " + ", ".join(args.splits) if run_ok else "NOT REPRODUCED on at least one split"}; '
        f'{rec["seconds"]:.1f} s; peak host RSS {rec["peak_rss_mb"]:.0f} MB'
        + (f', peak GPU memory {rec["peak_gpu_mb"]:.0f} MB' if rec['peak_gpu_mb'] is not None else '')
        + f'; outputs in {out_dir}')
    T.write_text(os.path.join(out_dir, 'log.txt'), '\n'.join(log.lines) + '\n')
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return run_ok


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    results, dataset = os.path.abspath(args.results), os.path.abspath(args.dataset)
    out_root = os.path.abspath(args.out)
    for run in args.runs:
        if not os.path.isdir(os.path.join(results, run)):
            raise FileNotFoundError(f'{os.path.join(results, run)}: no such run directory')
        if os.path.exists(os.path.join(out_root, run, 'repro.json')) and not args.overwrite:
            print(f'{os.path.join(out_root, run, "repro.json")} exists: give --overwrite to replace the '
                  f'outputs of {run}', file=sys.stderr)
            return EXIT_EXISTS
    device = T.pick_device(args.device)
    threads = args.threads or (2 if device.type == 'cuda' else 4)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    env = environment(device, threads)
    head = Logger()
    head(f'infer_a10.py ({SPEC}), {utc_now()}')
    head(f'device {device} ({env["device_name"]}); torch {env["torch"]} (CUDA {env["torch_cuda"]}), numpy '
         f'{env["numpy"]}, python {env["python"]}; {threads} CPU threads; float32 matmul precision '
         f'{env["float32_matmul_precision"]}, TF32 {env["cuda_matmul_allow_tf32"]}')
    t0 = time.time()
    ds = DL.load_dataset(dataset, mmap=True)
    created = ds.meta.get('created')
    if created != args.expected_created:
        raise ValueError(f'{dataset}: meta.json created {created!r}, expected {args.expected_created!r}')
    n_meta = (ds.meta.get('input_set') or {}).get('n_features')
    if ds.n_features != N_INPUTS or (n_meta is not None and int(n_meta) != N_INPUTS):
        raise ValueError(f'{dataset}: {ds.n_features} inputs (meta.input_set {n_meta}), expected {N_INPUTS}')
    usable = {s: ds.indices(s) for s in args.splits}
    head(f'dataset {dataset}: created {created}, {ds.n_frames} frames, {ds.n_features} inputs, wrench '
         f'frame {(ds.meta.get("wrench_frame") or {}).get("frame")}; usable rows '
         + ', '.join(f'{s} {usable[s].size}' for s in args.splits) + f' ({time.time() - t0:.1f} s)')
    code = code_provenance()
    mean_t = torch.from_numpy(ds.norm_mean.copy()).to(device)
    std_t = torch.from_numpy(ds.norm_std.copy()).to(device)
    all_ok = True
    for run in args.runs:
        all_ok = infer_run(run, args, results, out_root, ds, usable, device, mean_t, std_t, env,
                           code, head) and all_ok
    head(f'total {time.time() - t_start:.1f} s; '
         + ('every processed split of every run reproduces' if all_ok
            else 'REPRODUCTION FAILED for at least one split (see repro.json); exit status 3'))
    return 0 if all_ok else EXIT_NOT_REPRODUCED


if __name__ == '__main__':
    sys.exit(main())
