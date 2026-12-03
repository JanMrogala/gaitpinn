#!/usr/bin/env python3
"""s3_latency_dim.py - inference latency (PLAN S3) of the selected configs of the Dimitrov experiment.

PRE_SPEC (Secondary outcomes, S3): inference latency measured locally, one CPU thread, batch 1 and 1024,
20 warm-up + 200 timed calls, for the selected configs.

Torch arms (A, B, C, D, G): the fetched model.pt (best state_dict, torch.load weights_only=True) of the
selected config at --seed is loaded into models.build_model; one call = model.predict(x, tau0n, Bg) on
real standardised inputs (the first `batch` validation rows of the dataset; G: their 201-frame windows,
edge-replicated inside the own trial as in training).  B's call includes the physics layer (tau0n + Bg w).
Kernel-ridge arms (E, H): refitted locally with the selected hparams and seed on the training split
(train_sklearn.KernelRidgeRBF, numpy backend, the same subsample rule: all training rows when n_sub exceeds
them); one call = predict (kernel row against the fitted rows; H: plus tau0n + Bg w_hat).
Gradient boosting (F): refitted locally per joint with the selected hparams and seed, max_iter = the
fetched run's best iteration per joint (metrics.json hgb.best_iter when present, else the config's
max_iter); one call = the three est.predict calls.
Timing: time.perf_counter_ns around each call; median, p5, p95 and mean microseconds per call and per frame
over the timed calls; torch.set_num_threads(1) and OMP/MKL/OPENBLAS threads 1 (set before numpy is imported).
Output: <out>.json (per model) and <out>.md (one table).  Latency only; no accuracy number is computed.

Usage
  python3 -I -B s3_latency_dim.py --results dimitrov_data/lumi_results --dataset dimitrov_data/dataset_final
      --selection <eval>/selection.json --out dimitrov/results/s3_latency [--seed 0] [--models A,B,C,D,E,F,G,H]
      [--batches 1,1024] [--n-warm 20] [--n-timed 200] [--scratch DIR]
"""
import sys, os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import data_loading as DL  # noqa: E402
import make_configs as MC  # noqa: E402

ARMS = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H')
TORCH_ARMS = ('A', 'B', 'C', 'D', 'G')
KRR_ARMS = ('E', 'H')


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def timed(fn, n_warm, n_timed):
    for _ in range(n_warm):
        fn()
    t = np.empty(n_timed)
    for i in range(n_timed):
        a = time.perf_counter_ns()
        fn()
        t[i] = time.perf_counter_ns() - a
    us = t / 1e3
    return {'median_us': float(np.median(us)), 'p5_us': float(np.percentile(us, 5)), 'p95_us': float(np.percentile(us, 95)),
            'mean_us': float(us.mean()), 'min_us': float(us.min()), 'n_warm': n_warm, 'n_timed': n_timed}


def find_run(results, model, config_id, seed):
    name = '%s_%s_s%d' % (model, config_id, seed)
    path = os.path.join(results, name)
    if not os.path.isdir(path):
        raise FileNotFoundError('run directory %s not found' % path)
    with open(os.path.join(path, 'config.json')) as f:
        cfg = json.load(f)
    if cfg.get('model') != model or cfg.get('config_id') != config_id or int(cfg.get('seed', -1)) != seed:
        raise ValueError('%s: config.json does not match %s/%s/s%d' % (path, model, config_id, seed))
    metrics = None
    mp = os.path.join(path, 'metrics.json')
    if os.path.exists(mp):
        with open(mp) as f:
            metrics = json.load(f)
    return name, path, cfg, metrics


def torch_arm(model, cfg, run_dir, ds, rows_by_batch, n_warm, n_timed):
    import torch
    import models as M
    torch.set_num_threads(1)
    hp = cfg['hparams']
    in_dim = M.input_dim(model, ds.n_features)
    net = M.build_model(model, hp, in_dim)
    state = torch.load(os.path.join(run_dir, 'model.pt'), map_location='cpu', weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()
    if model == 'G':
        impl = cfg.get('tcn_conv_impl') or os.environ.get('CAMARGO_TCN_CONV') or 'conv'
        net.conv_impl = impl
    out = {'n_params': int(M.count_params(net)), 'in_dim': int(in_dim), 'batches': {}}
    for batch, rows in rows_by_batch.items():
        if model == 'G':
            lo, hi = net.window_offsets
            if lo != -hi:
                raise ValueError('asymmetric window offsets %r' % ((lo, hi),))
            wrows, _ = ds.window_rows(rows, hi)
            x = ds.features(wrows.reshape(-1)).reshape(len(rows), 2 * hi + 1, -1)
            x = torch.from_numpy(np.ascontiguousarray(np.transpose(x, (0, 2, 1))))   # (B, C, L)
        else:
            x = torch.from_numpy(ds.model_inputs(rows, extra=(model == 'D')).astype(np.float32))
        t0 = torch.from_numpy(np.asarray(ds.tau0n[rows], dtype=np.float32)) if net.needs_physics else None
        bg = torch.from_numpy(np.asarray(ds.Bg[rows], dtype=np.float32)) if net.needs_physics else None
        with torch.no_grad():
            y = net.predict(x, t0, bg)
            if tuple(y.shape) != (len(rows), DL.N_TARGETS):
                raise ValueError('prediction shape %r' % (tuple(y.shape),))
            res = timed(lambda: net.predict(x, t0, bg), n_warm, n_timed)
        res['per_frame_median_us'] = res['median_us'] / len(rows)
        res['input_shape'] = list(x.shape)
        out['batches'][str(batch)] = res
    out['threads'] = torch.get_num_threads()
    return out


def krr_arm(model, cfg, ds_dir, rows_by_batch, seed, n_warm, n_timed, scratch):
    import train_sklearn as TS
    hp = cfg['hparams']
    ds = TS.load_dataset(ds_dir)
    pool, _ = TS.row_sets(ds)
    n_fit = int(pool.size if hp.get('n_sub') is None else min(int(hp['n_sub']), pool.size))
    rows = TS.subsample(pool, n_fit, seed)
    xtr, nbad = TS.features(ds, rows)
    gamma = float(hp['gamma_scale']) / xtr.shape[1]
    if model == 'E':
        ytr = np.asarray(ds['Y'][rows], dtype=np.float64)
    else:
        ytr = TS.load_rows(ds_dir, 'w_bw.npy', rows)
        ok = np.isfinite(ytr).all(axis=1)
        rows, xtr, ytr = rows[ok], xtr[ok], ytr[ok]
    krr = TS.KernelRidgeRBF(hp['alpha'], gamma, 'numpy', 'cpu')
    t0 = time.time()
    krr.fit(xtr, ytr, TS.lock_paths_for(scratch))
    fit_s = time.time() - t0
    out = {'n_fitted_rows': int(xtr.shape[0]), 'n_nonfinite_inputs': int(nbad), 'refit_seconds': fit_s, 'gamma': gamma,
           'alpha': float(hp['alpha']), 'backend': 'numpy', 'batches': {}}
    tau0n = np.load(os.path.join(ds_dir, 'tau0n.npy'), mmap_mode='r', allow_pickle=False)
    Bg = np.load(os.path.join(ds_dir, 'Bg.npy'), mmap_mode='r', allow_pickle=False)
    for batch, qrows in rows_by_batch.items():
        xq, _ = TS.features(ds, qrows)
        if model == 'E':
            fn = lambda: krr.predict(xq)  # noqa: E731
        else:
            t0n = np.asarray(tau0n[qrows], dtype=np.float64)
            bgq = np.asarray(Bg[qrows], dtype=np.float64)
            fn = lambda: t0n + np.einsum('nij,nj->ni', bgq, krr.predict(xq))  # noqa: E731
        y = fn()
        if y.shape != (len(qrows), DL.N_TARGETS):
            raise ValueError('prediction shape %r' % (y.shape,))
        res = timed(fn, n_warm, n_timed)
        res['per_frame_median_us'] = res['median_us'] / len(qrows)
        res['input_shape'] = list(xq.shape)
        out['batches'][str(batch)] = res
    return out


def hgb_arm(cfg, metrics, ds_dir, rows_by_batch, seed, n_warm, n_timed):
    import train_sklearn as TS
    from sklearn.ensemble import HistGradientBoostingRegressor
    hp = cfg['hparams']
    ds = TS.load_dataset(ds_dir)
    pool, _ = TS.row_sets(ds)
    xtr, nbad = TS.features(ds, pool)
    ytr = np.asarray(ds['Y'][pool], dtype=np.float64)
    best_iter = None
    if metrics and isinstance(metrics.get('hgb'), dict):
        bi = metrics['hgb'].get('best_iter')
        if isinstance(bi, dict):
            best_iter = [int(bi[t]) for t in DL.TARGET_NAMES if t in bi] or None
        elif isinstance(bi, list) and len(bi) == DL.N_TARGETS:
            best_iter = [int(b) for b in bi]
    iters = best_iter or [int(hp['max_iter'])] * DL.N_TARGETS
    ests = []
    t0 = time.time()
    for j in range(DL.N_TARGETS):
        est = HistGradientBoostingRegressor(loss='squared_error', max_iter=max(1, iters[j]), learning_rate=float(hp['learning_rate']),
                                            max_leaf_nodes=int(hp['max_leaf_nodes']), early_stopping=False, random_state=seed)
        est.fit(xtr, ytr[:, j])
        ests.append(est)
    out = {'n_fitted_rows': int(xtr.shape[0]), 'n_nonfinite_inputs': int(nbad), 'refit_seconds': time.time() - t0,
           'iterations_per_joint': iters, 'best_iter_source': 'metrics.json hgb.best_iter' if best_iter else 'config max_iter',
           'n_leaves': int(sum(TS.n_leaves_of(e) for e in ests)), 'batches': {}}
    for batch, qrows in rows_by_batch.items():
        xq, _ = TS.features(ds, qrows)
        fn = lambda: np.stack([e.predict(xq) for e in ests], axis=1)  # noqa: E731
        y = fn()
        if y.shape != (len(qrows), DL.N_TARGETS):
            raise ValueError('prediction shape %r' % (y.shape,))
        res = timed(fn, n_warm, n_timed)
        res['per_frame_median_us'] = res['median_us'] / len(qrows)
        res['input_shape'] = list(xq.shape)
        out['batches'][str(batch)] = res
    return out


def cpu_name():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.lower().startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--results', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', required=True, help='path without extension; writes .json and .md')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--models', default=','.join(ARMS))
    ap.add_argument('--batches', default='1,1024')
    ap.add_argument('--n-warm', type=int, default=20)
    ap.add_argument('--n-timed', type=int, default=200)
    ap.add_argument('--scratch', default=None, help='directory for the kernel-ridge lock files (default: a temp dir)')
    args = ap.parse_args(argv)

    import torch
    import sklearn
    torch.set_num_threads(1)
    models = [m for m in args.models.split(',') if m]
    for m in models:
        if m not in ARMS:
            raise SystemExit('model %r is not an arm' % m)
    batches = [int(b) for b in args.batches.split(',') if b]
    sel = MC.load_selection(args.selection)
    ds = DL.load_dataset(args.dataset)
    val_rows = ds.indices('val')
    if val_rows.size < max(batches):
        raise SystemExit('only %d validation rows for batch %d' % (val_rows.size, max(batches)))
    rows_by_batch = {b: np.sort(val_rows[:b]).astype(np.int64) for b in batches}
    scratch = args.scratch or tempfile.mkdtemp(prefix='s3_latency_')
    os.makedirs(scratch, exist_ok=True)
    report = {'created': now(), 'dataset': os.path.abspath(args.dataset), 'dataset_created': ds.meta.get('created'),
              'results': os.path.abspath(args.results), 'selection': os.path.abspath(args.selection), 'seed': args.seed,
              'batches': batches, 'n_warm': args.n_warm, 'n_timed': args.n_timed, 'input_rows': 'first validation rows (split 1, usable)',
              'environment': {'cpu': cpu_name(), 'python': platform.python_version(), 'torch': torch.__version__,
                              'sklearn': sklearn.__version__, 'numpy': np.__version__, 'torch_threads': torch.get_num_threads(),
                              'omp_threads': os.environ.get('OMP_NUM_THREADS')},
              'rule': 'PRE_SPEC S3: one CPU thread, batch 1 and 1024, 20 warm-up + 200 timed calls, selected configs',
              'models': {}, 'skipped': {}}
    for m in models:
        if m not in sel:
            report['skipped'][m] = 'no selection'
            print('%s: no selection, skipped' % m)
            continue
        try:
            name, run_dir, cfg, metrics = find_run(args.results, m, sel[m], args.seed)
        except (FileNotFoundError, ValueError) as e:
            report['skipped'][m] = str(e)
            print('%s: %s, skipped' % (m, e))
            continue
        print('%s: %s' % (m, name), flush=True)
        entry = {'run_name': name, 'config_id': sel[m], 'hparams': cfg['hparams']}
        if m in TORCH_ARMS:
            if m == 'G' and metrics and metrics.get('tcn_conv_impl'):
                cfg = dict(cfg, tcn_conv_impl=metrics['tcn_conv_impl'])
            entry.update(torch_arm(m, cfg, run_dir, ds, rows_by_batch, args.n_warm, args.n_timed))
            entry['method'] = 'fetched model.pt'
        elif m in KRR_ARMS:
            entry.update(krr_arm(m, cfg, ds.root, rows_by_batch, args.seed, args.n_warm, args.n_timed, scratch))
            entry['method'] = 'refitted locally (numpy backend)'
        else:
            entry.update(hgb_arm(cfg, metrics, ds.root, rows_by_batch, args.seed, args.n_warm, args.n_timed))
            entry['method'] = 'refitted locally'
        for b, r in entry['batches'].items():
            print('   batch %s: median %.1f us/call (%.3f us/frame), p95 %.1f us' % (b, r['median_us'], r['per_frame_median_us'], r['p95_us']))
        report['models'][m] = entry
    out_json = args.out + '.json'
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=1)
    lines = ['# S3 inference latency (Dimitrov 2023 experiment)', '',
             'Generated %s by s3_latency_dim.py. One CPU thread (%s), %d warm-up and %d timed calls per cell; inputs are the first '
             'validation rows. Torch arms use the fetched model.pt of seed %d; E and H are refitted locally with the selected '
             'hparams (numpy backend); F is refitted locally with the fetched best iteration per joint. Latency only.'
             % (report['created'], report['environment']['cpu'], args.n_warm, args.n_timed, args.seed), '',
             '| model | config | method | size | ' + ' | '.join('batch %d median us/call (us/frame); p95' % b for b in batches) + ' |',
             '|---|---|---|---|' + '---|' * len(batches)]
    for m, e in report['models'].items():
        size = ('%d params' % e['n_params'] if 'n_params' in e else
                '%d fitted rows' % e['n_fitted_rows'] if m in KRR_ARMS else '%d leaves' % e.get('n_leaves', 0))
        cells = []
        for b in batches:
            r = e['batches'][str(b)]
            cells.append('%.0f (%.2f); %.0f' % (r['median_us'], r['per_frame_median_us'], r['p95_us']))
        lines.append('| %s | %s | %s | %s | %s |' % (m, e['config_id'], e['method'], size, ' | '.join(cells)))
    if report['skipped']:
        lines += ['', 'Skipped: ' + '; '.join('%s (%s)' % kv for kv in report['skipped'].items())]
    with open(args.out + '.md', 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote %s and %s' % (out_json, args.out + '.md'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
