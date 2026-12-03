#!/usr/bin/env python3
"""k1a_check.py - the K1a pass rule of the matched experiment on fetched runs (PRE_SPEC.md section 12 "K1a benchmark",
13 step 3).  Validation side only.

    python3 -I -B scripts/k1a_check.py --runs runs/k1a [--children data/folds] [--rows 4096]
        [--out results/eval_files/k1a_check.json] [--overwrite]

Rule (section 12): finite losses in every K1a run, and a local CPU forward of the fetched GB and B model.pt
(torch.load(weights_only=True)) reproduces their pred_val.npy to <= 1e-3 N m/kg on 4,096 validation rows.  The two GB
runs' pred_val.npy are compared bitwise and the result is reported (X7; informative, not part of the pass).

What is read: per run done.txt, config.json, curve.csv (train_loss, val_rmse), metrics.json (stop_reason, checks_run,
selection_metric, train_seconds, total_seconds), model.pt, idx_val.npy and pred_val.npy; the run's child
(<children>/<basename of config.json dataset>, i.e. the fetched LUMI path is mapped to the local child) for the
validation rows' inputs.  No test file is opened.  The forward: models_matched.build_model_matched with config.json's
model and hparams, the run's recorded tcn_conv_impl (must be gemm), MatchedDataset.to_device('cpu', ...) and train_matched.predict_rows_m (the
trainer's own prediction path; GB through the GB tile path) on the first --rows validation rows (row order of
idx_val).  Printed and written numbers are validation numbers, maximum absolute deviations and counts only.
Exit code 0 if the K1a rule passes.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
os.environ.setdefault('CAMARGO_TCN_CONV', 'gemm')

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402
MC.add_import_paths()

TOL = 1e-3
FORWARD_ARMS = ('B', 'GB', 'GBdup')


def finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def read_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [(r.get('train_loss'), r.get('val_rmse')) for r in rows]


def forward_check(run_dir, cfg, children, n_rows):
    """Max abs deviation of a CPU forward of model.pt from pred_val.npy on the first n_rows validation rows."""
    import torch
    import data_loading_matched as DLM
    import models_matched as MM
    import train_matched as TM
    child = os.path.join(children, os.path.basename(os.path.normpath(cfg['dataset'])))
    ds = DLM.load_dataset(child)
    if ds.meta.get('child_digest') != cfg.get('child_digest'):
        raise ValueError('%s: child_digest of %s differs from config.json' % (os.path.basename(run_dir), child))
    idx = np.load(os.path.join(run_dir, 'idx_val.npy'), allow_pickle=False).astype(np.int64)
    pred = np.load(os.path.join(run_dir, 'pred_val.npy'), allow_pickle=False)
    if pred.shape != (idx.size, 3):
        raise ValueError('%s: pred_val %s vs idx_val %s' % (os.path.basename(run_dir), pred.shape, idx.shape))
    if not np.array_equal(idx, ds.indices('val').astype(np.int64)):
        raise ValueError('%s: idx_val.npy differs from the child\'s validation rows' % os.path.basename(run_dir))
    k = min(int(n_rows), idx.size)
    name = cfg['model']
    hp = cfg['hparams']
    extra = MM.extra_of(name, hp)
    physics = name in MM.PHYSICS_MODELS
    windowed = name in MM.TCN_MODELS
    fields = ('X', 'Y') + (('tau0n', 'Bg') if physics else ())
    dd = ds.to_device('cpu', fields=fields, extra=extra, windows=windowed)
    model = MM.build_model_matched(name, hp, in_dim=int(dd.X.shape[1]))
    state = torch.load(os.path.join(run_dir, 'model.pt'), map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    if windowed:
        # the run's recorded convolution implementation (gemm in every run of this experiment), not the local env
        if cfg.get('tcn_conv_impl') != 'gemm':
            raise ValueError('%s: config.json tcn_conv_impl %r (gemm required)' % (os.path.basename(run_dir),
                                                                                 cfg.get('tcn_conv_impl')))
        model.conv_impl = cfg['tcn_conv_impl']
    model.eval()
    eb = int(hp.get('eval_batch', TM.DEFAULT_EVAL_BATCH.get(name, TM.MLP_EVAL_BATCH)))
    with torch.no_grad():
        out = TM.predict_rows_m(model, dd, dd.rows(idx[:k]), eb).cpu().numpy()
    return float(np.max(np.abs(out.astype(np.float64) - pred[:k].astype(np.float64)))), k


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', default=os.path.join(MC.BASE, 'runs', 'k1a'))
    ap.add_argument('--children', default=os.path.join(MC.BASE, 'data', 'folds'))
    ap.add_argument('--rows', type=int, default=4096)
    ap.add_argument('--arms', default=','.join(MC.K1A_ARMS), help='K1a arms expected (default all)')
    ap.add_argument('--names', default=None, help='comma list of run directory names instead of the K1a names '
                                                  '(tests on other trees, e.g. the smoke runs)')
    ap.add_argument('--dup', default=None, help='NAME1,NAME2: the two runs whose pred_val are compared bitwise '
                                                '(default the K1a GB and GBdup runs)')
    ap.add_argument('--out', default=None, help='default results/eval_files/k1a_check.json')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    runs = os.path.abspath(a.runs)
    out = a.out or os.path.join(MC.BASE, 'results', 'eval_files', 'k1a_check.json')
    if os.path.exists(out) and not a.overwrite:
        raise SystemExit('%s exists (use --overwrite)' % out)
    if a.names:
        names = a.names.split(',')
    else:
        names = [MC.run_name_k1a(arm) for arm in a.arms.split(',')]
    res = {'runs': {}, 'tolerance': TOL, 'rows': a.rows, 'runs_root': runs}
    ok_all = True
    lines = []
    for n in names:
        d = os.path.join(runs, n)
        e = {'name': n}
        if not os.path.exists(os.path.join(d, 'done.txt')):
            e.update(status='missing', pass_=False)
            res['runs'][n] = e
            ok_all = False
            lines.append('FAIL %s: no done.txt' % n)
            continue
        with open(os.path.join(d, 'config.json')) as f:
            cfg = json.load(f)
        with open(os.path.join(d, 'metrics.json')) as f:
            m = json.load(f)
        curve = read_curve(os.path.join(d, 'curve.csv'))
        fin = bool(curve) and all(finite(t) and finite(v) for t, v in curve) and finite(m.get('selection_metric'))
        e.update(arm=cfg.get('arm'), model=cfg.get('model'), checks=len(curve), stop_reason=m.get('stop_reason'),
                 finite_losses=fin, selection_metric=m.get('selection_metric'), train_seconds=m.get('train_seconds'),
                 total_seconds=m.get('total_seconds'),
                 s_per_check=(m['train_seconds'] / len(curve) if curve and finite(m.get('train_seconds')) else None))
        ok = fin
        lines.append('%s %s: %d checks, finite losses %s, stop %s, val %s' % ('PASS' if fin else 'FAIL', n, len(curve), fin,
                                                                          m.get('stop_reason'), m.get('selection_metric')))
        arm = cfg.get('arm')
        if arm in FORWARD_ARMS:
            dev, k = forward_check(d, cfg, a.children, a.rows)
            fok = dev <= TOL
            e.update(forward_max_abs_dev=dev, forward_rows=k, forward_pass=fok)
            ok &= fok
            lines.append('%s %s: CPU forward of model.pt vs pred_val.npy on %d validation rows, max |dev| %.3g (tol %g)'
                         % ('PASS' if fok else 'FAIL', n, k, dev, TOL))
        e['pass'] = bool(ok)
        ok_all &= ok
        res['runs'][n] = e
    dup = a.dup.split(',') if a.dup else ([MC.run_name_k1a('GB'), MC.run_name_k1a('GBdup')] if not a.names else None)
    if dup and all(os.path.exists(os.path.join(runs, x, 'pred_val.npy')) for x in dup):
        p1 = np.load(os.path.join(runs, dup[0], 'pred_val.npy'), allow_pickle=False)
        p2 = np.load(os.path.join(runs, dup[1], 'pred_val.npy'), allow_pickle=False)
        same = p1.shape == p2.shape and bool(np.array_equal(p1, p2))
        dev = float(np.max(np.abs(p1.astype(np.float64) - p2.astype(np.float64)))) if p1.shape == p2.shape else None
        res['gb_duplicate'] = {'runs': dup, 'bitwise_equal': same, 'max_abs_dev': dev}
        lines.append('INFO GB duplicate pred_val bitwise equal: %s (max |dev| %s) (X7, informative)' % (same, dev))
    res['pass'] = bool(ok_all)
    res['created_utc'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    MC.write_json_atomic(out, res, overwrite=a.overwrite)
    for ln in lines:
        print(ln)
    print('K1a %s; wrote %s' % ('PASS' if ok_all else 'FAIL', out))
    return 0 if ok_all else 1


if __name__ == '__main__':
    sys.exit(main())
