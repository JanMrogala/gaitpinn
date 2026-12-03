#!/usr/bin/env python3
"""select_matched.py - validation-only selection of the stage-1 grid, run status, K1b pilot rule and the K3, K4, K5,
K5b counts of the matched experiment (PRE_SPEC.md sections 6 "selection", "Run status", "Blind metrics"; 12 K1b,
K3, K4, K5, K5b; 13 steps 3-4; 16.9).

CLI
  select_matched.py --runs runs/stage1 --folds data/folds.json --children data/folds
      --out results/eval_files/selection.json [--configs configs_matched] [--k1b-kill] [--allow-missing]
  select_matched.py ... --pilot [--out results/eval_files/selection_pilot.json]
  Without --pilot it runs once, after all 11 folds of stage 1 are fetched, and refuses to overwrite an existing
  selection.json (13 step 4; there is no --overwrite); it then records the file's sha256 and the UTC time in
  selection.json.sha256 (written once), which make_configs_matched.py and C9(b) check.  It refuses to write when a planned run has no done.txt
  (incomplete runs are resubmitted until complete, section 6), unless --allow-missing (recorded in the file).
  With --pilot (K1b, fold 0 only) it writes selection_pilot.json (never selection.json; --overwrite allowed there).
  --k1b-kill: GB was stopped at K1b; GB's folds 1-10 are 'not_run' (not missing).

What is read (blinding, section 6 "Blind metrics"): from each run dir only done.txt and these metrics.json keys:
selection_metric, best_check, checks_run, steps_to_best, rows_seen_at_best, n_params, train_seconds, stop_reason,
n_attempts; from each base child data/folds/f{ff} only the usable code-0 and code-1 rows of Y (training-mean
constant predictor, validation RMSE).  test_metrics.json, pred_* and idx_* are never opened.  Printed and written
numbers are validation numbers only.

Rules
  run status (section 6): 'missing' without done.txt; 'failed' if stop_reason == 'non_finite_training_loss' with
    best_check == 0, or selection_metric missing/non-finite, or selection_metric >= the fold's constant-predictor
    validation RMSE; otherwise 'usable' (flag 'non_finite_after_best' when non_finite_training_loss with
    best_check > 0).  Run flags also 'max_checks' and 'first_check' (best_check == 1).
  selection (section 6): per fold and arm the usable seed-0 run with the lowest selection_metric; ties -> fewer
    n_params, then grid order.  Arm status per fold: 'usable' (a selected config exists), 'failed' (all 4 failed),
    'missing' (no usable config and at least one run missing), 'not_run' (K1b kill).
  K3 (section 12): folds without a usable selected config per arm; an arm with >= 3 such folds is listed in k3_killed.
  K4: a fold whose selected G or GB selection_metric is above 1.5 x the median over the folds is flagged.
  K5: per arm, selected runs with stop_reason 'max_checks' (count, share, above_25pct); K5b: selected runs with
    best_check == 1 (count, share, folds, above_25pct).  Counted over the seed-0 selected runs (stage 2 is counted
    by the evaluator).
  K1b pilot rule (--pilot): GB stopped if any fold-0 GB run has a non-finite training loss or selection_metric, or
    GB's best fold-0 selection_metric > 2.0 x G's best: pilot_gb_rule {gb_best, g_best, ratio, nonfinite, pass}.

selection.json keys: version, created_utc, stage1_manifest_sha256 (sha256 of configs_matched/stage1/MANIFEST.sha256),
constant_predictor_val_rmse {fold: x}, folds {"00": {arm: {config_id, selection_metric, n_params, status, flags,
grid: [{config_id, selection_metric, status, best_check, checks_run, stop_reason}]}}}, k3, k3_killed, k4_flags,
k5_max_checks, k5b_first_check, pilot_gb_rule (--pilot), mode, k1b_kill, allow_missing, missing_runs, inputs.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

VERSION = 'matched-1'
ALLOWED_KEYS = ('selection_metric', 'best_check', 'checks_run', 'steps_to_best', 'rows_seen_at_best', 'n_params',
                'train_seconds', 'stop_reason', 'n_attempts')
K1B_RATIO = 2.0
K4_FACTOR = 1.5
K5_SHARE = 0.25
K3_KILL_FOLDS = 3
CHUNK = 1 << 20


def read_metrics_allowed(run_dir):
    """{key: value} of the section 6 keys of metrics.json (nothing else is kept), or None without done.txt."""
    if not os.path.exists(os.path.join(run_dir, 'done.txt')):
        return None
    with open(os.path.join(run_dir, 'metrics.json')) as f:
        m = json.load(f)
    return {k: m.get(k) for k in ALLOWED_KEYS}


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def run_status(m, const_rmse):
    """('usable'|'failed'|'missing', flags) of one run (section 6 run status)."""
    if m is None:
        return 'missing', []
    flags = []
    sr, bc, sel = m.get('stop_reason'), m.get('best_check'), m.get('selection_metric')
    if sr == 'max_checks':
        flags.append('max_checks')
    if bc == 1:
        flags.append('first_check')
    if sr == 'non_finite_training_loss':
        if not bc:
            return 'failed', flags + ['non_finite_no_finite_check']
        flags.append('non_finite_after_best')
    if not _finite(sel):
        return 'failed', flags + ['selection_metric_not_finite']
    if const_rmse is not None and float(sel) >= const_rmse:
        return 'failed', flags + ['not_below_constant_predictor']
    return 'usable', flags


def constant_predictor_rmse(child_dir):
    """Validation pooled RMSE of the training-mean constant predictor of a base child (code-0 mean, code-1 rows)."""
    fr = np.load(os.path.join(child_dir, 'frames.npz'), allow_pickle=False)
    split = np.asarray(fr['split'])
    valid = np.asarray(fr['valid']).astype(bool)
    Y = np.load(os.path.join(child_dir, 'Y.npy'), mmap_mode='r', allow_pickle=False)
    if Y.shape[0] != split.shape[0] or Y.ndim != 2:
        raise ValueError('%s: Y.npy %s does not match frames.npz (%d rows)' % (child_dir, Y.shape, split.shape[0]))

    def rows(code):
        r = np.flatnonzero((split == code) & valid)
        out = []
        for a in range(0, r.size, CHUNK):
            y = np.asarray(Y[r[a:a + CHUNK]], dtype=np.float64)
            keep = np.isfinite(y).all(axis=1)
            out.append(r[a:a + CHUNK][keep])
        return np.concatenate(out) if out else r[:0]
    tr, va = rows(0), rows(1)
    if tr.size == 0 or va.size == 0:
        raise ValueError('%s: no usable code-0 or code-1 rows' % child_dir)
    s = np.zeros(Y.shape[1])
    for a in range(0, tr.size, CHUNK):
        s += np.asarray(Y[tr[a:a + CHUNK]], dtype=np.float64).sum(axis=0)
    mu = s / tr.size
    sse = 0.0
    for a in range(0, va.size, CHUNK):
        d = np.asarray(Y[va[a:a + CHUNK]], dtype=np.float64) - mu
        sse += float((d * d).sum())
    return math.sqrt(sse / (va.size * Y.shape[1]))


def select_arm(entries):
    """Selected entry among usable grid entries: lowest selection_metric, then fewer n_params, then grid order."""
    usable = [(i, e) for i, e in enumerate(entries) if e['status'] == 'usable']
    if not usable:
        return None
    i, e = min(usable, key=lambda ie: (float(ie[1]['selection_metric']),
                                       ie[1]['n_params'] if ie[1]['n_params'] is not None else float('inf'), ie[0]))
    return e


def k_counts(folds_out, arms):
    k3, k5, k5b = {}, {}, {}
    for arm in arms:
        sel = [(f, d[arm]) for f, d in sorted(folds_out.items()) if arm in d]
        k3[arm] = [int(f) for f, a in sel if a['status'] == 'failed']      # 'missing' is never a K3 event
        chosen = [(f, a) for f, a in sel if a['status'] == 'usable']
        n = len(chosen)
        nmax = sum(1 for _, a in chosen if 'max_checks' in a['flags'])
        nfirst = [int(f) for f, a in chosen if 'first_check' in a['flags']]
        k5[arm] = {'n_selected': n, 'n_max_checks': nmax, 'share': nmax / n if n else None,
                   'above_25pct': bool(n and nmax / n > K5_SHARE)}
        k5b[arm] = {'n_selected': n, 'n_first_check': len(nfirst), 'share': len(nfirst) / n if n else None,
                    'folds': nfirst, 'above_25pct': bool(n and len(nfirst) / n > K5_SHARE)}
    return k3, k5, k5b


def k4_flags(folds_out):
    out = {}
    for arm in ('G', 'GB'):
        vals = {int(f): float(d[arm]['selection_metric']) for f, d in folds_out.items()
                if arm in d and d[arm]['status'] == 'usable'}
        if not vals:
            out[arm] = {'median': None, 'flagged_folds': []}
            continue
        med = float(np.median(list(vals.values())))
        out[arm] = {'median': med, 'flagged_folds': sorted(f for f, v in vals.items() if v > K4_FACTOR * med)}
    return out


def pilot_rule(folds_out, runs_meta):
    """K1b: GB vs G on fold 0 (validation)."""
    gb = [m for (f, arm), ms in runs_meta.items() if f == 0 and arm == 'GB' for m in ms]
    g = [m for (f, arm), ms in runs_meta.items() if f == 0 and arm == 'G' for m in ms]
    nonfinite = any(m is not None and (m.get('stop_reason') == 'non_finite_training_loss'
                                       or not _finite(m.get('selection_metric'))) for m in gb)
    gbv = [float(m['selection_metric']) for m in gb if m is not None and _finite(m.get('selection_metric'))]
    gv = [float(m['selection_metric']) for m in g if m is not None and _finite(m.get('selection_metric'))]
    gb_best = min(gbv) if gbv else None
    g_best = min(gv) if gv else None
    ratio = gb_best / g_best if (gb_best is not None and g_best) else None
    missing = any(m is None for m in gb + g) or len(gb) != 4 or len(g) != 4
    ok = (not nonfinite) and ratio is not None and ratio <= K1B_RATIO and not missing
    return {'gb_best': gb_best, 'g_best': g_best, 'ratio': ratio, 'nonfinite': bool(nonfinite),
            'complete': not missing, 'threshold': K1B_RATIO, 'pass': bool(ok)}


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(MC.BASE, p)


def record_path(sel_path):
    return sel_path + '.sha256'


def write_record(sel_path, overwrite=False):
    """Write <selection.json>.sha256: the sha256sum line of the file and the UTC time (13 step 4: 'its sha256 is
    recorded; it is never rewritten').  Refuses an existing record unless overwrite (synthetic tests only)."""
    rec = record_path(sel_path)
    text = '%s  %s\n# recorded %s by select_matched.py (13 step 4; selection.json is written once, never rewritten)\n' \
        % (MC.sha256_file(sel_path), os.path.basename(sel_path), now_utc())
    MC.write_text_atomic(rec, text, overwrite=overwrite)
    return rec


def read_record(sel_path):
    """The sha256 recorded in <selection.json>.sha256, or None if there is no record."""
    rec = record_path(sel_path)
    if not os.path.exists(rec):
        return None
    with open(rec) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                return line.split()[0]
    return None


def select(runs_root, children_root, folds, k1b_kill=False, const=None):
    """The selection dict body (without inputs/created) for the given folds."""
    folds_out, runs_meta, missing = {}, {}, []
    const = dict(const or {})
    for f in folds:
        if f not in const:
            const[f] = constant_predictor_rmse(os.path.join(children_root, MC.child_name(f)))
        fd = {}
        for arm in MC.ARMS_TUNED:
            if arm == 'GB' and k1b_kill and f != 0:
                fd[arm] = {'config_id': None, 'selection_metric': None, 'n_params': None, 'status': 'not_run',
                           'flags': ['k1b_kill'], 'grid': []}
                continue
            grid = []
            for cid, _ in MC.grid_of(arm):
                name = MC.run_name_main(f, arm, cid, 0)
                m = read_metrics_allowed(os.path.join(runs_root, name))
                runs_meta.setdefault((f, arm), []).append(m)
                st, fl = run_status(m, const[f])
                if st == 'missing':
                    missing.append(name)
                grid.append({'config_id': cid, 'run_name': name, 'status': st, 'flags': fl,
                             'selection_metric': (float(m['selection_metric']) if m and _finite(m['selection_metric'])
                                                  else None),
                             'n_params': m.get('n_params') if m else None,
                             'best_check': m.get('best_check') if m else None,
                             'checks_run': m.get('checks_run') if m else None,
                             'stop_reason': m.get('stop_reason') if m else None})
            sel = select_arm(grid)
            if sel is not None:
                status = 'usable'
            elif any(e['status'] == 'missing' for e in grid):
                status = 'missing'
            else:
                status = 'failed'
            fd[arm] = {'config_id': sel['config_id'] if sel else None,
                       'selection_metric': sel['selection_metric'] if sel else None,
                       'n_params': sel['n_params'] if sel else None, 'status': status,
                       'flags': list(sel['flags']) if sel else [], 'grid': grid}
        folds_out['%02d' % f] = fd
    k3, k5, k5b = k_counts(folds_out, MC.ARMS_TUNED)
    return {'constant_predictor_val_rmse': {'%02d' % f: const[f] for f in folds}, 'folds': folds_out, 'k3': k3,
            'k3_killed': sorted(a for a, fs in k3.items() if len(fs) >= K3_KILL_FOLDS), 'k4_flags': k4_flags(folds_out),
            'k5_max_checks': k5, 'k5b_first_check': k5b, 'missing_runs': missing}, runs_meta


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Validation-only stage-1 selection of the matched experiment (16.9).')
    ap.add_argument('--runs', default='runs/stage1')
    ap.add_argument('--folds', default='data/folds.json')
    ap.add_argument('--children', default='data/folds')
    ap.add_argument('--out', default=None, help='default results/eval_files/selection.json (selection_pilot.json '
                                                'with --pilot)')
    ap.add_argument('--configs', default='configs_matched')
    ap.add_argument('--pilot', action='store_true', help='K1b: fold 0 only, writes selection_pilot.json')
    ap.add_argument('--k1b-kill', action='store_true')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--overwrite', action='store_true', help='only with --pilot')
    a = ap.parse_args(argv)
    ev = os.path.join(MC.BASE, 'results', 'eval_files')
    out = resolve(a.out) if a.out else os.path.join(ev, 'selection_pilot.json' if a.pilot else 'selection.json')
    if not a.pilot:
        if os.path.basename(out) == 'selection_pilot.json':
            raise SystemExit('selection_pilot.json is written only with --pilot')
        if os.path.exists(out):
            raise SystemExit('%s exists: selection.json is written once (13 step 4)' % out)
        if os.path.exists(record_path(out)):
            raise SystemExit('%s exists: the selection record is written once (13 step 4)' % record_path(out))
        if a.overwrite:
            raise SystemExit('--overwrite is refused without --pilot (selection.json is written once)')
    elif os.path.basename(out) == 'selection.json':
        raise SystemExit('--pilot never writes selection.json (16.9)')
    elif os.path.exists(out) and not a.overwrite:
        raise SystemExit('%s exists (use --overwrite)' % out)
    folds_path = resolve(a.folds)
    with open(folds_path) as f:
        fj = json.load(f)
    if [int(x['fold']) for x in fj['folds']] != list(range(MC.N_FOLDS)):
        raise SystemExit('%s does not list folds 0..10' % folds_path)
    manifest = os.path.join(resolve(a.configs), 'stage1', 'MANIFEST.sha256')
    folds = [0] if a.pilot else list(range(MC.N_FOLDS))
    body, runs_meta = select(resolve(a.runs), resolve(a.children), folds, a.k1b_kill)
    if body['missing_runs'] and not a.allow_missing and not a.pilot:
        raise SystemExit('%d planned stage-1 runs have no done.txt (resubmit until complete, section 6): %s'
                         % (len(body['missing_runs']), ', '.join(body['missing_runs'][:10])))
    res = dict(body, version=VERSION, created_utc=now_utc(), mode='pilot' if a.pilot else 'final',
               k1b_kill=bool(a.k1b_kill), allow_missing=bool(a.allow_missing),
               stage1_manifest_sha256=MC.sha256_file(manifest) if os.path.exists(manifest) else None,
               inputs={'runs': resolve(a.runs), 'children': resolve(a.children), 'folds_json': folds_path,
                       'folds_json_sha256': MC.sha256_file(folds_path), 'configs_manifest': manifest,
                       'metrics_keys_read': list(ALLOWED_KEYS),
                       'script_sha256': MC.sha256_file(os.path.abspath(__file__))})
    if a.pilot:
        res['pilot_gb_rule'] = pilot_rule(body['folds'], runs_meta)
    MC.write_json_atomic(out, res, overwrite=a.pilot and a.overwrite)
    if not a.pilot:
        rec = write_record(out)
        print('recorded sha256 %s in %s' % (MC.sha256_file(out), rec))
    # validation numbers only
    for f, fd in sorted(res['folds'].items()):
        print('fold %s  constant-predictor val RMSE %.5f' % (f, res['constant_predictor_val_rmse'][f]))
        for arm in MC.ARMS_TUNED:
            e = fd[arm]
            print('   %-3s %-8s %-16s val %s' % (arm, e['status'], e['config_id'] or '-',
                                                 '%.5f' % e['selection_metric'] if e['selection_metric'] is not None
                                                 else '-'))
    print('K3 folds without a usable config: %s; killed: %s'
          % ({k: v for k, v in res['k3'].items() if v} or 'none', res['k3_killed'] or 'none'))
    print('K4 flags: %s' % {k: v['flagged_folds'] for k, v in res['k4_flags'].items()})
    print('K5 max_checks: %s' % {k: v['n_max_checks'] for k, v in res['k5_max_checks'].items()})
    print('K5b first check: %s' % {k: v['n_first_check'] for k, v in res['k5b_first_check'].items()})
    if a.pilot:
        p = res['pilot_gb_rule']
        print('K1b pilot GB rule: gb_best %s g_best %s ratio %s nonfinite %s complete %s -> %s'
              % (p['gb_best'], p['g_best'], None if p['ratio'] is None else round(p['ratio'], 4), p['nonfinite'],
                 p['complete'], 'PASS' if p['pass'] else ('STOP GB' if p['complete'] or p['nonfinite']
                                                            else 'INCOMPLETE (pilot runs missing; no K1b decision)')))
    if res['missing_runs']:
        print('missing runs (no done.txt): %d' % len(res['missing_runs']))
    print('wrote %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
