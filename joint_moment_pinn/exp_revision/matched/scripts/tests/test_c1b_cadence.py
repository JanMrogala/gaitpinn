#!/usr/bin/env python3
"""test_c1b_cadence.py - gate C1b, the row-based validation cadence (PRE_SPEC.md sections 6.1, 12 C1b, 16.14).

On synthetic data with small values, train_matched.py's check steps, rows_seen per check, checks_run, best_check and
stop_reason must equal those of the independent reference tests/ref_schedule.py (a plain loop over the step row counts
n_s from the same permutations):
  MLP  model A, batch 1,024, R = 5,000, a child with exactly 7,000 training rows (the first 7,000 usable code-0 rows
       of the synthetic child): checks at 5,120 / 10,072 / ... rows; check 7 (35,000 rows) falls on the last step of
       epoch 5 and epoch boundaries lie inside check intervals 2, 3, 5 and 6.
  TCN  model G, batch 256, tile_len 64 (P = 4 tiles per step), R chosen in [2,000, 4,000) as the smallest value
       whose reference schedule (12 checks) has both a check on an epoch's last step and an epoch boundary inside a
       check interval (searched with the reference only, on the synthetic child's full training tiles).
Scenarios per model: a stop by max_checks (scripted strictly decreasing validation values) and a stop by patience
(values scripted through CAMARGO_TEST_VAL_SEQUENCE: improving 3 checks, then flat, patience 3).  For each run:
curve.csv has the row-mode header and one row per check; its check, rows_seen, steps and epoch columns equal the
reference; metrics.json checks_run, best_check, stop_reason, rows_seen_at_best, rows_seen_total, steps_to_best,
steps_run and epochs_started equal the reference, cadence 'rows', best_epoch/epochs_run null; test blocks only in
test_metrics.json.  Resume (CAMARGO_TRAIN_STOP_AFTER_CHECK=k -> exit 75, then a rerun): after check 1 and after a
check on an epoch's last step, the resumed run is bitwise equal to the uninterrupted one (pred_*/idx_* of the four
splits, model.pt, curve.csv without the timing columns, the schedule keys of metrics.json) and records
resumed_from_check = k and n_attempts = 2.  Refusals: --max-epochs and --max-frames in row mode, batch > R.

Usage: python3 -I -B scripts/tests/test_c1b_cadence.py --work DIR [--report FILE]
Prints PASS/FAIL lines and 'C1b PASS' / 'C1b FAIL' last; exit code 0 on PASS.
"""
import sys, os  # noqa: E401
TESTS = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
sys.path.insert(0, SCRIPTS)

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

import ref_schedule as REF  # noqa: E402
import test_c1_regression as C1  # noqa: E402

ROW_HEADER = 'check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds'
SPLITS4 = ('val', 'test_primary', 'test_secondary', 'test_level')
SCHED_KEYS = ('checks_run', 'best_check', 'stop_reason', 'rows_seen_at_best', 'rows_seen_total', 'steps_to_best',
              'steps_run', 'epochs_started')
MLP_HP = {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 1024}
TCN_HP = {'channels': 8, 'levels': 4, 'lr': 1e-3, 'batch': 256, 'tile_len': 64}
N_TR_MLP = 7000


def say(lines, s):
    print(s, flush=True)
    lines.append(s)


def decreasing(n):
    return [1.0 - 0.01 * k for k in range(n)]


def patience_values(n):
    return [1.0, 0.9, 0.8] + [0.85] * (n - 3)


def read_curve(path):
    with open(path) as f:
        header = f.readline().strip()
        rows = list(csv.DictReader(f, fieldnames=header.split(',')))
    return header, rows


def child_train_info(child):
    import data_loading_matched as DLM
    ds = DLM.load_dataset(child)
    tr = ds.indices('train')
    return ds, tr


def run(work, tag, model, hp, child, vals, env_extra=None, extra_args=()):
    out = os.path.join(work, 'c1b', tag)
    if os.path.exists(out) and not (env_extra or {}).get('_keep'):
        shutil.rmtree(out)
    env = dict(env_extra or {})
    env.pop('_keep', None)
    vfile = os.path.join(work, 'c1b', 'vals_%s.txt' % tag.split('__')[0])
    os.makedirs(os.path.dirname(vfile), exist_ok=True)
    with open(vfile, 'w') as f:
        f.write('# scripted validation values (C1b)\n' + '\n'.join('%.10g' % v for v in vals) + '\n')
    env['CAMARGO_TEST_VAL_SEQUENCE'] = vfile
    cfg = C1.write_config(os.path.join(work, 'c1b', 'cfg', tag.split('__')[0] + '.json'), model, hp, child, out,
                          run_name='c1b_' + tag.split('__')[0])
    rc = C1.run_trainer(C1.TRAIN_MATCHED, cfg, out, env_extra=env, extra_args=extra_args)
    return out, rc


def check_against_ref(out, ref, label, lines):
    ok = True
    header, rows = read_curve(os.path.join(out, 'curve.csv'))
    ok_h = header == ROW_HEADER and len(rows) == ref['checks_run']
    got = [(int(r['check']), int(r['rows_seen']), int(r['steps']), int(r['epoch'])) for r in rows]
    exp = [(c['check'], c['rows_seen'], c['steps'], c['epoch']) for c in ref['checks']]
    ok_c = got == exp
    with open(os.path.join(out, 'metrics.json')) as f:
        m = json.load(f)
    with open(os.path.join(out, 'test_metrics.json')) as f:
        tm = json.load(f)
    ok_m = all(m.get(k) == ref[k] for k in SCHED_KEYS)
    ok_x = (m.get('cadence') == 'rows' and m.get('best_epoch') is None and m.get('epochs_run') is None
            and not any(s in m for s in C1.TEST_NAMES) and all(s in tm for s in C1.TEST_NAMES)
            and not C1.log_float_violations(os.path.join(out, 'stdout.txt')))
    ok = ok_h and ok_c and ok_m and ok_x
    if not ok_c:
        say(lines, '  trainer checks %s\n  reference      %s' % (got, exp))
    if not ok_m:
        say(lines, '  metrics %s\n  reference %s' % ({k: m.get(k) for k in SCHED_KEYS},
                                                    {k: ref[k] for k in SCHED_KEYS}))
    say(lines, '%s C1b %s: header and %d rows %s; check steps/rows_seen/steps/epoch %s; %s %s; cadence keys and '
               'blinding %s' % ('PASS' if ok else 'FAIL', label, len(rows), ok_h, ok_c,
                                ', '.join('%s %s' % (k, m.get(k)) for k in ('checks_run', 'best_check',
                                                                           'stop_reason')), ok_m, ok_x))
    return ok


def compare_runs(a, b, label, lines, resumed_from=None):
    ok = True
    for s in SPLITS4:
        for kind in ('idx', 'pred'):
            ok &= C1.same_array(C1.npy(os.path.join(a, '%s_%s.npy' % (kind, s))),
                                C1.npy(os.path.join(b, '%s_%s.npy' % (kind, s))))
    ok_pred = ok
    ok_state = C1.same_state(os.path.join(a, 'model.pt'), os.path.join(b, 'model.pt'))
    cols = ('check', 'rows_seen', 'steps', 'epoch', 'epoch_frac', 'train_loss', 'val_rmse')
    ok_curve = C1.curve_cols(os.path.join(a, 'curve.csv'), cols) == C1.curve_cols(os.path.join(b, 'curve.csv'), cols)
    with open(os.path.join(a, 'metrics.json')) as f:
        ma = json.load(f)
    with open(os.path.join(b, 'metrics.json')) as f:
        mb = json.load(f)
    keys = SCHED_KEYS + ('selection_metric', 'val', 'best_val_rmse_check', 'epoch_frac_at_best')
    ok_m = all(ma.get(k) == mb.get(k) for k in keys)
    ok_r = True
    if resumed_from is not None:
        ok_r = mb.get('resumed_from_check') == resumed_from and mb.get('n_attempts') == 2 \
            and ma.get('resumed_from_check') is None and ma.get('n_attempts') == 1
    ok = ok_pred and ok_state and ok_curve and ok_m and ok_r
    say(lines, '%s %s: pred/idx of 4 splits bitwise %s, model.pt %s, curve (no timing) %s, metrics %s%s'
        % ('PASS' if ok else 'FAIL', label, ok_pred, ok_state, ok_curve, ok_m,
           '' if resumed_from is None else ', resumed_from_check %s n_attempts %s (%s)'
           % (mb.get('resumed_from_check'), mb.get('n_attempts'), ok_r)))
    return ok


def resume_test(work, tag, model, hp, child, vals, k, base_out, lines):
    out = os.path.join(work, 'c1b', tag + '__resume%d' % k)
    if os.path.exists(out):
        shutil.rmtree(out)
    _, rc1 = run(work, tag + '__resume%d' % k, model, hp, child, vals,
                 env_extra={'CAMARGO_TRAIN_STOP_AFTER_CHECK': str(k)})
    has_ckpt = os.path.exists(os.path.join(out, 'ckpt.pt')) and not os.path.exists(os.path.join(out, 'done.txt'))
    _, rc2 = run(work, tag + '__resume%d' % k, model, hp, child, vals, env_extra={'_keep': '1'})
    if rc1 != 75 or rc2 != 0 or not has_ckpt:
        say(lines, 'FAIL C1b %s resume after check %d: exit codes %d, %d; checkpoint left %s'
            % (tag, k, rc1, rc2, has_ckpt))
        return False
    return compare_runs(base_out, out, 'C1b %s resumed after check %d (exit 75, rerun) vs uninterrupted' % (tag, k),
                        lines, resumed_from=k)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    work = os.path.abspath(a.work)
    lines = []
    ok = True

    # ---- MLP: 7,000 training rows
    child_mlp = C1.synth_child(work, name='synth_child_n7000', train_rows=lambda tr: tr[:N_TR_MLP])
    _, tr = child_train_info(child_mlp)
    assert tr.size == N_TR_MLP, tr.size
    R = 5000
    for scen, vals, pat, mx in (('maxchecks', decreasing(8), 40, 8), ('patience', patience_values(20), 3, 20)):
        ref = REF.schedule('mlp', 0, R, pat, mx, vals, n_tr=N_TR_MLP, batch=MLP_HP['batch'])
        hp = dict(MLP_HP, val_every_rows=R, patience_checks=pat, max_checks=mx)
        out, rc = run(work, 'mlp_' + scen, 'A', hp, child_mlp, vals)
        if rc != 0:
            say(lines, 'FAIL C1b mlp %s: exit code %d (%s)' % (scen, rc, out))
            ok = False
            continue
        ok &= check_against_ref(out, ref, 'MLP %s (R %d, batch 1024, n_tr %d)' % (scen, R, N_TR_MLP), lines)
        if scen == 'maxchecks':
            last = [c['check'] for c in ref['checks'] if c['last_step_of_epoch']]
            inside = [c['check'] for c in ref['checks'] if c['boundary_inside']]
            cond = bool(last) and bool(inside)
            say(lines, '%s C1b MLP schedule covers a check on an epoch\'s last step (checks %s) and an epoch boundary '
                       'inside a check interval (checks %s)' % ('PASS' if cond else 'FAIL', last, inside))
            ok &= cond
            ok &= resume_test(work, 'mlp_' + scen, 'A', hp, child_mlp, vals, 1, out, lines)
            if last:
                ok &= resume_test(work, 'mlp_' + scen, 'A', hp, child_mlp, vals, last[0], out, lines)

    # ---- TCN: full synthetic child
    child = C1.synth_child(work)
    ds, tr = child_train_info(child)
    n_sel = REF.tile_counts(ds.trial_start, ds.trial_n, tr, TCN_HP['tile_len'])
    P = TCN_HP['batch'] // TCN_HP['tile_len']
    tiles = ds.tiles(tr, TCN_HP['tile_len'])
    same_tiles = np.array_equal(tiles.n_sel, n_sel)
    say(lines, '%s C1b reference tile counts (plain loop) equal data_loading.list_tiles: %d tiles, %d rows'
        % ('PASS' if same_tiles else 'FAIL', n_sel.size, int(n_sel.sum())))
    ok &= same_tiles
    mx = 12
    R_tcn = None
    for R_try in range(2000, 4000):
        ref = REF.schedule('tcn', 0, R_try, 40, mx, decreasing(mx), tile_n_sel=n_sel, tiles_per_step=P)
        if any(c['last_step_of_epoch'] for c in ref['checks']) and any(c['boundary_inside'] for c in ref['checks']):
            R_tcn = R_try
            break
    if R_tcn is None:
        say(lines, 'FAIL C1b TCN: no R in [2000, 4000) gives both a last-step check and a boundary inside an interval')
        ok = False
    else:
        for scen, vals, pat, mxc in (('maxchecks', decreasing(mx), 40, mx), ('patience', patience_values(20), 3, 20)):
            ref = REF.schedule('tcn', 0, R_tcn, pat, mxc, vals, tile_n_sel=n_sel, tiles_per_step=P)
            hp = dict(TCN_HP, val_every_rows=R_tcn, patience_checks=pat, max_checks=mxc)
            out, rc = run(work, 'tcn_' + scen, 'G', hp, child, vals)
            if rc != 0:
                say(lines, 'FAIL C1b tcn %s: exit code %d (%s)' % (scen, rc, out))
                ok = False
                continue
            ok &= check_against_ref(out, ref, 'TCN %s (R %d, batch 256, tile_len 64, %d training tiles)'
                                    % (scen, R_tcn, n_sel.size), lines)
            if scen == 'maxchecks':
                last = [c['check'] for c in ref['checks'] if c['last_step_of_epoch']]
                inside = [c['check'] for c in ref['checks'] if c['boundary_inside']]
                say(lines, 'PASS C1b TCN schedule covers a check on an epoch\'s last step (checks %s) and an epoch '
                           'boundary inside a check interval (checks %s)' % (last, inside))
                ok &= resume_test(work, 'tcn_' + scen, 'G', hp, child, vals, 1, out, lines)
                ok &= resume_test(work, 'tcn_' + scen, 'G', hp, child, vals, last[0], out, lines)

    # ---- refusals in row mode
    hp = dict(MLP_HP, val_every_rows=R, patience_checks=3, max_checks=4)
    for label, args_, hp_ in (('--max-epochs', ['--max-epochs', '2'], hp), ('--max-frames', ['--max-frames', '500'], hp),
                              ('batch > R', [], dict(hp, val_every_rows=1000))):
        out, rc = run(work, 'refuse_' + label.strip('-').replace(' ', '').replace('>', 'gt'), 'A', hp_, child_mlp,
                      decreasing(4), extra_args=args_)
        good = rc != 0 and not os.path.exists(os.path.join(out, 'done.txt'))
        say(lines, '%s C1b row mode refuses %s (exit code %d)' % ('PASS' if good else 'FAIL', label, rc))
        ok &= good
    say(lines, 'C1b %s' % ('PASS' if ok else 'FAIL'))
    if a.report:
        MC.write_text_atomic(a.report, '\n'.join(lines) + '\n', overwrite=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
