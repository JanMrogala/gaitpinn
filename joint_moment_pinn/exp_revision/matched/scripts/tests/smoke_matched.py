#!/usr/bin/env python3
"""smoke_matched.py - local smoke integration of the matched experiment (trainer, dispatcher, selection, evaluator).

Every arm (A, B, D, AS, ASP, G, GB, GD, GS) is trained through run_config_matched.py on the smoke child
data/smoke/f00_notest (fold 0 with codes 2, 3 and 4 set to -1: no test row exists) with the row cadence at
val_every_rows = 2^18, max_checks = 3 (patience 40), at the first grid config of each arm (ASP at AS's).  The smoke
configs are made by make_configs_matched.make_config (stage1; ASP: stage asp) and then changed only in dataset, out,
val_every_rows and max_checks; they live in WORK/configs, never in configs_matched/.

Checked per run: exit code 0 and done.txt; config.json (arm, experiment, child_digest = the smoke child's, row-mode
ignored_hparams, build stamp); curve.csv row-mode header and one row per check (3); metrics.json carries the section
6.1 keys, the selection keys of section 6 and cadence 'rows'; checks_run 3 and stop_reason 'max_checks'; rows_seen_total
>= 3 R; test_metrics.json with the 3 test blocks (keys only, no value is read); pred/idx files of the 4 eval splits
(idx_val = the child's indices('val'), test splits empty); wrench_<split>.npy (n, 6) for B and GB only; log.txt has no
float on a line naming a test split.
Resume (CAMARGO_TRAIN_STOP_AFTER_CHECK=1, exit 75, then a second start): for B and GB the resumed run equals the
uninterrupted run bitwise (pred_val, wrench_val, model.pt tensors, curve.csv columns except the timing columns) and
metrics.json records resumed_from_check 1 and n_attempts 2.
Then tests/check_stamps.py on the smoke runs (freeze record of the local training-side sources, --cadence-from-cfg), a
rerun of a finished run through run_config_matched.py --overwrite (n_attempts 1 again), scripts/k1a_check.py on the
smoke A, B and GB runs (the K1a rule: finite losses, CPU forward of model.pt
reproduces pred_val to <= 1e-3 on 4,096 validation rows), select_matched.py --pilot (validation only) on WORK/runs/stage1 -> WORK/eval/selection_pilot.json (every arm
'usable' at the run config; the K1b rule reports complete false, 1 of 4 configs per arm) and evaluate_matched.py
--val-only on WORK/runs -> WORK/eval/eval_matched_valonly.json (0 test files opened; the validation re-check passes).

Printed numbers are validation numbers and counts only (the smoke child has no test row).

Usage:  python3 -I -B scripts/tests/smoke_matched.py --work DIR [--device auto|cuda|cpu] [--only A,B] [--skip-resume]
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
for _p in (SCRIPTS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402
MC.add_import_paths()
import make_configs_matched as MK  # noqa: E402

PY = sys.executable
SMOKE_CHILD = 'data/smoke/f00_notest'
R_SMOKE = 1 << 18
MAX_CHECKS = 3
ARMS = ('A', 'B', 'D', 'AS', 'ASP', 'G', 'GB', 'GD', 'GS')
RESUME_ARMS = ('B', 'GB')
ROW_HEADER = 'check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds'
KEYS_61 = ('cadence', 'val_every_rows', 'patience_checks', 'max_checks', 'best_check', 'checks_run', 'rows_seen_at_best',
           'rows_seen_total', 'steps_to_best', 'steps_run', 'epochs_started', 'epoch_frac_at_best', 'best_val_rmse_check',
           'val_seconds_total', 'val_seconds_mean', 'resumed_from_check', 'n_attempts', 'stop_reason', 'best_epoch',
           'epochs_run')
KEYS_SEL = ('selection_metric', 'best_check', 'checks_run', 'steps_to_best', 'rows_seen_at_best', 'n_params',
            'train_seconds', 'stop_reason', 'n_attempts')
KEYS_OTHER = ('val', 'n_tiles_train', 'steps_per_check_mean', 'resources')
TEST_SPLITS = ('test_primary', 'test_secondary', 'test_level')
EVAL_SPLITS = ('val',) + TEST_SPLITS
FLOAT_RE = re.compile(r'\d\.\d|\d[eE][-+]?\d|\bnan\b|\binf\b', re.I)
RESULTS = []


def check(ok, msg):
    RESULTS.append((bool(ok), msg))
    print('%s %s' % ('PASS' if ok else 'FAIL', msg), flush=True)
    return ok


def smoke_config(arm, out_root):
    stage = 'asp' if arm == 'ASP' else 'stage1'
    cid = MC.grid_of('AS' if arm == 'ASP' else arm)[0][0]
    cfg = MK.make_config(stage, arm, 0, None, 0, cid, 'T0', False, '2026-11-06T00:00:00Z', 'smoke', 'smoke')
    cfg['dataset'] = SMOKE_CHILD
    cfg['out'] = os.path.join(out_root, stage, cfg['run_name'])
    cfg['hparams']['val_every_rows'] = R_SMOKE
    cfg['hparams']['max_checks'] = MAX_CHECKS
    cfg['experiment']['smoke'] = {'child': SMOKE_CHILD, 'val_every_rows': R_SMOKE, 'max_checks': MAX_CHECKS}
    return cfg


def write_cfg(path, cfg):
    MC.write_json_atomic(path, cfg, overwrite=True)
    return path


def run_cfg(cfg_path, device, env_extra=None, log=None):
    env = dict(os.environ)
    env['CAMARGO_TCN_CONV'] = 'gemm'
    env.pop('CAMARGO_TRAIN_STOP_AFTER_CHECK', None)
    if env_extra:
        env.update(env_extra)
    cmd = [PY, '-I', '-B', os.path.join(SCRIPTS, 'run_config_matched.py'), '--config', cfg_path, '--root', MC.MATCHED,
           '--device', device]
    t0 = time.time()
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        with open(log, 'a') as f:
            f.write(r.stdout)
    return r.returncode, time.time() - t0


def oom(out):
    try:
        with open(os.path.join(out, 'log.txt')) as f:
            txt = f.read()
    except OSError:
        return False
    return 'out of memory' in txt.lower() or 'CUBLAS_STATUS_ALLOC_FAILED' in txt


def curve_rows(out):
    with open(os.path.join(out, 'curve.csv')) as f:
        head = f.readline().strip()
        rows = list(csv.reader(f))
    return head, rows


def check_run(arm, cfg, child_meta, child_val_idx):
    out = cfg['out']
    tag = cfg['run_name']
    check(os.path.exists(os.path.join(out, 'done.txt')), '%s: done.txt' % tag)
    c = json.load(open(os.path.join(out, 'config.json')))
    check(c.get('arm') == arm and isinstance(c.get('experiment'), dict) and c['experiment'].get('name') == 'matched-1',
          '%s: config.json arm and experiment' % tag)
    check(c.get('child_digest') == child_meta['child_digest'], '%s: config.json child_digest is the smoke child\'s' % tag)
    check(c.get('ignored_hparams') == ['patience', 'max_epochs'], '%s: config.json ignored_hparams (row mode)' % tag)
    check(bool(c.get('build')), '%s: config.json build stamp' % tag)
    head, rows = curve_rows(out)
    check(head == ROW_HEADER and len(rows) == MAX_CHECKS and [int(r[0]) for r in rows] == list(range(1, MAX_CHECKS + 1)),
          '%s: curve.csv row-mode header and %d rows' % (tag, MAX_CHECKS))
    m = json.load(open(os.path.join(out, 'metrics.json')))
    miss = [k for k in KEYS_61 + KEYS_SEL + KEYS_OTHER if k not in m]
    check(not miss, '%s: metrics.json keys (missing %s)' % (tag, miss or 'none'))
    check(not any(k in m for k in TEST_SPLITS), '%s: metrics.json holds no test block' % tag)
    check(m.get('cadence') == 'rows' and m.get('val_every_rows') == R_SMOKE and m.get('checks_run') == MAX_CHECKS
          and m.get('stop_reason') == 'max_checks' and m.get('best_epoch') is None and m.get('epochs_run') is None,
          '%s: cadence rows, %d checks, stop_reason max_checks' % (tag, MAX_CHECKS))
    check(int(m.get('rows_seen_total', 0)) >= MAX_CHECKS * R_SMOKE and m.get('n_attempts') == 1,
          '%s: rows_seen_total >= %d, n_attempts 1' % (tag, MAX_CHECKS * R_SMOKE))
    fin = all(np.isfinite(float(r[5])) and np.isfinite(float(r[6])) for r in rows)
    check(fin and np.isfinite(m.get('selection_metric') or np.nan), '%s: finite train_loss, val_rmse, selection_metric' % tag)
    tm = json.load(open(os.path.join(out, 'test_metrics.json')))
    check(sorted(k for k in TEST_SPLITS if k in tm) == sorted(TEST_SPLITS), '%s: test_metrics.json has the 3 test blocks' % tag)
    ok = True
    for sp in EVAL_SPLITS:
        idx = np.load(os.path.join(out, 'idx_%s.npy' % sp), allow_pickle=False)
        pred = np.load(os.path.join(out, 'pred_%s.npy' % sp), allow_pickle=False)
        ok &= idx.dtype == np.int32 and pred.dtype == np.float32 and pred.shape == (idx.size, 3)
        if sp == 'val':
            ok &= np.array_equal(idx.astype(np.int64), child_val_idx)
        else:
            ok &= idx.size == 0
    check(ok, '%s: pred/idx of the 4 eval splits (idx_val = child val rows; test splits empty)' % tag)
    wr = [f for f in os.listdir(out) if f.startswith('wrench_')]
    if arm in ('B', 'GB'):
        okw = sorted(wr) == sorted('wrench_%s.npy' % s for s in EVAL_SPLITS)
        if okw:
            w = np.load(os.path.join(out, 'wrench_val.npy'), allow_pickle=False)
            okw = w.shape == (child_val_idx.size, 6) and w.dtype == np.float32 and bool(np.isfinite(w).all())
        check(okw, '%s: wrench_<split>.npy (n, 6) for the 4 eval splits' % tag)
    else:
        check(not wr, '%s: no wrench file' % tag)
    bad = []
    with open(os.path.join(out, 'log.txt')) as f:
        for line in f:
            if any(s in line for s in TEST_SPLITS) and FLOAT_RE.search(line):
                bad.append(line.strip()[:120])
    check(not bad, '%s: log.txt has no float on a line naming a test split (%d lines)' % (tag, len(bad)))
    return m


def model_tensors_equal(a, b):
    import torch
    sa = torch.load(os.path.join(a, 'model.pt'), map_location='cpu', weights_only=True)
    sb = torch.load(os.path.join(b, 'model.pt'), map_location='cpu', weights_only=True)
    if isinstance(sa, dict) and 'model' in sa and isinstance(sa['model'], dict):
        sa, sb = sa['model'], sb['model']
    return sorted(sa) == sorted(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def check_resume(arm, cfg_full, cfg_res_path, out_res, device, logf):
    tag = '%s resume' % cfg_full['run_name']
    rc1, _ = run_cfg(cfg_res_path, device, {'CAMARGO_TRAIN_STOP_AFTER_CHECK': '1'}, logf)
    check(rc1 == 75 and not os.path.exists(os.path.join(out_res, 'done.txt'))
          and os.path.exists(os.path.join(out_res, 'ckpt.pt')), '%s: stop after check 1 exits 75 with ckpt.pt' % tag)
    rc2, _ = run_cfg(cfg_res_path, device, None, logf)
    check(rc2 == 0 and os.path.exists(os.path.join(out_res, 'done.txt')), '%s: second start completes' % tag)
    if rc2 != 0:
        return
    a, b = cfg_full['out'], out_res
    same = True
    for fn in ('pred_val.npy',) + (('wrench_val.npy',) if arm in ('B', 'GB') else ()):
        same &= np.array_equal(np.load(os.path.join(a, fn)), np.load(os.path.join(b, fn)))
    check(same, '%s: pred_val%s bitwise equal to the uninterrupted run' % (tag, ' and wrench_val' if arm in ('B', 'GB') else ''))
    check(model_tensors_equal(a, b), '%s: model.pt tensors bitwise equal' % tag)
    ha, ra = curve_rows(a)
    hb, rb = curve_rows(b)
    cols = [i for i, n in enumerate(ha.split(',')) if n not in ('seconds', 'val_seconds')]
    check(ha == hb and [[r[i] for i in cols] for r in ra] == [[r[i] for i in cols] for r in rb],
          '%s: curve.csv equal except the timing columns' % tag)
    mb = json.load(open(os.path.join(b, 'metrics.json')))
    ma = json.load(open(os.path.join(a, 'metrics.json')))
    check(mb.get('resumed_from_check') == 1 and mb.get('n_attempts') == 2, '%s: resumed_from_check 1, n_attempts 2' % tag)
    keys = ('best_check', 'checks_run', 'rows_seen_total', 'rows_seen_at_best', 'steps_run', 'steps_to_best',
            'selection_metric', 'stop_reason')
    check(all(ma.get(k) == mb.get(k) for k in keys), '%s: metrics %s equal' % (tag, ', '.join(keys)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--only', default=None, help='comma list of arms (default all 9)')
    ap.add_argument('--skip-resume', action='store_true')
    a = ap.parse_args(argv)
    import torch
    device = a.device
    if device == 'auto':
        # the smoke child links the full dataset_a7 (14.4 M rows; X alone is 2.8 GB on the device): a GPU below 8 GB
        # (the local RTX 3050 has 4 GB) cannot hold it, so auto means cpu there
        big = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 8 * 1024 ** 3
        device = 'cuda' if big else 'cpu'
    work = os.path.abspath(a.work)
    runs = os.path.join(work, 'runs')
    for sub in ('runs', 'resume', 'configs', 'eval'):
        shutil.rmtree(os.path.join(work, sub), ignore_errors=True)
        os.makedirs(os.path.join(work, sub))
    logf = os.path.join(work, 'dispatcher.log')
    child = os.path.join(MC.MATCHED, SMOKE_CHILD)
    child_meta = json.load(open(os.path.join(child, 'meta.json')))
    import data_loading_matched as DLM
    ds = DLM.load_dataset(child)
    check(all(ds.indices(s).size == 0 for s in TEST_SPLITS), 'smoke child has no test row (codes 2, 3, 4 absent)')
    val_idx = ds.indices('val').astype(np.int64)
    del ds
    arms = a.only.split(',') if a.only else list(ARMS)
    cfgs = {}
    for arm in arms:
        cfg = smoke_config(arm, runs)
        cfgs[arm] = (cfg, write_cfg(os.path.join(work, 'configs', cfg['run_name'] + '.json'), cfg))
    used_dev = {}
    for arm in arms:
        cfg, path = cfgs[arm]
        rc, sec = run_cfg(path, device, None, logf)
        dev = device
        if rc != 0 and device == 'cuda' and oom(cfg['out']):
            print('note: %s out of GPU memory; rerun on cpu' % cfg['run_name'], flush=True)
            shutil.rmtree(cfg['out'], ignore_errors=True)
            rc, sec = run_cfg(path, 'cpu', None, logf)
            dev = 'cpu'
        used_dev[arm] = dev
        check(rc == 0, '%s: run_config_matched exit 0 on %s (%.0f s)' % (cfg['run_name'], dev, sec))
        if rc == 0:
            m = check_run(arm, cfg, child_meta, val_idx)
            print('   %s val selection_metric %.5f, best_check %s, n_params %s'
                  % (cfg['run_name'], m['selection_metric'], m['best_check'], m['n_params']), flush=True)
    # the dispatcher skips a finished run
    cfg, path = cfgs[arms[0]]
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'run_config_matched.py'), '--config', path, '--root',
                        MC.MATCHED, '--device', 'cpu'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check(r.returncode == 0 and ' skip ' in r.stdout, '%s: a finished run is skipped by the dispatcher' % cfg['run_name'])
    # the post-fetch stamp checks (tests/check_stamps.py) on the real trainer outputs: build stamp against a freeze
    # record of the local training-side sources, cfg values, cadence, gemm, child_digest, overrides, metrics keys
    import train_matched as TM
    st = TM.build_stamp()
    frz = os.path.join(work, 'code_sha256_freeze1_smoke.txt')
    with open(frz, 'w') as f:
        f.write(''.join('%s  %s\n' % (h, n) for n, h in sorted(st['sources'].items())))
    r = subprocess.run([PY, '-I', '-B', os.path.join(HERE, 'check_stamps.py'), '--runs', runs, '--cfg-flat',
                        os.path.join(work, 'configs'), '--children', os.path.dirname(child), '--freeze', frz,
                        '--cadence-from-cfg'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout[-1500:], flush=True)
    check(r.returncode == 0, 'check_stamps.py on the smoke runs (build stamp, cfg values, cadence, gemm, child_digest)')
    # a rerun of a finished run through the dispatcher's --overwrite starts again at n_attempts 1 (review F2)
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'run_config_matched.py'), '--config', path, '--root',
                        MC.MATCHED, '--device', used_dev.get(arms[0], device), '--overwrite'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env=dict(os.environ, CAMARGO_TCN_CONV='gemm'))
    m_ow = json.load(open(os.path.join(cfg['out'], 'metrics.json'))) if r.returncode == 0 else {}
    n_lines = sum(1 for ln in open(os.path.join(cfg['out'], 'attempts.txt')) if ln.strip()) if r.returncode == 0 else -1
    check(r.returncode == 0 and m_ow.get('n_attempts') == 1 and m_ow.get('resumed_from_check') is None and n_lines == 1
          and os.path.exists(os.path.join(cfg['out'], 'done.txt')),
          '%s: --overwrite of a finished run reruns it with n_attempts 1 (attempts.txt reset)' % cfg['run_name'])
    if not a.skip_resume:
        for arm in RESUME_ARMS:
            if arm not in cfgs:
                continue
            cfg, _ = cfgs[arm]
            rcfg = json.loads(json.dumps(cfg))
            rcfg['out'] = os.path.join(work, 'resume', cfg['run_name'])
            rpath = write_cfg(os.path.join(work, 'configs', 'resume_' + cfg['run_name'] + '.json'), rcfg)
            check_resume(arm, cfg, rpath, rcfg['out'], used_dev.get(arm, device), logf)
    # the K1a rule checker (scripts/k1a_check.py) on the smoke B and GB runs: CPU forward of model.pt vs pred_val
    kn = [cfgs[x][0]['run_name'] for x in ('A', 'B', 'GB') if x in cfgs]
    if kn:
        r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'k1a_check.py'), '--runs', os.path.join(runs, 'stage1'),
                            '--children', os.path.dirname(child), '--names', ','.join(kn), '--out',
                            os.path.join(work, 'eval', 'k1a_check_smoke.json'), '--overwrite'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=MC.MATCHED)
        print(r.stdout[-2000:], flush=True)
        check(r.returncode == 0, 'k1a_check.py on the smoke runs %s (model.pt CPU forward reproduces pred_val)' % ','.join(kn))
    # selection (validation only) and the evaluator's validation side
    ev = os.path.join(work, 'eval')
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'select_matched.py'), '--pilot', '--runs',
                        os.path.join(runs, 'stage1'), '--out', os.path.join(ev, 'selection_pilot.json')],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=MC.MATCHED)
    print(r.stdout, flush=True)
    check(r.returncode == 0, 'select_matched.py --pilot exit 0')
    if r.returncode == 0:
        sel = json.load(open(os.path.join(ev, 'selection_pilot.json')))
        f0 = sel['folds']['00']
        tuned = [x for x in arms if x in MC.ARMS_TUNED]
        check(all(f0[x]['status'] == 'usable' and f0[x]['config_id'] == MC.grid_of(x)[0][0] for x in tuned),
              'selection_pilot: every trained arm usable at its smoke config')
        check(sel['pilot_gb_rule'].get('complete') is False and sel['mode'] == 'pilot',
              'selection_pilot: K1b rule reports an incomplete pilot (1 of 4 configs per arm)')
        r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'evaluate_matched.py'), '--val-only', '--runs', runs,
                            '--selection', os.path.join(ev, 'selection_pilot.json'), '--out', ev, '--n-boot', '200'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=MC.MATCHED)
        print(r.stdout[-3000:], flush=True)
        check(r.returncode == 0, 'evaluate_matched.py --val-only exit 0')
        if r.returncode == 0:
            d = json.load(open(os.path.join(ev, 'eval_matched_valonly.json')))
            check(d['meta']['test_files_opened'] == 0 and not os.path.exists(os.path.join(ev, 'first_test_read_utc.txt')),
                  'evaluate --val-only opened no test file')
            vr = d.get('val_recheck') or {}
            n_ok = sum(1 for v in vr.values() if v.get('ok'))
            check(len(vr) == len(arms) and n_ok == len(vr),
                  'evaluate --val-only: recomputed validation RMSE = selection_metric for %d of %d runs' % (n_ok, len(arms)))
    n_fail = sum(1 for ok, _ in RESULTS if not ok)
    print('smoke %s (%d checks, %d failed; devices %s)' % ('PASS' if n_fail == 0 else 'FAIL', len(RESULTS), n_fail,
                                                         used_dev))
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
