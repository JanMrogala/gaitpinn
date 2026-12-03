#!/usr/bin/env python3
"""test_c6_evaluator.py - gate C6 (PRE_SPEC.md section 12 C6, 16.14): the evaluator end to end.

  python3 -I -B scripts/tests/test_c6_evaluator.py [--work DIR] [--skip-a7] [--keep]

Checks (one PASS/FAIL line each):
  A7 reproduction   make_pseudo_tree.py + evaluate_matched.py --pseudo --a7-procedure --n-boot 1000 reproduce gates.json
                    K3 and K4 (ratio, CI, half-width) to 1e-9 (the A7 runs are unblinded; allowed by the spec)
  boot_ratio        the subject-only bootstrap equals evalcommon.boot_ratio exactly where all 22 subjects are present
  second impl.      a plain per-frame loop (no bincount) of pooled and per-joint RMSE and the ratio agrees to 1e-10 on
                    synthetic data and on the A7 validation split
  statistics        bootstrap p-value, Holm steps/levels/adjusted p (incl. the downgrade rule; Amendment M2: tie blocks
                    at the strictest level, the direction-disagreement rule), the seed-and-subject draw,
                    the seed-draw variance rule (exact and by simulation), the fold-cluster draw, BCa, the sign-test
                    thresholds (math.comb: 17/22 -> 0.0169, 16/22 -> 0.0525)
  synthetic e2e     a synthetic dataset, children, phases.npz (stand-in for w0_phases.py, 16.11 format) and run tree:
                    planted P1 ratio recovered and read "lower", a null P2 read "no detectable difference", Holm levels
                    in the register, K1b removal, plots and report written with 0 wording hits
                    the synthetic errors carry arm- and seed-specific noise and subject effects that differ within a
                    fold; P1's seed-and-subject CI and p, unweighted CI (d), fold-cluster CI (a), per-seed ratios (f)
                    and BCa (g) equal an independent plain-loop bootstrap with common random numbers; excess MSE per
                    row = dSSE / n and the phase-only share rule (section 10); T9 N counts the V stairs CIs and (M2 Q3)
                    the distinct absolute-RMSE CIs
  K3 / incomplete   on a non-pseudo synthetic tree in --final mode: one dropped fold (20 subjects, redrawn matrix, plain
                    loop), drops leaving < 18 subjects (removed before Holm), a kill at 3 folds, a numerically failed
                    stage-2 run (K3 drop); incomplete runs stop --final and are never K3 in --val-only; a 'missing'
                    selection status stops --final
  refusals          test splits refused in --val-only (no test file opened), --pseudo refused on an unmarked tree,
                    --final refused without the unblind record or with a matched_common.py / plots_matched.py hash
                    that differs, --final on the real runs only into results/eval_files, --final runs once

No test-split number of a matched run is computed: the trees are synthetic or the pseudo-A7 tree (unblinded A7 data).
The synthetic builders (build_synthetic) are also used by check_c7_c9ef.py --selftest.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import evaluate_matched as E  # noqa: E402

PY = sys.executable
RESULTS = []
SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09', 'AB10', 'AB11', 'AB12', 'AB13', 'AB14', 'AB15', 'AB16', 'AB17', 'AB18', 'AB19',
            'AB20', 'AB21', 'AB23', 'AB24', 'AB25', 'AB27', 'AB28', 'AB30']
LABELS = ['idle', 'rampascent', 'rampascent-walk', 'rampdescent', 'rampdescent-walk', 'stairascent', 'stairascent-walk',
          'stairdescent', 'stairdescent-walk', 'stand', 'stand-walk', 'turn1', 'turn2', 'walk', 'walk-rampascent',
          'walk-rampdescent', 'walk-stairascent', 'walk-stairdescent', 'walk-stand']
INCLINES = (5.2, 7.795, 9.207, 10.989, 12.416, 18.0)
HEIGHTS = (4.0, 5.0, 6.0, 7.0)
VAL_A7 = ('AB10', 'AB15', 'AB20', 'AB27')


def check(cond, what, detail=''):
    line = '%s %s%s' % ('PASS' if cond else 'FAIL', what, (' - ' + detail) if detail else '')
    RESULTS.append((bool(cond), line))
    print(line, flush=True)
    return bool(cond)


# ============================================================================================ synthetic data
def build_dataset(d, rows_scale=1, seed=7):
    """A small dataset_a7-like directory: 22 subjects, treadmill and level-ground trials (ID), one ramp trial per incline
    and one stair trial per height (ascent and descent labels, walk/idle transitions), 2 % invalid rows; Y = tau0n + Bg w_bw
    exactly in float32 arithmetic."""
    rng = np.random.default_rng(seed)
    os.makedirs(d, exist_ok=True)
    lab = {n: i for i, n in enumerate(LABELS)}
    cols = {k: [] for k in ('subj', 'mode', 'cond', 'label_id', 'trial_id', 'split', 'stance')}
    tid = 0

    def trial(sn, mode, cond, labels, codes):
        nonlocal tid
        n = len(labels)
        pattern = np.array(([1] * 24 + [0] * 16) * (n // 40 + 2))
        off = int(rng.integers(0, 40))
        cols['subj'].append(np.full(n, sn, np.int16))
        cols['mode'].append(np.full(n, mode, np.int8))
        cols['cond'].append(np.full(n, cond, np.float32))
        cols['label_id'].append(np.array([lab[x] if x else -1 for x in labels], np.int16))
        cols['trial_id'].append(np.full(n, tid, np.int32))
        cols['split'].append(np.array(codes, np.int8))
        cols['stance'].append(pattern[off:off + n].astype(bool))
        tid += 1
    k = rows_scale
    for s in SUBJECTS:
        sn = int(s[2:])
        idc = 1 if s in VAL_A7 else 0
        trial(sn, 0, 0.0, [''] * (240 * k), [idc] * (240 * k))
        lg = ['walk'] * (100 * k) + ['stand'] * (40 * k)
        trial(sn, 1, 0.0, lg, [idc] * len(lg))
        for inc in INCLINES:
            labs = ['walk'] * 4 + ['rampascent'] * (40 * k) + ['rampdescent'] * (40 * k) + ['idle'] * 4
            trial(sn, 2, inc, labs, [-1] * 4 + [2] * (80 * k) + [-1] * 4)
        for h in HEIGHTS:
            labs = ['walk'] * 4 + ['stairascent'] * (30 * k) + ['stairdescent'] * (30 * k)
            trial(sn, 3, h, labs, [-1] * 4 + [3] * (60 * k))
    fr = {k2: np.concatenate(v) for k2, v in cols.items()}
    n = fr['subj'].size
    fr['valid'] = rng.random(n) > 0.02
    np.savez_compressed(os.path.join(d, 'frames.npz'), **fr)
    Bg = rng.normal(0, 0.3, (n, 3, 6)).astype(np.float32)
    tau0n = rng.normal(0, 0.5, (n, 3)).astype(np.float32)
    w_bw = rng.normal(0, 0.4, (n, 6)).astype(np.float32)
    w_bw[~fr['stance'].astype(bool)] *= np.float32(0.02)
    Y = (tau0n.astype(np.float64) + np.einsum('nij,nj->ni', Bg.astype(np.float64), w_bw.astype(np.float64))).astype(np.float32)
    for name, arr in (('Y', Y), ('Bg', Bg), ('tau0n', tau0n), ('w_bw', w_bw)):
        np.save(os.path.join(d, name + '.npy'), arr)
    meta = dict(schema_version='dataset_v1', created='2026-11-06T00:00:00Z', subjects=SUBJECTS, labels=LABELS,
                target_names=['hip_flexion_r', 'knee_angle_r', 'ankle_angle_r'],
                modes=['treadmill', 'levelground', 'ramp', 'stair'])
    MC.write_json_atomic(os.path.join(d, 'meta.json'), meta, overwrite=True)
    return n


def build_phases(dataset, out):
    """Stand-in for w0_phases.py (16.11 format): contacts = maximal stance runs within a trial; complete if swing rows of the
    same trial bound it; DS1 first 15 %, SS1 to 50 %, SS2 to 85 %, DS2 the rest; every 7th complete contact NSS;
    incomplete -> INC; thirds and five normalised-time bins of complete contacts."""
    with np.load(os.path.join(dataset, 'frames.npz')) as z:
        st = z['stance'].astype(bool)
        tr = z['trial_id'].astype(np.int64)
    n = st.size
    phase = np.where(st, 7, 0).astype(np.int8)
    third = np.full(n, -1, np.int8)
    bin5 = np.full(n, -1, np.int8)
    cid = np.full(n, -1, np.int32)
    i, c = 0, 0
    while i < n:
        if not st[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and st[j + 1] and tr[j + 1] == tr[i]:
            j += 1
        L = j - i + 1
        complete = i > 0 and j + 1 < n and tr[i - 1] == tr[i] and tr[j + 1] == tr[i] and not st[i - 1] and not st[j + 1]
        cid[i:j + 1] = c
        if complete:
            u = (np.arange(L) + 0.5) / L
            if c % 7 == 3:
                phase[i:j + 1] = 5
            else:
                phase[i:j + 1] = np.select([u < 0.15, u < 0.5, u < 0.85], [1, 2, 3], 4)
            third[i:j + 1] = np.minimum((u * 3).astype(int), 2)
            bin5[i:j + 1] = np.minimum((u * 5).astype(int), 4)
        c += 1
        i = j + 1
    np.savez(out, phase=phase, third=third, bin5=bin5, contact_id=cid)
    return out


def build_children(dataset, design, out):
    """Stand-in for build_children.py: base children f00..f10 with the section 4 split codes and a meta.json
    child_digest (diversity children share the base codes for test and validation rows)."""
    data = E.Data(dataset, design)
    os.makedirs(out, exist_ok=True)
    with np.load(os.path.join(dataset, 'frames.npz')) as z:
        fr = {k: z[k] for k in z.files}
    for f in range(MC.N_FOLDS):
        names = [MC.child_name(f)] + [MC.child_name(f, c) for c in MC.DIV_CELLS]
        for nm in names:
            cd = os.path.join(out, nm)
            os.makedirs(cd, exist_ok=True)
            fr2 = dict(fr)
            fr2['split'] = data.derived_codes(f).astype(np.int8)
            np.savez(os.path.join(cd, 'frames.npz'), **fr2)
            MC.write_json_atomic(os.path.join(cd, 'meta.json'), dict(child=nm, fold=f, child_digest='digest-' + nm),
                                 overwrite=True)
            for a in ('Y', 'Bg', 'tau0n', 'w_bw'):
                p = os.path.join(cd, a + '.npy')
                if not os.path.lexists(p):
                    os.symlink(os.path.join(os.path.abspath(dataset), a + '.npy'), p)
    return data


def _err_scale(arm):
    return {'A': 1.0, 'B': 1.0, 'D': 1.1, 'AS': 0.97, 'ASP': 1.0, 'G': 1.0, 'GB': 1.0, 'GD': 1.05, 'GS': 0.98}[arm]


def build_runs(root, dataset, design, data, pseudo=True, k1b=False, write_val=True, seed=11, planted=0.8, tamper=None):
    """Synthetic run tree (stage1 seed 0 for every grid config, stage2 seeds 1-2 of the selected config, ASP, diversity):
    errors e = s_arm * u_subject * c_seed * (z_row + eta_arm,seed,row) with common row noise z (arms share frames and
    noise) and row noise eta that differs between arms and seeds (sd 0.4 of z's), so the seed draw and its common
    random numbers matter;
      GB on ramps = planted * g_subject * e (g: subject factors that differ within a fold, rms 1), B = A with symmetric
      subject factors 1.08 / (1 / 1.08) on ramps (null).
    B and GB write wrench files consistent with pred = tau0n + Bg w_hat (minimum-norm dw).  Returns the selection dict."""
    rng = np.random.default_rng(seed)
    n = data.n
    z = rng.normal(0, 0.1, (n, 3))
    Y = np.load(os.path.join(dataset, 'Y.npy')).astype(np.float64)
    Bg = np.load(os.path.join(dataset, 'Bg.npy')).astype(np.float64)
    tau0n = np.load(os.path.join(dataset, 'tau0n.npy')).astype(np.float64)
    wbw = np.load(os.path.join(dataset, 'w_bw.npy')).astype(np.float64)
    si = design.lut[data.fr['subj'].astype(np.int64)]
    u = np.exp(np.random.default_rng(3).normal(0, 0.15, 22))
    alt = np.where(np.arange(22) % 2 == 0, 1.08, 1 / 1.08)
    gsub = np.exp(np.random.default_rng(4).normal(0, 0.06, 22))
    gsub = gsub / np.sqrt(np.mean(gsub ** 2))
    eta_cache = {}

    def eta(arm, s):
        key = (arm, s)
        if key not in eta_cache:
            ai = list(MC.ARMS_TUNED + MC.ARMS_EXPL).index(arm)
            eta_cache[key] = np.random.default_rng([seed, 17, ai, s]).normal(0, 0.04, (n, 3))
        return eta_cache[key]
    a7 = data.fr['split'].astype(np.int64)
    sel_cfg = {arm: MC.grid_of(arm)[0][0] for arm in MC.ARMS_TUNED}
    sel_cfg['B'] = 'h512_d3_lr1e-3'
    os.makedirs(root, exist_ok=True)
    if pseudo:
        MC.write_json_atomic(os.path.join(root, 'PSEUDO_TREE.json'), dict(kind='synthetic'), overwrite=True)
    sel = dict(version='synthetic', created_utc=None, constant_predictor_val_rmse={'%02d' % f: 10.0 for f in range(11)},
               k3={}, k4_flags=[], folds={})
    if k1b:
        sel['k1b_gb_killed'] = True

    def err(arm, cfg_i, s, cell=None):
        sc = _err_scale(arm) * (1 + 0.02 * cfg_i * (cfg_i != [c for c, _ in MC.grid_of(arm)].index(sel_cfg.get(arm, sel_cfg['AS'])))) * (1 + 0.03 * (s - 1) * np.where(np.arange(22) % 3 == 0, 1, -1))
        if cell is not None:
            sc = sc * {'k2V': 1.3, 'k4V': 1.2, 'k8V': 1.1, 'k16V': 1.05, 'k4all': 1.15, 'k8all': 1.08}[cell]
            if arm in ('B', 'GB') and cell == 'k2V':
                sc = sc * 0.9
        f = (u * sc)[si][:, None] * (z + eta(arm, s))
        ramps = (a7 == 2)[:, None]
        if arm == 'GB':
            f = np.where(ramps, planted * gsub[si][:, None] * f, f)
        if arm == 'B':
            f = np.where(ramps, alt[si][:, None] * f, f)
        return f

    def write(name, arm, cfg_i, s, fold, cell=None, wrench=False):
        rd = os.path.join(root, 'stage', name)
        os.makedirs(rd, exist_ok=True)
        e = err(arm, cfg_i, s, cell)
        for sp in E.SPLITS_EVAL:
            if sp == 'val' and not write_val:
                continue
            idx = data.indices(fold, sp)
            if tamper == (name, sp):
                idx = idx[:-1]
            pred = Y[idx] + e[idx]
            if arm in ('B', 'GB'):
                B = Bg[idx]
                dw = np.einsum('nji,nj->ni', B, np.linalg.solve(np.einsum('nij,nkj->nik', B, B), e[idx][:, :, None])[:, :, 0])
                wh = wbw[idx] + dw
                pred = tau0n[idx] + np.einsum('nij,nj->ni', B, wh)
                if wrench:
                    np.save(os.path.join(rd, 'wrench_%s.npy' % sp), wh.astype(np.float32))
            np.save(os.path.join(rd, 'idx_%s.npy' % sp), idx.astype(np.int32))
            np.save(os.path.join(rd, 'pred_%s.npy' % sp), pred.astype(np.float32))
        vi = data.indices(fold, 'val')
        vr = float(np.sqrt(((np.load(os.path.join(rd, 'pred_val.npy')).astype(np.float64) - Y[vi]) ** 2).mean())) \
            if write_val else 0.1
        MC.write_json_atomic(os.path.join(rd, 'config.json'), dict(run_name=name, pseudo=pseudo, child_digest='digest-' + (
            MC.child_name(fold, cell))), overwrite=True)
        met = dict(selection_metric=vr, best_check=1 if (arm == 'A' and fold < 2) else 5 + s, checks_run=45,
                   steps_to_best=1000, rows_seen_at_best=5 * 1048576, n_params=1000 + 10 * cfg_i, train_seconds=100.0 + s,
                   total_seconds=130.0 + s, stop_reason='early_stopping', n_attempts=1, val_seconds_mean=0.2,
                   steps_per_check_mean=256.0 if MC.ARM_KIND[arm] == 'MLP' else 1095.0)
        MC.write_json_atomic(os.path.join(rd, 'metrics.json'), met, overwrite=True)
        with open(os.path.join(rd, 'curve.csv'), 'w') as fh:
            fh.write('check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds\n')
            for c in range(1, 46):
                fh.write('%d,%d,%d,1,0.5,0.01,%.6f,%.2f,0.2\n' % (c, c * 1048576, c * 256, vr * (1 + 1.0 / c), c * 2.0))
        with open(os.path.join(rd, 'done.txt'), 'w') as fh:
            fh.write('done\n')
        return vr

    for f in range(MC.N_FOLDS):
        fd = {}
        for arm in MC.ARMS_TUNED:
            if k1b and arm == 'GB':
                fd[arm] = dict(config_id=None, status='failed', selection_metric=None, grid=[])
                continue
            grid = []
            for ci, (cid, _) in enumerate(MC.grid_of(arm)):
                vr = write(MC.run_name_main(f, arm, cid, 0), arm, ci, 0, f, wrench=(arm in ('B', 'GB') and cid == sel_cfg[arm]))
                grid.append(dict(config_id=cid, selection_metric=vr, status='usable', best_check=5, checks_run=45,
                                 stop_reason='early_stopping'))
            cid = sel_cfg[arm]
            ci = [c for c, _ in MC.grid_of(arm)].index(cid)
            for s in (1, 2):
                write(MC.run_name_main(f, arm, cid, s), arm, ci, s, f, wrench=arm in ('B', 'GB'))
            fd[arm] = dict(config_id=cid, status='usable', selection_metric=grid[ci]['selection_metric'], flags=[],
                           grid=grid, n_params=1000)
        for s in (0, 1, 2):
            write(MC.run_name_main(f, 'ASP', sel_cfg['AS'], s), 'ASP', 0, s, f)
        for arm in MC.DIV_ARMS:
            if k1b and MC.ARM_KIND[arm] == 'TCN':
                continue
            ci = [c for c, _ in MC.grid_of(arm)].index(sel_cfg[arm])
            for cell in MC.DIV_CELLS:
                write(MC.run_name_div(f, arm, sel_cfg[arm], cell), arm, ci, 1, f, cell=cell)
        sel['folds']['%02d' % f] = fd
    MC.write_json_atomic(os.path.join(root, 'selection.json'), sel, overwrite=True)
    return sel


def build_synthetic(work, pseudo=True, k1b=False, tamper=None):
    """Dataset, folds.json (section 3 rule), children, phases and a run tree under work/; returns the paths."""
    ds = os.path.join(work, 'dataset')
    if not os.path.exists(os.path.join(ds, 'meta.json')):
        build_dataset(ds)
    folds = os.path.join(work, 'folds.json')
    if not os.path.exists(folds):
        MC.write_json_atomic(folds, E.folds_from_rule(SUBJECTS), overwrite=True)
    design = E.Design(folds)
    ch = os.path.join(work, 'children')
    data = build_children(ds, design, ch) if not os.path.exists(ch) else E.Data(ds, design)
    ph = os.path.join(work, 'phases.npz')
    if not os.path.exists(ph):
        build_phases(ds, ph)
    tree = os.path.join(work, 'runs_%s%s%s' % ('pseudo' if pseudo else 'final', '_k1b' if k1b else '',
                                               '_tamper' if tamper else ''))
    if os.path.exists(tree):
        shutil.rmtree(tree)
    build_runs(tree, ds, design, data, pseudo=pseudo, k1b=k1b, tamper=tamper)
    return dict(dataset=ds, folds=folds, children=ch, phases=ph, runs=tree, selection=os.path.join(tree, 'selection.json'),
                design=design, data=data)


def run_eval(paths, out, mode='--pseudo', extra=(), n_boot=2000):
    cmd = [PY, '-I', '-B', os.path.join(SCRIPTS, 'evaluate_matched.py'), mode, '--runs', paths['runs'], '--folds',
           paths['folds'], '--children', paths['children'], '--dataset', paths['dataset'], '--selection',
           paths['selection'], '--phases', paths['phases'], '--out', out, '--n-boot', str(n_boot), '--w0', '/nonexistent',
           '--ledger', '/nonexistent'] + list(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


# ============================================================================================ second implementation
def loop_rmse(pred, y, subj_of_row, keep_subjects):
    """Plain per-frame loop (no bincount, no vectorised sums): pooled SSE, per-joint SSE and the frame count."""
    sse = [0.0, 0.0, 0.0]
    n = 0
    keep = set(int(s) for s in keep_subjects)
    for i in range(len(y)):
        if int(subj_of_row[i]) not in keep:
            continue
        n += 1
        for j in range(3):
            d = float(pred[i][j]) - float(y[i][j])
            sse[j] += d * d
    return sse, n


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


# ============================================================================================ tests
def test_statistics():
    # bootstrap p-value
    d = np.array([0.8] * 30 + [1.2] * 70)
    check(E.boot_p(d) == min(1.0, 2 * min(0.3, 0.7)), 'bootstrap p = min(1, 2 min(mean(b<=1), mean(b>=1)))')
    check(E.boot_p(np.full(100, 0.9)) == 0.0 and E.p_text(0.0, 10000) == 'p < 0.0002', 'p = 0 printed as p < 2/n_boot')
    # sign test thresholds via math.comb
    s17 = E.sign_test([0.9] * 17 + [1.1] * 5)
    s16 = E.sign_test([0.9] * 16 + [1.1] * 6)
    s11 = E.sign_test([0.9] * 11 + [1.1] * 11)
    check(round(s17['p'], 4) == 0.0169 and round(s16['p'], 4) == 0.0525, 'sign test 17/22 -> 0.0169, 16/22 -> 0.0525',
          '%.6f %.6f' % (s17['p'], s16['p']))
    exact17 = 2 * sum(math.comb(22, i) for i in range(17, 23)) / 2 ** 22
    check(abs(s17['p'] - exact17) < 1e-15 and s11['direction'] == 'tie' and s17['direction'] == 'lower',
          'sign test equals the math.comb formula; 11/11 is a tie')
    # Holm: levels, adjusted p, steps
    h, order = E.holm({'S3': 0.001, 'S4': 0.04, 'S5': 0.012, 'S6': 0.2})
    check(order == ['S3', 'S5', 'S4', 'S6'] and [round(h[c]['level'], 4) for c in order] == [98.75, 98.3333, 97.5, 95.0],
          'Holm order and step levels (m = 4)')
    check(abs(h['S3']['p_holm'] - 0.004) < 1e-12 and abs(h['S5']['p_holm'] - 0.036) < 1e-12 and
          abs(h['S4']['p_holm'] - 0.08) < 1e-12 and abs(h['S6']['p_holm'] - 0.2) < 1e-12, 'Holm-adjusted p values')

    def fam(spec):
        ents = {}
        for cid, (center, p) in spec.items():
            rng = np.random.default_rng(abs(hash(cid)) % 1000)
            ents[cid] = dict(ratio=center, p=p, ci95=None, _draws=dict(w=center * np.exp(rng.normal(0, 0.02, 10000))))
        return ents
    ents = fam({'P1': (0.85, 0.0), 'P2': (0.97, 0.03)})
    summ = E.read_family(ents)
    check(ents['P1']['rejected'] and ents['P1']['holm_level'] == 97.5 and ents['P2']['holm_level'] == 95.0
          and ents['P2']['decision'] == 'nd' and summ['m'] == 2, 'Holm family P: step 1 at 97.5 %, step 2 at 95 %',
          'P2 flags %s' % ents['P2']['flags'])
    ents = fam({'S1': (0.995, 0.0), 'S2': (0.80, 0.0)})
    ents['S1']['_draws']['w'] = 0.995 * np.exp(np.random.default_rng(1).normal(0, 0.01, 10000))
    E.read_family(ents)
    first = min(ents, key=lambda c: ents[c]['holm_step'])
    check(ents[first]['decision'] == 'nd' and any('downgraded' in f for f in ents[first]['flags'])
          and all(not e['rejected'] for e in ents.values()),
          'agreement rule: p rejects but the Holm-level CI covers 1 -> downgraded, Holm stops')
    ents = fam({'S7': (0.9, 0.2), 'S8': (0.95, 0.5)})
    E.read_family(ents)
    check(ents['S7']['holm_level'] == 97.5 and ents['S8']['holm_level'] == 97.5,
          'non-rejected contrasts report the CI at the level of the step where Holm stopped')
    # Amendment M2 Q1 (i): two tied p = 0 contrasts both rejecting at the strictest level of their block (both orders)
    for members in (('P1', 'P2'), ('P2', 'P1')):
        ents = {}
        for cid, center in (('P1', 0.85), ('P2', 0.90)):
            rng = np.random.default_rng({'P1': 31, 'P2': 32}[cid])
            ents[cid] = dict(ratio=center, p=0.0, ci95=None, _draws=dict(w=center * np.exp(rng.normal(0, 0.02, 10000))))
        ents = {c: ents[c] for c in members}
        summ = E.read_family(ents)
        first, second = members
        check(all(ents[c]['holm_step'] == 1 and ents[c]['holm_level'] == 97.5 and ents[c]['rejected']
                  and ents[c]['decision'] == 'lower' and ents[c]['ci_holm'] == E.pct_ci(ents[c]['_draws']['w'], 97.5)
                  for c in members)
              and all(any(f.startswith('tied p with') and 'strictest level' in f for f in ents[c]['flags']) for c in members)
              and ents[first]['tied_p_with'] == [second] and ents[second]['tied_p_with'] == [first]
              and summ['tie_blocks'] == [dict(members=list(members), step=1, level=97.5)]
              and summ['stopped_at_step'] is None,
              'M2 Q1 tie block (%s first): tied p = 0, both members tested at the strictest level (97.5 %%) and both '
              'rejected, flagged "tied p"' % first)
    # Amendment M2 Q1 (ii): a tie block in which one member's CI at the strict level covers 1 stops the whole block and
    # every later contrast (family S-info, m = 4; the covering member first and second in register order)
    for cover in ('S3', 'S4'):
        ents = {}
        spec = {'S3': (0.85, 0.0), 'S4': (0.85, 0.0), 'S5': (0.80, 0.001), 'S6': (0.82, 0.002)}
        spec[cover] = (0.97, 0.0)
        for i, (cid, (center, p)) in enumerate(spec.items()):
            sd = 0.02 if cid == cover else 0.01
            ents[cid] = dict(ratio=center, p=p, ci95=None,
                             _draws=dict(w=center * np.exp(np.random.default_rng(50 + i).normal(0, sd, 10000))))
        lo, hi = E.pct_ci(ents[cover]['_draws']['w'], 98.75)
        other = 'S4' if cover == 'S3' else 'S3'
        olo, ohi = E.pct_ci(ents[other]['_draws']['w'], 98.75)
        summ = E.read_family(ents)
        check(lo < 1 < hi and ohi < 1 and E.pct_ci(ents['S5']['_draws']['w'], 98.75)[1] < 1
              and all(not e['rejected'] and e['decision'] == 'nd' for e in ents.values())
              and all(ents[c]['holm_level'] == 98.75 for c in ents)
              and ents['S3']['holm_step'] == ents['S4']['holm_step'] == 1
              and 'Holm stopped at this downgraded contrast' in ents[cover]['flags']
              and any(f.startswith('not rejected: its tie block stopped at %s' % cover) for f in ents[other]['flags'])
              and all(any(f == 'not tested: Holm stopped at the downgraded contrast %s' % cover for f in ents[c]['flags'])
                      for c in ('S5', 'S6'))
              and summ['stopped_at_step'] == 1 and summ['stop_reason'] == 'downgrade' and summ['stopped_by'] == [cover],
              'M2 Q1 tie block S3/S4 with %s\'s 98.75 %% CI covering 1: the whole block and S5, S6 stop (no rejection; '
              'all CIs at 98.75 %%)' % cover)
    # Amendment M2 Q2: p and the Holm-level CI reject, but the 3-seed ratio lies on the other side of 1 from the CI ->
    # "no detectable difference", flag "point estimate and CI disagree in direction", Holm stops (P2 would reject at 95 %)
    ents = {'P1': dict(ratio=1.02, p=0.0, _draws=dict(w=0.85 * np.exp(np.random.default_rng(41).normal(0, 0.01, 10000)))),
            'P2': dict(ratio=0.80, p=0.001, _draws=dict(w=0.80 * np.exp(np.random.default_rng(42).normal(0, 0.01, 10000))))}
    for c, e in ents.items():
        e['ci95'] = E.pct_ci(e['_draws']['w'], 95.0)
    summ = E.read_family(ents)
    e1 = ents['P1']
    e1.update(sign=dict(direction='lower'), lofo={}, per_seed={0: 1.02, 1: 1.01, 2: 1.03}, ratio_unweighted=None)
    txt = E.reading_text('P1', e1)
    check(e1['decision'] == 'nd' and not e1['rejected'] and e1['ci_holm'][1] < 1 and E.ci_code(e1['ci95']) == 'lower'
          and 'point estimate and CI disagree in direction' in e1['flags']
          and 'Holm stopped at this downgraded contrast' in e1['flags'] and e1.get('direction_disagreement')
          and txt.startswith(E.ND) and E.UNADJ_NOTE not in txt and 'multiplicity' not in txt
          and summ['stop_reason'] == 'downgrade' and summ['stopped_at_step'] == 1
          and not ents['P2']['rejected'] and ents['P2']['holm_level'] == 97.5
          and 'not tested: Holm stopped at the downgraded contrast P1' in ents['P2']['flags'],
          'M2 Q2 direction disagreement: read "no detectable difference" without the multiplicity note, flagged "point '
          'estimate and CI disagree in direction", Holm stops (P2 not rejected)', txt)
    # reading words and 5 % additions
    e = dict(decision='lower', holm_level=97.5, ci_holm=[0.85, 0.94], ci95=[0.86, 0.93], ratio=0.9, sign=dict(direction='lower'),
             lofo={}, per_seed={0: 0.9, 1: 0.91, 2: 0.89}, ratio_unweighted=0.9,
             _draws=dict(w=np.full(100, 0.9), u=np.full(100, 0.9), fold=np.full(100, 0.9)))
    check(E.reading_text('P1', dict(e)) == 'lower RMSE with the physics layer by at least 5 %', 'reading "lower ... by at least 5 %"')
    e2 = dict(e, decision='nd', ci_holm=[0.97, 1.03], ci95=[0.975, 1.02],
              _draws=dict(w=np.linspace(0.97, 1.03, 101), u=np.linspace(0.97, 1.03, 101), fold=np.linspace(0.96, 1.04, 101)))
    check(E.reading_text('S1', e2) == 'no detectable difference; the CI excludes differences larger than 5 % ' + E.S1_NOTE,
          'reading "no detectable difference" + 5 % sentence + S1 parenthesis')
    e3 = dict(e, decision='lower', per_seed={0: 0.9, 1: 1.01, 2: 0.9})
    check(E.reading_text('S7', e3).startswith('smaller degradation with the physics layer') and E.Q_SEED in e3['qualifiers'],
          'S7 substitution and "(not robust across seeds)"')
    e4 = dict(e, decision='nd', ci_holm=[0.9, 1.06], ci95=[0.92, 0.99])
    check(E.UNADJ_NOTE in E.reading_text('S2', e4) and E.S2_NOTE in E.reading_text('S2', dict(e4)),
          'unadjusted-95 % note and S2 parenthesis')
    # seed-and-subject draw by hand
    design = E.Design(_folds_tmp())
    keep = np.ones(22, bool)
    rs = E.Resampler(design, keep, 500, 'subject', seed_draw=True)
    sse = np.random.default_rng(5).random((3, 22, 3))
    X = rs.draw_e(sse, 3)
    sd = MC.seed_draws(500)
    b, s = 17, 9
    f = design.fold_of_subject[s]
    manual = (sse[sd[b, f, 0], s].sum() + sse[sd[b, f, 1], s].sum()) / 2 / 3
    check(abs(X[b, s] - manual) < 1e-15 and np.array_equal(rs.C, E.count_matrix(22, 500)),
          'seed-and-subject draw: row b of the subject matrix, 2 seed indices of the subject\'s fold')
    # seed-draw variance rule: exact enumeration and simulation
    v = np.array([0.3, 1.1, 2.9])
    means = np.array([(v[i] + v[j]) / 2 for i in range(3) for j in range(3)])
    sd_big = MC.seed_draws(10000)[:, 0, :]
    sim = (v[sd_big[:, 0]] + v[sd_big[:, 1]]) / 2
    check(abs(means.var() - v.var(ddof=1) / 3) < 1e-12 and abs(sim.var() / (v.var(ddof=1) / 3) - 1) < 0.05,
          'seed-draw variance = s^2/3 (exact enumeration; simulation ratio %.4f)' % (sim.var() / (v.var(ddof=1) / 3)))
    # fold-cluster draw
    rf = E.Resampler(design, keep, 500, 'fold', seed_draw=False)
    Cf = E.count_matrix(11, 500)
    check(np.array_equal(rf.C, Cf[:, design.fold_of_subject]) and np.array_equal(
        Cf.sum(axis=1), np.full(500, 11.0)) and np.array_equal(
        np.random.default_rng(0).integers(0, 11, (500, 11)), MC.fold_draws(500)),
        'fold-cluster draw: both subjects of a fold get the fold\'s count (default_rng(0) over 11 folds)')
    # BCa: zero acceleration and z0 = 0 -> percentile interval
    draws = np.random.default_rng(2).normal(1.0, 0.05, 20001)
    med = float(np.median(draws))
    ci_b, info = E.bca_ci(draws, med, [1.0 + 0.01 * k for k in (-1, 0, 1)], 95.0)
    ci_p = E.pct_ci(draws, 95.0)
    check(abs(info['a']) < 1e-12 and max(abs(ci_b[0] - ci_p[0]), abs(ci_b[1] - ci_p[1])) < 1e-3,
          'BCa with a = 0 and z0 ~ 0 equals the percentile interval')
    nd = E.NormalDist()
    th = 0.98
    jack = np.array([0.97, 0.99, 1.0, 0.95, 0.98])
    ci_b, info = E.bca_ci(draws, th, jack, 97.5)
    z0 = nd.inv_cdf(float(np.mean(draws < th)))
    dj = jack.mean() - jack
    a = float((dj ** 3).sum() / (6 * (dj ** 2).sum() ** 1.5))
    q = [nd.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (nd.inv_cdf(0.0125), nd.inv_cdf(0.9875))]
    check(abs(ci_b[0] - np.percentile(draws, 100 * q[0])) < 1e-12 and abs(ci_b[1] - np.percentile(draws, 100 * q[1])) < 1e-12,
          'BCa interval = percentiles at Phi(z0 + (z0 + z)/(1 - a(z0 + z)))')


_FOLDS_TMP = []


def _folds_tmp():
    if not _FOLDS_TMP:
        p = os.path.join(tempfile.mkdtemp(prefix='c6folds_'), 'folds.json')
        MC.write_json_atomic(p, E.folds_from_rule(SUBJECTS))
        _FOLDS_TMP.append(p)
    return _FOLDS_TMP[0]


def test_boot_ratio_exact(design):
    import evalcommon as EC
    rng = np.random.default_rng(9)
    s1 = rng.random((3, 22, 3))
    s2 = rng.random((3, 22, 3)) * 1.1
    n = rng.integers(100, 1000, 22).astype(float)
    t1, t2 = E.Term(s1, n, [0, 1, 2], 1), E.Term(s2, n, [0, 1, 2], -1)
    keep = np.ones(22, bool)
    for nb in (1000, 10000):
        rs = E.Resampler(design, keep, nb, 'subject', seed_draw=False)
        b = E.boot_values([t1, t2], rs)
        bu = E.boot_values([t1, t2], rs, unweighted=True)
        ref = EC.boot_ratio(s1.mean(axis=0), s2.mean(axis=0), n, n_boot=nb, seed=0)
        mine = dict(ratio=E.point_value([t1, t2], keep), ci95=E.pct_ci(b, 95.0),
                    ratio_unweighted=E.point_unweighted([t1, t2], keep), ci95_unweighted=E.pct_ci(bu, 95.0))
        ok = all(mine[k] == ref[k] for k in ('ratio', 'ci95', 'ratio_unweighted', 'ci95_unweighted'))
        check(ok, 'subject-only bootstrap == evalcommon.boot_ratio exactly (22 subjects, n_boot %d)' % nb,
              '' if ok else str({k: (mine[k], ref[k]) for k in mine}))


def test_a7(work):
    """C6 A7 reproduction through make_pseudo_tree.py and the fold-aware loader."""
    gates_p = os.path.join(MC.PROJECT, 'camargo_data', 'eval_a7', 'final', 'gates.json')
    a7runs = os.path.join(MC.PROJECT, 'camargo_data', 'lumi_results_a7')
    ds = os.path.join(MC.PROJECT, 'camargo_data', 'dataset_a7')
    folds = os.path.join(MC.BASE, 'data', 'folds.json')
    if not os.path.exists(folds):
        folds = os.path.join(work, 'a7_folds.json')
        MC.write_json_atomic(folds, E.folds_from_rule(json.load(open(os.path.join(ds, 'meta.json')))['subjects']),
                             overwrite=True)
        note = 'folds.json built by the section 3 rule (data/folds.json not yet written)'
    else:
        note = 'data/folds.json'
    d = json.load(open(folds))
    appA = 'AB07 AB15 AB18 AB14 AB28 AB16 AB19 AB24 AB13 AB06 AB20 AB27 AB12 AB21 AB17 AB25 AB08 AB09 AB11 AB10 AB30 AB23'
    perm = [d['subjects'][i] if isinstance(i, int) else i for i in d['permutation']]
    check(' '.join(perm) == appA and [f['test'] for f in d['folds']][0] == ['AB07', 'AB15'],
          'folds permutation equals Appendix A (%s)' % note)
    ch = os.path.join(MC.BASE, 'data', 'folds')
    ch = ch if os.path.exists(os.path.join(ch, 'f00', 'frames.npz')) else os.path.join(work, 'no_children')
    ph = os.path.join(MC.BASE, 'data', 'phases.npz')
    ph = ph if os.path.exists(ph) else '/nonexistent'
    tree = os.path.join(work, 'runs_pseudo_a7')
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'make_pseudo_tree.py'), '--a7-runs', a7runs, '--folds', folds,
                        '--dataset', ds, '--out', tree, '--overwrite'], capture_output=True, text=True)
    check(r.returncode == 0, 'make_pseudo_tree.py', r.stderr[-400:])
    out = os.path.join(work, 'eval_a7')
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'evaluate_matched.py'), '--pseudo', '--a7-procedure',
                        '--n-boot', '1000', '--runs', tree, '--folds', folds, '--dataset', ds, '--children',
                        ch, '--selection', os.path.join(tree, 'selection_pseudo.json'),
                        '--phases', ph, '--w0', '/nonexistent', '--ledger', '/nonexistent', '--out', out,
                        '--overwrite'], capture_output=True, text=True)
    check(r.returncode == 0, 'evaluate_matched.py --pseudo --a7-procedure on the pseudo-A7 tree', r.stderr[-600:])
    if r.returncode != 0:
        return
    ev = json.load(open(os.path.join(out, 'eval_matched.json')))
    g = json.load(open(gates_p))
    for k in ('K3', 'K4'):
        a, b = ev['a7_procedure'][k], g[k]
        dev = max(abs(a['ratio'] - b['ratio']), abs(a['ci95'][0] - b['ci95'][0]), abs(a['ci95'][1] - b['ci95'][1]),
                  abs(a['half_width'] - b['half_width']))
        check(dev <= 1e-9 and a['n_frames'] == b['n_frames'] and a['n_subjects'] == 22,
              'C6 %s reproduced to 1e-9 (ratio, CI, half-width; max deviation %.1e)' % (k, dev))
    # the register's P2 (B/A on ramps) in the pseudo tree is K4's pair under the seed-and-subject bootstrap
    check(abs(ev['register']['P2']['ratio'] - g['K4']['ratio']) < 1e-9, 'register P2 point estimate = K4 ratio (3-seed mean)')
    # exact boot_ratio regression on the per-subject sums of the pseudo tree
    import evalcommon as EC
    z = np.load(os.path.join(out, 'per_subject_sse.npz'))
    arms = list(z['arms'])
    sp = list(z['splits']).index('test_primary')
    sB, sG = z['sse'][arms.index('B'), :, sp], z['sse'][arms.index('G'), :, sp]
    n = z['n'][sp]
    ref = EC.boot_ratio(sB.mean(axis=0), sG.mean(axis=0), n, n_boot=1000, seed=0)
    des = E.Design(folds)
    rs = E.Resampler(des, np.ones(22, bool), 1000, 'subject', seed_draw=False)
    tB, tG = E.Term(sB, n, [0, 1, 2], 1), E.Term(sG, n, [0, 1, 2], -1)
    ci = E.pct_ci(E.boot_values([tB, tG], rs), 95.0)
    check(ci == ref['ci95'] and E.point_value([tB, tG], np.ones(22, bool)) == ref['ratio'],
          'pseudo-A7 subject-only bootstrap == evalcommon.boot_ratio exactly')
    n_ch = sum(1 for v in ev['meta']['children_checked'].values() if v)
    check(True, 'pseudo-A7 run used %d base children (split codes checked against the folds rule) and %s' % (
        n_ch, 'data/phases.npz' if ev['meta']['phases'] else 'no phases'))
    check(ev['meta']['test_files_opened'] > 0 and ev['register']['P1']['estimable'] is False,
          'pseudo tree: P1 not estimable (no GB arm), test files read only from the marked tree')
    # second implementation on the A7 validation split (A7 B and G, seed 0; validation data)
    data = E.Data(ds, des)
    vidx = np.flatnonzero(data.usable & (data.fr['split'] == 1))
    y = data.gather('Y', vidx)
    subj = des.lut[data.fr['subj'][vidx].astype(np.int64)]
    vals = {}
    for arm, src in (('B', 'B_h512_d3_lr1e-3_s0'), ('G', 'G_c128_L4_lr1e-3_s0')):
        idx = np.load(os.path.join(a7runs, src, 'idx_val.npy'))
        pred = np.load(os.path.join(a7runs, src, 'pred_val.npy')).astype(np.float64)
        assert np.array_equal(idx.astype(np.int64), vidx)
        e2 = (pred - y) ** 2
        sse = np.stack([np.bincount(subj, weights=e2[:, j], minlength=22) for j in range(3)], axis=1)[None]
        nn = np.bincount(subj, minlength=22).astype(float)
        vals[arm] = (E.Term(sse, nn, [0]), E.Term(sse[..., [1]], nn, [0]), pred)
    keep = vals['B'][0].n > 0
    ratio_vec = E.point_value([vals['B'][0], E.Term(vals['G'][0].sse, vals['G'][0].n, [0], -1)], keep)
    rm_vec = E.point_value([vals['B'][0]], keep)
    knee_vec = E.point_value([vals['B'][1]], keep)
    keep_s = np.flatnonzero(keep)
    sB, nB = loop_rmse(vals['B'][2].tolist(), y.tolist(), subj.tolist(), keep_s)
    sG, _ = loop_rmse(vals['G'][2].tolist(), y.tolist(), subj.tolist(), keep_s)
    rm_loop = math.sqrt(sum(sB) / (3 * nB))
    ratio_loop = math.sqrt(sum(sB) / sum(sG))
    knee_loop = math.sqrt(sB[1] / nB)
    dev = max(rel(rm_vec, rm_loop), rel(ratio_vec, ratio_loop), rel(knee_vec, knee_loop))
    check(dev < 1e-10, 'second implementation (plain loop) on the A7 validation split: pooled, knee RMSE and B/G ratio '
                       'agree (max rel. dev %.1e)' % dev)


def test_synthetic(work):
    P = build_synthetic(os.path.join(work, 'syn'))
    out = os.path.join(work, 'syn_eval')
    r = run_eval(P, out, extra=['--overwrite'])
    ok = check(r.returncode == 0, 'evaluate_matched.py --pseudo on the synthetic tree', (r.stderr or r.stdout)[-1500:])
    if not ok:
        return P, None
    ev = json.load(open(os.path.join(out, 'eval_matched.json')))
    R = ev['register']
    # planted P1 ratio: direct computation from the generated files (second implementation, plain loop)
    Y = np.load(os.path.join(P['dataset'], 'Y.npy')).astype(np.float64)
    sums = {}
    for arm in ('GB', 'G'):
        sse_seed = []
        for s in (0, 1, 2):
            tot = [0.0, 0.0, 0.0]
            for f in range(11):
                name = MC.run_name_main(f, arm, MC.grid_of(arm)[0][0], s)
                rd = os.path.join(P['runs'], 'stage', name)
                idx = np.load(os.path.join(rd, 'idx_test_primary.npy'))
                pred = np.load(os.path.join(rd, 'pred_test_primary.npy')).astype(np.float64)
                yy = Y[idx]
                for i in range(len(idx)):
                    for j in range(3):
                        dd = pred[i, j] - yy[i, j]
                        tot[j] += dd * dd
            sse_seed.append(tot)
        sums[arm] = np.mean(np.array(sse_seed), axis=0)
    loop_ratio = math.sqrt(sums['GB'].sum() / sums['G'].sum())
    check(rel(R['P1']['ratio'], loop_ratio) < 1e-10, 'second implementation (plain loop) on synthetic data: P1 ratio agrees',
          '%.3e' % rel(R['P1']['ratio'], loop_ratio))
    n_tp = sum(len(np.load(os.path.join(P['runs'], 'stage', MC.run_name_main(f, 'G', 'c64_L4_lr1e-3', 0),
                                        'idx_test_primary.npy'))) for f in range(11))
    rmse_loop = math.sqrt(sums['G'].sum() / (3 * n_tp))
    check(rel(R['P1']['rmse_y']['test_primary']['rmse'], rmse_loop) < 1e-10 and
          rel(R['P1']['joint_rmse_y']['test_primary'][2], math.sqrt(sums['G'][2] / n_tp)) < 1e-10,
          'second implementation on synthetic data: pooled and ankle RMSE of G agree')
    check(abs(R['P1']['ratio'] - 0.8) < 0.03 and R['P1']['ci_holm'][0] < 0.8 < R['P1']['ci_holm'][1] * 1.05
          and R['P1']['decision'] == 'lower' and R['P1']['reading'].startswith('lower RMSE with the physics layer'),
          'planted ratio 0.8 recovered and read "lower" (P1 %.4f, reading: %s)' % (R['P1']['ratio'], R['P1']['reading']))
    check(R['P2']['decision'] == 'nd' and R['P2']['reading'].startswith(E.ND),
          'null contrast P2 read "no detectable difference" (ratio %.4f)' % R['P2']['ratio'])
    lv = {c: R[c]['holm_level'] for c in ('P1', 'P2')}
    check(sorted(lv.values()) == [95.0, 97.5] and R['P1']['holm_step'] == 1, 'register Holm levels in family P (%s)' % lv)
    check(ev['families']['S-info']['m'] == 4 and abs(ev['families']['S-info']['levels'][0] - 98.75) < 1e-12
          and ev['families']['S-stairs']['levels'] == [97.5, 95.0], 'families S-info (m 4, 98.75 %) and S-stairs (97.5, 95)')
    check(all(R[c]['family'] == MC.FAMILY_OF[c] and R[c]['label'].startswith(MC.LABELS[c]) for c in MC.CONTRAST_ORDER),
          'register families and labels')
    check(R['S5']['seed_mode'] == 'draw' and 'g' in R['P1']['robust'] and 'g' not in R['S1']['robust'],
          'BCa (g) for P1/P2 only; seed-and-subject draw for S5 at T0')
    check(ev['V']['V2']['estimable'] and ev['V']['V2']['reading'].endswith('(descriptive)'), 'V2 read descriptively')
    check(ev['wrench']['available'].get('GB') and ev['wrench']['available'].get('B') and
          any(k.startswith('GB|stair ascent|SS1') for k in ev['wrench']['cells']), 'wrench cells by phase (B, GB)')
    c = ev['wrench']['cells'].get('GB|stair ascent|SS1')
    ok = c and all(abs(c['sse_eF'][j] + c['sse_eM'][j] + c['cross2'][j] - c['sse_e'][j]) <= 1e-9 * max(1, c['sse_e'][j])
                   for j in range(3))
    check(bool(ok), 'exact decomposition SSE(e_F) + SSE(e_M) + 2 sum(e_F e_M) = SSE(e_tau)')
    ex = ev['wrench']['excess'].get('GB-G|stair ascent')
    check(ex is not None and 'SS1' in ex['phases'] and 'excess_mse_per_row' in ex['phases']['SS1'],
          'excess MSE per row by phase with dSSE CI')
    check(ev['question']['ramp_statement']['row'] == 'nd|lower' and 'pre-spec level' in ev['question']['ramp_statement']['text'],
          'decision table row "no detectable difference | lower" (mirror row)')
    check(ev['question']['qualifiers']['P1'] and 'not separable' in ' '.join(ev['question']['qualifiers']['P1'])
          or 'attributed' in ' '.join(ev['question']['qualifiers']['P1']), 'qualifier 1 attached to the P1 "lower" reading')
    check(ev['k5b']['A']['first_check'] == 6 and ev['meta']['test_files_opened'] > 0, 'K5b counts from metrics.json')
    test_bootstrap_independent(P, R['P1'], n_boot=2000)
    # section 10 item 4: excess MSE per row = dSSE / n; shares only for phase rows, defined from the phases' signs
    exc = ev['wrench']['excess']
    per_row = all(abs(r['excess_mse_per_row'] - r['dSSE'] / r['n']) <= 1e-12 * max(1.0, abs(r['dSSE'] / r['n']))
                  for e in exc.values() for r in e['phases'].values())
    check(bool(exc) and per_row, 'excess MSE per row = dSSE_phase / n_phase on every row (section 10 item 4)')
    rule_ok = True
    for e in exc.values():
        ph = [r for r in e['phases'].values() if r['is_phase']]
        signs = {np.sign(r['dSSE']) for r in ph if r['dSSE'] != 0}
        lo, hi = e['total']['ci95']
        want = (lo > 0 or hi < 0) and len(signs) <= 1
        rule_ok &= e['share_defined'] == want
        rule_ok &= all(r['share_of_total_dSSE'] is None for r in e['phases'].values() if not r['is_phase'])
        rule_ok &= {n for n, r in e['phases'].items() if not r['is_phase']} >= {'stance', 'swing'}
    check(rule_ok, 'share of the total dSSE: defined from the phase rows only (thirds and stance/swing aggregates '
                   'excluded, no share for them)')
    t9 = ev['tables']['T9']
    vst = [e for k, e in ev['V'].items() if k.endswith('_stairs') and e.get('estimable')]
    n_sec10 = (sum(1 for e in exc.values() for r in e['phases'].values() if r['dSSE_ci95'][0] is not None)
               + sum(1 for e in exc.values() if e['total']['ci95'][0] is not None)
               + sum(1 for k, h in ev['wrench']['hypotheses'].items() if k.startswith('HW2|') and (h.get('ci95') or [None])[0]
                     is not None))
    n_listed = (sum(1 for e in ev['exploratory'].values() if e.get('estimable')) + len(vst)
                + len(ev['diversity'].get('R_div', {})) + len(ev['diversity'].get('R_vol', {}))
                + len(ev['tables']['T5']) + len(ev['tables']['T4']) + n_sec10)
    # Amendment M2 Q3: the absolute-RMSE CIs, each distinct CI once (from the JSON, independently of t9())
    fin2 = lambda d: bool(d) and all(v is not None and math.isfinite(v) for v in (d.get('ci95') or [None, None]))  # noqa: E731
    n_t3 = sum(1 for row in ev['tables']['T3'].values() for part in ('pooled', 'hip', 'knee', 'ankle') if fin2(row.get(part)))
    n_cells = sum(1 for d in ev['tables']['T3_cells'].values() if fin2(d))
    n_div = sum(1 for d in ev['diversity'].get('rmse', {}).values() if fin2(d))
    t3name = {'test_level': 'ID', 'test_primary': 'ramps all', 'test_secondary': 'stairs all'}
    t2_extra = set()
    for cid, e in ev['register'].items():
        if not e.get('estimable'):
            continue
        for side, arm in zip(('x', 'y'), e['arms']):
            for sp, d in (e.get('rmse_' + side) or {}).items():
                ref = (ev['tables']['T3'].get('%s|%s' % (arm, t3name[sp])) or {}).get('pooled') or {}
                if fin2(d) and not (ref.get('rmse') == d['rmse'] and ref.get('ci95') == d['ci95']):
                    t2_extra.add((arm, sp, d['rmse'], tuple(d['ci95'])))
    n_abs = n_t3 + n_cells + n_div + len(t2_extra)
    check(vst and all(e['reading'].endswith('(exploratory)') for e in vst) and t9['n_exploratory_ci'] == n_listed + n_abs
          and n_sec10 > 0 and t9['n_section10_ci'] == n_sec10 and t9['n_absolute_rmse_ci'] == n_abs
          and sum(t9['n_absolute_rmse_ci_by_kind'].values()) == n_abs and n_t3 > 0 and n_cells > 0 and n_div > 0
          and all(k in t9['note'] for k in t9['n_absolute_rmse_ci_by_kind']) and 'Amendment M2 Q3' in t9['note'],
          'T9 N counts the V stairs CIs (%d, read "(exploratory)"), the %d section 10 CIs (dSSE, HW2) and, by Amendment '
          'M2 Q3, %d distinct absolute-RMSE CIs (T3 %d, F1/F2 cells %d, T6 %d, T2 not in T3 %d), listed by kind; N = %d'
          % (len(vst), n_sec10, n_abs, n_t3, n_cells, n_div, len(t2_extra), t9['n_exploratory_ci']))
    # exploratory diversity quantities: the subject bootstrap (seed 1 only, no seed draw), fold-cluster as sensitivity
    v1s = ev['V']['V2_stairs']
    rd = ev['diversity']['R_div']
    check(v1s['label'] == 'exploratory (seed 1 only)' and v1s['ci95'] == v1s['ci95_subject']
          and v1s['reading'].split(' (')[0] == {'lower': 'lower', 'higher': 'higher', 'nd': E.ND}[E.ci_code(v1s['ci95'])]
          and all(d['ci95'] == d['ci95_subject'] and d['label'] == 'exploratory (seed 1 only)' for d in rd.values())
          and all('ci95' in c and 'ci95_fold' in c for c in ev['diversity']['rmse'].values()),
          'V stairs, R_div/R_vol and the diversity curves read from the subject bootstrap (seed 1 only), fold CI kept')
    # seed-0-only quantities are labelled (9.1): A@B and G@GB in T3, T4, T5
    check(ev['tables']['T3']['A@B|ID']['label'] == 'exploratory (seed 0 only)'
          and ev['tables']['T3']['A|ID']['label'] == 'exploratory'
          and all(v['label'].endswith('(seed 0 only)') for k, v in ev['tables']['T4'].items() if k.startswith(('A@B|', 'G@GB|')))
          and all(v['label'].endswith('(seed 0 only)') for k, v in ev['tables']['T5'].items() if k.startswith(('A@B|', 'G@GB|'))),
          'seed-0-only rows labelled "seed 0 only" in T3, T4 and T5 (A@B, G@GB)')
    check(R['P1']['frames'] == 'ramps, 22 unseen subjects', 'frames label carries the kept subject count')
    # S5 under T4: seed 0 only on both sides
    out4 = os.path.join(work, 'syn_eval_t4')
    r = run_eval(P, out4, extra=['--overwrite', '--tier', 'T4'], n_boot=500)
    if check(r.returncode == 0, 'evaluator with --tier T4', r.stderr[-800:]):
        ev4 = json.load(open(os.path.join(out4, 'eval_matched.json')))
        check(ev4['register']['S5']['seed_mode'] == 'seed0' and '(seed 0 only)' in ev4['register']['S5']['label'],
              'tier T4: S5 is a seed-0 contrast on both sides, labelled')
        check(ev4['tables']['T3']['GS|ID']['label'] == 'exploratory (seed 0 only)'
              and all(v['label'].endswith('(seed 0 only)') for k, v in ev4['tables']['T5'].items() if k.startswith('GS-G|')),
              'tier T4: GS rows of T3 and the GS-G slope differences labelled "seed 0 only"')
    # plots and report on the synthetic evaluation
    figs = os.path.join(work, 'syn_figures')
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'plots_matched.py'), '--eval', os.path.join(out, 'eval_matched.json'),
                        '--out', figs, '--overwrite'], capture_output=True, text=True)
    check(r.returncode == 0 and all(os.path.exists(os.path.join(figs, 'F%d.png' % i)) for i in range(1, 11)),
          'plots_matched.py writes F1-F10', r.stderr[-800:])
    rep = os.path.join(work, 'syn_report', 'REPORT_matched.md')
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'make_report_matched.py'), '--eval',
                        os.path.join(out, 'eval_matched.json'), '--figures', figs, '--out', rep, '--overwrite'],
                       capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(rep)
    check(ok, 'make_report_matched.py writes the report', (r.stderr or r.stdout)[-1500:])
    figj = json.load(open(os.path.join(figs, 'figures.json')))
    check(all(c['caption'].startswith('[PSEUDO / SYNTHETIC') for c in figj['figures'].values()),
          'figures of a non-final evaluation are marked "PSEUDO / SYNTHETIC" (image and caption)')
    test_output_guards(work, os.path.join(out, 'eval_matched.json'), figs)
    if ok:
        import reportcommon as RC
        text = open(rep).read()
        check(all(s_ in text for s_ in ('not independent confirmation', 'were known when P1, S1, S7 and S9 were written',
                                        'unblinded A7 test sums', 'do not train on', 'beyond the 22 healthy adults',
                                        'K4 flagged folds', 'Pre-spec hash record', 'K1a record', 'R_ij'))
              and 'pre-specification' not in text.lower(),
              'report carries the X1/X6/X7/X8/X9 statements and records, and R_ij in T7')
        hits = RC.scan(text)
        check(not hits and 'pre-spec (primary), blind' in text and 'pre-specified' not in text.lower(),
              'wording scan of the report: 0 hits (%d patterns)' % len(RC.WORDING_PATTERNS))
        check(all(os.path.exists(os.path.join(os.path.dirname(rep), 'tables', 'T%d.csv' % i)) for i in range(1, 10)),
              'tables T1-T9 written as CSV + Markdown')
    # K1b: GB killed -> P1, S1, S3, S7, S9 removed; families reduced
    Pk = build_synthetic(os.path.join(work, 'syn'), k1b=True)
    outk = os.path.join(work, 'syn_eval_k1b')
    r = run_eval(Pk, outk, extra=['--overwrite'], n_boot=500)
    if check(r.returncode == 0, 'evaluator after a K1b kill', r.stderr[-800:]):
        ek = json.load(open(os.path.join(outk, 'eval_matched.json')))
        F = ek['families']
        check(F['P']['m'] == 1 and F['P']['levels'] == [95.0] and F['S-info']['m'] == 3 and
              abs(F['S-info']['levels'][0] - (100 - 5 / 3)) < 1e-9 and F['S-shift']['m'] == 2 and F['S-stairs']['m'] == 1
              and all(not ek['register'][c]['estimable'] for c in MC.K1B_REMOVED)
              and not ek['V']['V1']['estimable'] and ek['V']['V2']['estimable']
              and ek['V']['V1']['reading'].startswith('not estimated') and ek['V']['V3']['reading'].startswith('not estimated'),
              'K1b removal: P {P2} 95 %, S-stairs {S2}, S-info m 3 (98.33 %), S-shift m 2; V1, V3 "not estimated", V2 kept')
    return P, out


def test_output_guards(work, eval_json, figs):
    """plots_matched.py and make_report_matched.py refuse to write a non-final evaluation into exp_revision/matched/
    results.  Tested in-process against a stand-in MATCHED root under the work directory, so a broken guard can never
    write into the real results/."""
    import plots_matched as PM
    import make_report_matched as MR
    fake = os.path.join(work, 'fake_matched')
    os.makedirs(os.path.join(fake, 'results'), exist_ok=True)
    saved = MC.MATCHED
    MC.MATCHED = fake
    try:
        tgt_f = os.path.join(fake, 'results', 'figures')
        rc_f = PM.main(['--eval', eval_json, '--out', tgt_f])
        tgt_r = os.path.join(fake, 'results', 'REPORT_matched.md')
        rc_r = MR.main(['--eval', eval_json, '--figures', figs, '--out', tgt_r])
    finally:
        MC.MATCHED = saved
    check(rc_f == 2 and rc_r == 2 and not os.path.exists(tgt_f) and not os.path.exists(tgt_r)
          and not os.path.exists(os.path.join(fake, 'results', 'tables')),
          'plots and report refuse a non-final evaluation inside exp_revision/matched/results (nothing written)')


def _subject_sse(P, arm, cid, split, seeds=(0, 1, 2)):
    """(n_seeds, 22) squared-error sums over the 3 joints per subject and (22,) frame counts, by a plain loop over the
    rows of the run files (second implementation; no bincount)."""
    Y = np.load(os.path.join(P['dataset'], 'Y.npy')).astype(np.float64)
    lut = P['design'].lut
    subj = P['data'].fr['subj']
    sse = np.zeros((len(seeds), 22))
    n = np.zeros(22)
    for si, s in enumerate(seeds):
        for f in range(MC.N_FOLDS):
            rd = os.path.join(P['runs'], 'stage', MC.run_name_main(f, arm, cid, s))
            idx = np.load(os.path.join(rd, 'idx_%s.npy' % split))
            pred = np.load(os.path.join(rd, 'pred_%s.npy' % split)).astype(np.float64)
            for i in range(len(idx)):
                j = int(lut[int(subj[idx[i]])])
                t = 0.0
                for c in range(3):
                    d = pred[i, c] - Y[idx[i], c]
                    t += d * d
                sse[si, j] += t
                if si == 0:
                    n[j] += 1
    return sse, n


def _manual_draws(ex, ey, n, fold_of, keep_idx, n_boot):
    """Plain-loop seed-and-subject, unweighted and fold-cluster bootstrap draws of sqrt(sum X / sum Y)."""
    k = len(keep_idx)
    D = np.random.default_rng(0).integers(0, k, (n_boot, k))
    SD = np.random.default_rng(1).integers(0, 3, (n_boot, 11, 2))
    kept_folds = sorted({int(fold_of[j]) for j in keep_idx})
    DF = np.random.default_rng(0).integers(0, len(kept_folds), (n_boot, len(kept_folds)))
    mx, my = ex.mean(axis=0), ey.mean(axis=0)
    w, u, fc = [], [], []
    for r in range(n_boot):
        nx = ny = ux = uy = 0.0
        for q in D[r]:
            j = keep_idx[q]
            f = int(fold_of[j])
            a = (ex[SD[r, f, 0], j] + ex[SD[r, f, 1], j]) / 2.0
            b = (ey[SD[r, f, 0], j] + ey[SD[r, f, 1], j]) / 2.0
            nx += a
            ny += b
            ux += a / n[j]
            uy += b / n[j]
        w.append(math.sqrt(nx / ny))
        u.append(math.sqrt(ux / uy))
        sx = sy = 0.0
        for q in DF[r]:
            f = kept_folds[q]
            for j in keep_idx:
                if int(fold_of[j]) == f:
                    sx += mx[j]
                    sy += my[j]
        fc.append(math.sqrt(sx / sy))
    return np.array(w), np.array(u), np.array(fc)


def test_bootstrap_independent(P, e, n_boot):
    """P1 of the synthetic run: the seed-and-subject CI and p, the unweighted and fold-cluster CIs, the per-seed ratios
    and the BCa interval against an independent plain-loop bootstrap (common random numbers: both arms use the same
    subject row and the same 2 seed indices of each fold in every draw)."""
    ex, n = _subject_sse(P, 'GB', MC.grid_of('GB')[0][0], 'test_primary')
    ey, _ = _subject_sse(P, 'G', MC.grid_of('G')[0][0], 'test_primary')
    fold_of = P['design'].fold_of_subject
    keep = list(range(22))
    w, u, fc = _manual_draws(ex, ey, n, fold_of, keep, n_boot)
    lvl = e['holm_level']
    a = (100.0 - lvl) / 2.0

    def close(x, y, tol=1e-9):
        return all(abs(p - q) <= tol * max(1.0, abs(q)) for p, q in zip(x, y))
    point = math.sqrt(ex.mean(axis=0).sum() / ey.mean(axis=0).sum())
    pm = min(1.0, 2 * min(float(np.mean(w <= 1)), float(np.mean(w >= 1))))
    check(close([e['ratio']], [point]) and close(e['ci95'], np.percentile(w, [2.5, 97.5]))
          and close(e['ci_holm'], np.percentile(w, [a, 100 - a])) and abs(e['p'] - pm) < 1e-12,
          'P1 seed-and-subject bootstrap (ratio, 95 %% and %.4g %% CI, p) = plain loop with common random numbers' % lvl,
          'eval %s vs %s' % (e['ci_holm'], np.percentile(w, [a, 100 - a]).tolist()))
    check(close(e['robust']['d']['ci_unweighted'], np.percentile(u, [a, 100 - a]))
          and close([e['ratio_unweighted']], [math.sqrt(np.mean(ex.mean(0) / n) / np.mean(ey.mean(0) / n))]),
          'P1 unweighted ratio and its CI (d) = plain loop')
    check(close(e['robust']['a']['ci_fold'], np.percentile(fc, [a, 100 - a])), 'P1 fold-cluster CI (a) = plain loop')
    ps = {str(s): math.sqrt(ex[s].sum() / ey[s].sum()) for s in range(3)}
    check(all(abs(e['robust']['f']['per_seed'][k] - v) <= 1e-12 for k, v in ps.items()), 'P1 per-seed ratios (f)')
    nd = E.NormalDist()
    mx, my = ex.mean(0), ey.mean(0)
    jack = np.array([math.sqrt((mx.sum() - mx[i]) / (my.sum() - my[i])) for i in range(22)])
    prop = float(np.mean(w < point) + 0.5 * np.mean(w == point))
    z0 = nd.inv_cdf(prop)
    dj = jack.mean() - jack
    acc = float((dj ** 3).sum() / (6 * (dj ** 2).sum() ** 1.5))
    al = (100.0 - lvl) / 100.0
    qs = [nd.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))) for z in (nd.inv_cdf(al / 2), nd.inv_cdf(1 - al / 2))]
    check(close(e['robust']['g']['ci_bca'], [np.percentile(w, 100 * q) for q in qs]), 'P1 BCa interval (g) = plain loop')
    hw = (e['ci95'][1] - e['ci95'][0]) / 2
    seed_spread = max(ps.values()) - min(ps.values())
    check(hw > 0.005 and seed_spread > 0.002, 'synthetic tree is not degenerate: P1 95 %% CI half-width %.4f, per-seed '
          'ratio range %.4f' % (hw, seed_spread))
    # common random numbers matter: drawing the seed indices independently for the two arms changes the interval
    SD2 = np.random.default_rng(99).integers(0, 3, (n_boot, 11, 2))
    D = np.random.default_rng(0).integers(0, 22, (n_boot, 22))
    SD = np.random.default_rng(1).integers(0, 3, (n_boot, 11, 2))
    w2 = []
    for r in range(n_boot):
        nx = ny = 0.0
        for j in D[r]:
            f = int(fold_of[j])
            nx += (ex[SD[r, f, 0], j] + ex[SD[r, f, 1], j]) / 2
            ny += (ey[SD2[r, f, 0], j] + ey[SD2[r, f, 1], j]) / 2
        w2.append(math.sqrt(nx / ny))
    check(not close(e['ci95'], np.percentile(w2, [2.5, 97.5]), 1e-6),
          'the check distinguishes broken common random numbers (independent seed draws per arm give another CI)')


def _ev_inproc(P, out, mode='final', selection=None, tier='T0', n_boot=500, steps=('load_all', 'register')):
    """evaluate_matched.Evaluator in-process on a synthetic non-pseudo tree (fresh --out; unblind record with the
    current code-freeze-2 hashes)."""
    os.makedirs(out, exist_ok=True)
    rec = os.path.join(out, 'unblind_record.json')
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier=tier, k_events={}, code_sha256={
        f: MC.sha256_file(os.path.join(SCRIPTS, f)) for f in ('evaluate_matched.py', 'matched_common.py')}),
        overwrite=True)
    a = argparse.Namespace(runs=P['runs'], folds=P['folds'], children=P['children'], dataset=P['dataset'],
                           selection=selection or P['selection'], phases=P['phases'], w0='/nonexistent',
                           ledger='/nonexistent', tier=None, val_only=mode == 'val-only', pseudo=mode == 'pseudo',
                           final=mode == 'final', unblind=rec, n_boot=n_boot, a7_procedure=False,
                           out=os.path.join(out, 'eval'), overwrite=False)
    ev = E.Evaluator(a)
    ev.plan()
    for st in steps:
        getattr(ev, st)()
    return ev


def test_k3_and_incomplete(work):
    """K3 drops and kills, and incomplete runs, on a synthetic non-pseudo tree in --final (and --val-only) mode: a
    dropped fold removes its 2 subjects from both arms and redraws the matrix over the remaining k; fewer than 18 kept
    subjects removes the contrast before Holm; 3 failed folds kill an arm; a numerically failed stage-2 run is a K3 drop;
    an incomplete run (no done.txt) stops --final and is never counted as a K3 event."""
    P = build_synthetic(os.path.join(work, 'syn'), pseudo=False)
    base_sel = json.load(open(P['selection']))
    cnt = [0]

    def sel_with(k3):
        cnt[0] += 1
        p = os.path.join(work, 'k3sel_%d.json' % cnt[0])
        MC.write_json_atomic(p, dict(base_sel, k3=k3), overwrite=True)
        return p

    def out():
        cnt[0] += 1
        return os.path.join(work, 'k3eval_%d' % cnt[0])
    design = P['design']
    # (i) one dropped fold of A: P2 over 20 subjects, matrix default_rng(0).integers(0, 20, ...)
    ev = _ev_inproc(P, out(), selection=sel_with({'A': [3]}), n_boot=400)
    e = ev.reg['P2']
    keep = [j for j in range(22) if design.fold_of_subject[j] != 3]
    ex, n = _subject_sse(P, 'B', 'h512_d3_lr1e-3', 'test_primary')
    ey, _ = _subject_sse(P, 'A', MC.grid_of('A')[0][0], 'test_primary')
    w, _, _ = _manual_draws(ex, ey, n, design.fold_of_subject, keep, 400)
    lvl = e['holm_level']
    a = (100.0 - lvl) / 2
    man = np.percentile(w, [a, 100 - a])
    check(e['n_subjects'] == 20 and sorted(e['subjects_dropped']) == sorted(design.subjects[i] for i in design.test[3])
          and max(abs(e['ci_holm'][i] - man[i]) for i in range(2)) < 1e-9 and ev.reg['P1']['n_subjects'] == 22,
          'K3 drop of one A fold: P2 over 20 subjects (both arms), CI = plain loop over default_rng(0).integers(0, 20)')
    # (ii) drops in two arms leave 16 < 18 subjects: P2 removed before Holm, family P m = 1
    ev = _ev_inproc(P, out(), selection=sel_with({'A': [3, 7], 'B': [5]}), n_boot=300)
    check(not ev.reg['P2']['estimable'] and 'fewer than 18' in ev.reg['P2']['removed_reason'] and ev.fams['P']['m'] == 1
          and ev.reg['P1']['holm_level'] == 95.0 and 'P2' in ev.fams['P']['removed'],
          'K3 drops leaving 16 subjects: P2 removed before Holm; P is P1 alone at 95 %')
    # (iii) 3 failed folds kill G: P1, S1, S5, S7, S9 not estimable
    ev = _ev_inproc(P, out(), selection=sel_with({'G': [1, 2, 4]}), n_boot=300)
    check('G' in ev.killed and all(not ev.reg[c]['estimable'] for c in ('P1', 'S1', 'S5', 'S7', 'S9'))
          and ev.fams['P']['m'] == 1 and 'K3' in ev.reg['P1']['removed_reason'],
          'K3 kill at 3 folds: G killed, its contrasts leave their families before Holm')
    # (i-b) a K3 drop of one B fold: the section 10 cells count and average the rows of the kept subjects only
    ev = _ev_inproc(P, out(), selection=sel_with({'B': [5]}), n_boot=200, steps=('load_all', 'wrench'))
    o = ev.data.get_oof('test_secondary')
    kept = ev.keep_for(('B',))
    asc = ev.groups_dir('test_secondary', 'ascent')
    m = kept[o.subj] & np.isin(o.group, asc) & (o.phase == E.PHASE_NAMES.index('SS1'))
    c = ev.wr['cells']['B|stair ascent|SS1']
    wbw = ev.data.gather('w_bw', o.rows[m])
    check(int(kept.sum()) == 20 and c['n'] == int(m.sum()) and
          max(abs(c['mean_w_bw'][j] - wbw[:, j].mean()) for j in range(6)) < 1e-12,
          'K3 drop of a B fold: wrench cell rows (%d) and mean w_bw over the kept subjects only' % int(m.sum()))
    # (iv) a numerically failed stage-2 run (non-finite selection_metric) is a K3 drop of its fold
    cid = MC.grid_of('G')[0][0]
    mp = os.path.join(P['runs'], 'stage', MC.run_name_main(4, 'G', cid, 2), 'metrics.json')
    keepm = open(mp).read()
    m = json.loads(keepm)
    m['selection_metric'] = float('nan')
    with open(mp, 'w') as fh:
        json.dump(m, fh)
    try:
        ev = _ev_inproc(P, out(), n_boot=300)
        check(ev.k3_failed['G'] == [4] and 'G' not in ev.killed and ev.reg['P1']['n_subjects'] == 20,
              'a numerically failed stage-2 run is a K3 drop (fold 4 of G; P1 over 20 subjects)')
    finally:
        with open(mp, 'w') as fh:
            fh.write(keepm)
    # (v) incomplete runs: --final refuses before any test file is read; --val-only reports them, no K3 count
    dones = [os.path.join(P['runs'], 'stage', MC.run_name_main(f, 'G', cid, 2), 'done.txt') for f in (4, 5, 6)]
    for d in dones:
        os.rename(d, d + '.away')
    try:
        o = out()
        try:
            _ev_inproc(P, o, n_boot=200)
            check(False, '--final refuses incomplete runs')
        except E.Refused as ex_:
            check('incomplete' in str(ex_) and not os.path.exists(os.path.join(o, 'eval', 'first_test_read_utc.txt')),
                  '--final refuses while planned runs are incomplete (no stamp written, nothing read)')
        ev = _ev_inproc(P, out(), mode='val-only', n_boot=200, steps=())
        check('G' not in ev.killed and ev.k3_failed['G'] == [] and ev.avail['G']['state'][4] == 'incomplete'
              and any('not a K3 event' in x for x in ev.notes),
              '--val-only: 3 incomplete G folds are reported as incomplete and never counted as K3 (G not killed)')
    finally:
        for d in dones:
            os.rename(d + '.away', d)
    # (v-b) --final preflight: a needed run without its test files, a tree without any test prediction, an incomplete
    # or missing diversity cell, a B run without its wrench files -> refused before any test file is read (no stamp)
    def moved(paths, case):
        for p_ in paths:
            os.rename(p_, p_ + '.away')
        try:
            o = out()
            try:
                _ev_inproc(P, o, n_boot=200, steps=('load_all',))
                check(False, '--final preflight refuses: %s' % case)
            except E.Refused as ex_:
                check(not os.path.exists(os.path.join(o, 'eval', 'first_test_read_utc.txt')),
                      '--final preflight refuses before any test read (no stamp): %s' % case, str(ex_)[:160])
        finally:
            for p_ in paths:
                os.rename(p_ + '.away', p_)
    stage = os.path.join(P['runs'], 'stage')
    g2 = os.path.join(stage, MC.run_name_main(5, 'G', cid, 2))
    moved([os.path.join(g2, 'pred_%s.npy' % sp) for sp in E.TEST_SPLITS], 'one main run without pred_test*')
    allpred = [os.path.join(stage, d, fn) for d in sorted(os.listdir(stage)) for fn in sorted(os.listdir(os.path.join(stage, d)))
               if fn.startswith(('pred_test', 'wrench_test'))]
    moved(allpred, 'no test prediction in the tree')
    a_cfg = base_sel['folds']['03']['A']['config_id']
    moved([os.path.join(stage, MC.run_name_div(3, 'A', a_cfg, 'k2V'), 'done.txt')], 'an incomplete MLP diversity cell')
    moved([os.path.join(stage, MC.run_name_div(4, 'A', a_cfg, 'k4V'))], 'a missing MLP diversity cell')
    moved([os.path.join(stage, MC.run_name_main(6, 'B', 'h512_d3_lr1e-3', 0), 'wrench_test_secondary.npy')],
          'a B run without wrench_test_secondary.npy')
    moved([os.path.join(stage, MC.run_name_main(2, 'D', MC.grid_of('D')[1][0], 0), 'pred_test_primary.npy')],
          'a stage-1 per-config run without pred_test_primary.npy')
    # the same absent diversity cell in --val-only is named in the notes (no refusal)
    dd = os.path.join(stage, MC.run_name_div(4, 'A', a_cfg, 'k4V'))
    os.rename(dd, dd + '.away')
    try:
        ev = _ev_inproc(P, out(), mode='val-only', n_boot=200, steps=())
        check(any(x.startswith('diversity runs incomplete') and 'missing' in x for x in ev.notes),
              '--val-only: an absent diversity cell is named in the notes')
    finally:
        os.rename(dd + '.away', dd)
    # (vi) a missing selection entry is not a K3 event either
    sel_m = json.loads(json.dumps(base_sel))
    sel_m['folds']['02']['GD']['status'] = 'missing'
    pm_ = os.path.join(work, 'k3sel_missing.json')
    MC.write_json_atomic(pm_, sel_m, overwrite=True)
    try:
        _ev_inproc(P, out(), selection=pm_, n_boot=200)
        check(False, '--final refuses a selection with a missing arm')
    except E.Refused as ex_:
        check('missing' in str(ex_), '--final refuses a "missing" selection status (never K3)')


def test_refusals(work, P):
    # --val-only opens no test file
    out = os.path.join(work, 'syn_valonly')
    r = run_eval(P, out, mode='--val-only', extra=['--overwrite'])
    ok = r.returncode == 0
    if ok:
        ev = json.load(open(os.path.join(out, 'eval_matched_valonly.json')))
        ok = ev['meta']['test_files_opened'] == 0 and all(v['ok'] for v in ev['val_recheck'].values()) and ev['val_recheck']
    check(ok, '--val-only: no test file opened; validation RMSE re-check equals selection_metric', r.stderr[-800:])
    acc = E.Access('val-only', P['runs'], out)
    run = E.Run(os.path.join(P['runs'], 'stage', MC.run_name_main(0, 'A', 'h256_d3_lr1e-3', 0)))
    refused = []
    for sp in ('test_primary', 'test_secondary', 'test_level'):
        try:
            acc.check(run, sp)
            refused.append(False)
        except E.Refused:
            refused.append(True)
    check(all(refused), 'splits 2-4 refused without --final and an unblind record')
    check(E._inside(os.path.join(MC.MATCHED, 'runs', 'stage2'), os.path.join(MC.MATCHED, 'runs'))
          and not E._inside(os.path.join(MC.MATCHED, 'runs_pseudo_a7'), os.path.join(MC.MATCHED, 'runs')),
          '--pseudo guard: the real fetch tree runs/ is refused, runs_pseudo_a7/ is not')
    # --pseudo on a tree without the marker
    Pf = build_synthetic(os.path.join(work, 'syn'), pseudo=False)
    r = run_eval(Pf, os.path.join(work, 'syn_pf'), mode='--pseudo', extra=['--overwrite'], n_boot=200)
    check(r.returncode == 2 and 'PSEUDO_TREE' in r.stderr, '--pseudo refused on a tree without the marker')
    # --final without unblind record, then with one, then a second time
    outf = os.path.join(work, 'syn_final')
    r = run_eval(Pf, outf, mode='--final', n_boot=200)
    check(r.returncode == 2 and 'unblind' in r.stderr, '--final refused without the unblind record')
    rec = os.path.join(work, 'unblind_record.json')
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier='T0', k_events={},
                                   code_sha256={'evaluate_matched.py': '0' * 64}), overwrite=True)
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'sha256' in r.stderr, '--final refused when the record\'s code hash differs')
    good = {f: MC.sha256_file(os.path.join(SCRIPTS, f)) for f in ('evaluate_matched.py', 'matched_common.py')}
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier='T0', k_events={},
                                   code_sha256={'evaluate_matched.py': good['evaluate_matched.py']}), overwrite=True)
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'matched_common.py' in r.stderr, '--final refused when the record omits matched_common.py')
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier='T0', k_events={},
                                   code_sha256=dict(good, **{'matched_common.py': '1' * 64})), overwrite=True)
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'matched_common.py sha256 differs' in r.stderr,
          '--final refused when matched_common.py differs from the code-freeze-2 hash')
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier='T0', k_events={},
                                   code_sha256=dict(good, **{'plots_matched.py': '2' * 64})), overwrite=True)
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'plots_matched.py' in r.stderr, '--final refused when a listed plots_matched.py differs')
    try:
        E.check_final_out(os.path.join(MC.MATCHED, 'runs'), os.path.join(work, 'elsewhere'))
        check(False, '--final on the real runs refuses another --out')
    except E.Refused:
        check(True, '--final on the real runs refuses an --out other than results/eval_files (one stamp)')
    MC.write_json_atomic(rec, dict(utc='2026-11-06T00:00:00Z', tier='T0', k_events={}, code_sha256=good), overwrite=True)
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    ok = r.returncode == 0 and os.path.exists(os.path.join(outf, 'first_test_read_utc.txt'))
    check(ok, '--final on a synthetic tree with children and the record: runs and stamps first_test_read_utc.txt',
          r.stderr[-800:])
    r = run_eval(Pf, outf, mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'once' in r.stderr, '--final runs once (second run refused)')
    # --final without children refused
    P2 = dict(Pf, children=os.path.join(work, 'nonexistent_children'))
    r = run_eval(P2, os.path.join(work, 'syn_final2'), mode='--final', extra=['--unblind', rec], n_boot=200)
    check(r.returncode == 2 and 'child' in r.stderr, '--final refused without the children')
    # a tampered idx file is refused (C9(e) inside the loader)
    Pt = build_synthetic(os.path.join(work, 'syn'), tamper=(MC.run_name_main(3, 'G', 'c64_L4_lr1e-3', 1), 'test_primary'))
    r = run_eval(Pt, os.path.join(work, 'syn_tamper'), extra=['--overwrite'], n_boot=200)
    check(r.returncode != 0 and 'C9(e)' in r.stderr, 'an idx file that differs from the fold rows stops the evaluator')


def main():
    ap = argparse.ArgumentParser(description='gate C6 tests')
    ap.add_argument('--work', default=None)
    ap.add_argument('--skip-a7', action='store_true')
    ap.add_argument('--keep', action='store_true')
    a = ap.parse_args()
    work = a.work or tempfile.mkdtemp(prefix='c6_')
    os.makedirs(work, exist_ok=True)
    try:
        test_statistics()
        test_boot_ratio_exact(E.Design(_folds_tmp()))
        if not a.skip_a7:
            test_a7(work)
        P, _ = test_synthetic(work)
        test_k3_and_incomplete(work)
        test_refusals(work, P)
    finally:
        if not a.keep and a.work is None:
            shutil.rmtree(work, ignore_errors=True)
    n_fail = sum(1 for ok, _ in RESULTS if not ok)
    print('C6 %s (%d checks, %d failed)' % ('PASS' if n_fail == 0 else 'FAIL', len(RESULTS), n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
