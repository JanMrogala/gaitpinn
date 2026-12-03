#!/usr/bin/env python3
"""test_c3_seeds_resume.py - gate C3, seeds, resume and common random numbers (PRE_SPEC.md sections 6, 6.1, 12 C3).

All runs: train_matched.py in row mode on the synthetic child (CPU, CAMARGO_TCN_CONV=gemm), scripted validation values
(CAMARGO_TEST_VAL_SEQUENCE, strictly decreasing) so that every arm runs the same number of checks and steps.
  1. Two identical CPU GB runs are bitwise equal (pred/idx of the four splits, wrench_*.npy, model.pt, curve.csv
     without the timing columns, metrics).
  2. A GB run stopped after check 1 (CAMARGO_TRAIN_STOP_AFTER_CHECK=1, exit 75) and resumed is bitwise equal to the
     uninterrupted run, with resumed_from_check 1 and n_attempts 2.
  3. G and GB, and A and B, at the same seed: identical batch orders (CAMARGO_TEST_TRACE_DIR batches.txt: per step
     the epoch, slice, n_s and a digest of the rows / tile first rows) and identical trunk initialisation (every tensor
     of init_state.pt except the output layer: TCN net.head.*, MLP net.layers.<last>.*); the output layers differ in
     shape (3 vs 6 outputs).
  4. A, D and AS (G, GD and GS) at the same seed: identical batch orders (their first layers are wider, so their
     initialisation differs by design).  AS/GS use a stand-in seg_table.npz written here for the synthetic child
     (section 16.3 layout: subjects, columns, seg, segperm, perm_source; random values; the real table comes from
     build_children.py).
  5. A fingerprint mismatch on resume is refused with exit code 3 (row path: GB with a changed lr after check 1;
     epoch path: A with a changed lr after epoch 1), leaving ckpt.pt in place and writing no done.txt.
  6. Outputs: B and GB with experiment.write_wrench write wrench_<split>.npy (n, 6) float32 for the four splits, aligned
     with idx_<split>.npy; metrics.json holds no test block.
Informative (not gating): two identical GB runs on the local CUDA GPU (gemm) compared bitwise.

Usage: python3 -I -B scripts/tests/test_c3_seeds_resume.py --work DIR [--no-cuda] [--report FILE]
Prints PASS/FAIL lines and 'C3 PASS' / 'C3 FAIL' last; exit code 0 on PASS.
"""
import sys, os  # noqa: E401
TESTS = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
sys.path.insert(0, SCRIPTS)

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import test_c1_regression as C1  # noqa: E402

SPLITS4 = ('val', 'test_primary', 'test_secondary', 'test_level')
MLP_HP = {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 1024, 'val_every_rows': 5000, 'patience_checks': 40,
          'max_checks': 5}
TCN_HP = {'channels': 8, 'levels': 4, 'lr': 1e-3, 'batch': 256, 'tile_len': 64, 'val_every_rows': 2000,
          'patience_checks': 40, 'max_checks': 6}
ARMS = {'A': ('A', MLP_HP), 'B': ('B', MLP_HP), 'D': ('D', MLP_HP), 'AS': ('A', dict(MLP_HP, extra='seg')),
        'G': ('G', TCN_HP), 'GB': ('GB', TCN_HP), 'GD': ('G', dict(TCN_HP, extra='all')),
        'GS': ('G', dict(TCN_HP, extra='seg'))}
SEG_COLUMNS = ('pelvis_mass', 'pelvis_comx', 'pelvis_Ix', 'pelvis_Iy', 'pelvis_Iz', 'femur_r_mass', 'femur_r_comy',
               'femur_r_Ix', 'femur_r_Iy', 'femur_r_Iz', 'tibia_r_mass', 'tibia_r_comy', 'tibia_r_Ix', 'tibia_r_Iy',
               'tibia_r_Iz', 'calcn_r_mass', 'calcn_r_comx', 'calcn_r_comy', 'calcn_r_Ix', 'calcn_r_Iy',
               'calcn_r_Iz', 'off_hip_r_x', 'off_hip_r_y', 'off_hip_r_z', 'off_ankle_r_y', 'off_mtp_r_x',
               'off_mtp_r_y', 'off_mtp_r_z', 'knee_spline_scale')


def say(lines, s):
    print(s, flush=True)
    lines.append(s)


def seg_child(work):
    """The synthetic child plus a stand-in seg_table.npz (section 16.3 keys; random values)."""
    child = C1.synth_child(work, name='synth_child_seg')
    path = os.path.join(child, 'seg_table.npz')
    if not os.path.exists(path):
        with np.load(os.path.join(child, 'frames.npz'), allow_pickle=False) as z:
            subj = np.unique(z['subj']).astype(np.int16)
        rng = np.random.default_rng(5)
        seg = (rng.normal(size=(subj.size, 29)) * rng.uniform(0.1, 10, size=29) + rng.uniform(0, 50, size=29))
        seg = seg.astype(np.float32)
        train = np.isin(subj, [int(s[2:]) for s in C1.SYNTH_TRAIN])
        src = subj.copy()
        idx = np.flatnonzero(train)
        src[idx] = subj[np.roll(idx, 1)]                # a derangement of the training subjects
        pos = {int(s): i for i, s in enumerate(subj)}
        segperm = np.stack([seg[pos[int(s)]] for s in src]).astype(np.float32)
        np.savez(path, subjects=subj, columns=np.array(SEG_COLUMNS), seg=seg, segperm=segperm, perm_source=src)
    return child


def run(work, tag, model, hp, child, n_checks, env_extra=None, keep=False, experiment=None, device='cpu'):
    out = os.path.join(work, 'c3', tag)
    if os.path.exists(out) and not keep:
        shutil.rmtree(out)
    vfile = os.path.join(work, 'c3', 'vals_%d.txt' % n_checks)
    os.makedirs(os.path.dirname(vfile), exist_ok=True)
    with open(vfile, 'w') as f:
        f.write('\n'.join('%.6f' % (1.0 - 0.01 * k) for k in range(n_checks)) + '\n')
    env = {'CAMARGO_TEST_VAL_SEQUENCE': vfile, 'CAMARGO_TEST_TRACE_DIR': os.path.join(out, 'trace')}
    env.update(env_extra or {})
    if os.path.exists(os.path.join(out, 'trace')) and not keep:
        shutil.rmtree(os.path.join(out, 'trace'))
    cfg = C1.write_config(os.path.join(work, 'c3', 'cfg', tag + '.json'), model, hp, child, out, run_name='c3_' + tag,
                          extra_keys={'experiment': experiment} if experiment else None)
    rc = C1.run_trainer(C1.TRAIN_MATCHED, cfg, out, env_extra=env, device=device)
    return out, rc


def batches(out):
    with open(os.path.join(out, 'trace', 'batches.txt')) as f:
        return [line.split() for line in f if line.strip()]


def init_state(out):
    return torch.load(os.path.join(out, 'trace', 'init_state.pt'), map_location='cpu', weights_only=True)


def head_keys(state):
    """Output-layer keys: TCN net.head.*; MLP the last Linear of net.layers."""
    tcn = [k for k in state if k.startswith('net.head.')]
    if tcn:
        return set(tcn)
    idx = max(int(k.split('.')[2]) for k in state if k.startswith('net.layers.'))
    return {k for k in state if k.startswith('net.layers.%d.' % idx)}


def runs_equal(a, b, wrench=False):
    ok = True
    for s in SPLITS4:
        kinds = ('idx', 'pred') + (('wrench',) if wrench else ())
        for kind in kinds:
            ok &= C1.same_array(C1.npy(os.path.join(a, '%s_%s.npy' % (kind, s))),
                                C1.npy(os.path.join(b, '%s_%s.npy' % (kind, s))))
    ok &= C1.same_state(os.path.join(a, 'model.pt'), os.path.join(b, 'model.pt'))
    cols = ('check', 'rows_seen', 'steps', 'epoch', 'epoch_frac', 'train_loss', 'val_rmse')
    ok &= C1.curve_cols(os.path.join(a, 'curve.csv'), cols) == C1.curve_cols(os.path.join(b, 'curve.csv'), cols)
    with open(os.path.join(a, 'metrics.json')) as f:
        ma = json.load(f)
    with open(os.path.join(b, 'metrics.json')) as f:
        mb = json.load(f)
    for k in ('selection_metric', 'val', 'best_check', 'checks_run', 'rows_seen_total', 'steps_run', 'stop_reason'):
        ok &= ma.get(k) == mb.get(k)
    return bool(ok), mb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--no-cuda', action='store_true')
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    work = os.path.abspath(a.work)
    lines = []
    ok = True
    child = seg_child(work)
    wexp = {'name': 'matched-1', 'write_wrench': True}
    outs = {}
    for arm, (model, hp) in ARMS.items():
        n = hp['max_checks']
        out, rc = run(work, arm, model, hp, child, n, experiment=wexp if arm in ('B', 'GB') else None)
        if rc != 0:
            say(lines, 'FAIL C3 run %s exit code %d (%s)' % (arm, rc, out))
            ok = False
        outs[arm] = out
    if not ok:
        say(lines, 'C3 FAIL')
        return 1

    # 1. repeat
    out2, rc = run(work, 'GB_repeat', 'GB', TCN_HP, child, TCN_HP['max_checks'], experiment=wexp)
    same, _ = runs_equal(outs['GB'], out2, wrench=True) if rc == 0 else (False, None)
    say(lines, '%s C3.1 two identical CPU GB runs bitwise equal (pred/idx/wrench of 4 splits, model.pt, curve, metrics)'
        % ('PASS' if same else 'FAIL'))
    ok &= same

    # 2. resume after check 1
    tag = 'GB_resume1'
    _, rc1 = run(work, tag, 'GB', TCN_HP, child, TCN_HP['max_checks'], experiment=wexp,
                 env_extra={'CAMARGO_TRAIN_STOP_AFTER_CHECK': '1'})
    out3, rc2 = run(work, tag, 'GB', TCN_HP, child, TCN_HP['max_checks'], experiment=wexp, keep=True)
    same, mb = runs_equal(outs['GB'], out3, wrench=True) if (rc1 == 75 and rc2 == 0) else (False, {})
    same &= mb.get('resumed_from_check') == 1 and mb.get('n_attempts') == 2
    say(lines, '%s C3.2 GB resumed after check 1 (exit codes %d, %d) bitwise equal to the uninterrupted run; '
               'resumed_from_check %s, n_attempts %s' % ('PASS' if same else 'FAIL', rc1, rc2,
                                                        mb.get('resumed_from_check'), mb.get('n_attempts')))
    ok &= same

    # 3. common random numbers: batch order and trunk initialisation of the matched pairs
    for x, y in (('G', 'GB'), ('A', 'B')):
        bo = batches(outs[x]) == batches(outs[y]) and len(batches(outs[x])) > 0
        sx, sy = init_state(outs[x]), init_state(outs[y])
        hx, hy = head_keys(sx), head_keys(sy)
        trunk = set(sx) - hx
        same_trunk = hx == hy and trunk == set(sy) - hy and all(torch.equal(sx[k], sy[k]) for k in trunk)
        heads_differ = all(sx[k].shape != sy[k].shape for k in hx)
        good = bo and same_trunk and heads_differ
        say(lines, '%s C3.3 %s and %s at seed 0: identical batch order (%d steps) %s; identical trunk initialisation '
                   '(%d tensors) %s; output layers %s differ in shape %s'
            % ('PASS' if good else 'FAIL', x, y, len(batches(outs[x])), bo, len(trunk), same_trunk, sorted(hx),
               heads_differ))
        ok &= good

    # 4. batch orders of the information and segment controls
    for group in (('A', 'D', 'AS'), ('G', 'GD', 'GS')):
        ref = batches(outs[group[0]])
        good = len(ref) > 0 and all(batches(outs[g]) == ref for g in group[1:])
        with open(os.path.join(outs[group[1]], 'metrics.json')) as f:
            w1 = json.load(f).get('n_extra_cols')
        with open(os.path.join(outs[group[2]], 'metrics.json')) as f:
            w2 = json.load(f).get('n_extra_cols')
        good &= (w1, w2) == (21, 29)
        say(lines, '%s C3.4 %s at seed 0: identical batch orders (%d steps); extra columns %s / %s (21 / 29)'
            % ('PASS' if good else 'FAIL', ', '.join(group), len(ref), w1, w2))
        ok &= good

    # 5. fingerprint mismatch refused (row path GB, epoch path A)
    for label, model, hp, stop_env, changed in (
            ('row path GB', 'GB', TCN_HP, {'CAMARGO_TRAIN_STOP_AFTER_CHECK': '1'}, dict(TCN_HP, lr=2e-3)),
            ('epoch path A', 'A', {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 1024, 'max_epochs': 3},
             {'CAMARGO_TRAIN_STOP_AFTER_EPOCH': '1'}, {'hidden': 32, 'depth': 2, 'lr': 2e-3, 'batch': 1024,
                                                      'max_epochs': 3})):
        tag = 'fp_' + model
        env1 = dict(stop_env)
        if 'CAMARGO_TRAIN_STOP_AFTER_EPOCH' in env1:
            env1['CAMARGO_TEST_VAL_SEQUENCE'] = ''
        out, rc1 = run(work, tag, model, hp, child, 5, env_extra=env1)
        out, rc2 = run(work, tag, model, changed, child, 5, keep=True,
                       env_extra={'CAMARGO_TEST_VAL_SEQUENCE': ''} if model == 'A' else None)
        good = rc1 == 75 and rc2 == 3 and os.path.exists(os.path.join(out, 'ckpt.pt')) \
            and not os.path.exists(os.path.join(out, 'done.txt'))
        say(lines, '%s C3.5 %s: fingerprint mismatch on resume refused (exit codes %d then %d; ckpt.pt kept, no '
                   'done.txt)' % ('PASS' if good else 'FAIL', label, rc1, rc2))
        ok &= good

    # 6. wrench outputs and blinding of metrics.json
    good = True
    for arm in ('B', 'GB'):
        for s in SPLITS4:
            w = C1.npy(os.path.join(outs[arm], 'wrench_%s.npy' % s))
            i = C1.npy(os.path.join(outs[arm], 'idx_%s.npy' % s))
            good &= w.shape == (i.size, 6) and w.dtype == np.float32
        with open(os.path.join(outs[arm], 'metrics.json')) as f:
            m = json.load(f)
        good &= m.get('write_wrench') is True and not any(s in m for s in C1.TEST_NAMES)
    good &= not os.path.exists(os.path.join(outs['A'], 'wrench_val.npy'))
    say(lines, '%s C3.6 B and GB write wrench_<split>.npy (n, 6) float32 for the 4 splits; A writes none; no test '
               'block in metrics.json' % ('PASS' if good else 'FAIL'))
    ok &= good

    # informative: CUDA repeat
    if not a.no_cuda and torch.cuda.is_available():
        o1, r1 = run(work, 'GB_cuda1', 'GB', TCN_HP, child, TCN_HP['max_checks'], experiment=wexp, device='cuda')
        o2, r2 = run(work, 'GB_cuda2', 'GB', TCN_HP, child, TCN_HP['max_checks'], experiment=wexp, device='cuda')
        if r1 == 0 and r2 == 0:
            same, _ = runs_equal(o1, o2, wrench=True)
            p1 = C1.npy(os.path.join(o1, 'pred_val.npy'))
            pc = C1.npy(os.path.join(outs['GB'], 'pred_val.npy'))
            say(lines, 'INFO C3 two identical GB runs on CUDA (gemm) bitwise equal: %s; CUDA vs CPU pred_val max abs '
                       'diff %.3g N m/kg' % (same, float(np.abs(p1 - pc).max())))
        else:
            say(lines, 'INFO C3 CUDA GB runs failed: exit codes %d, %d' % (r1, r2))
    say(lines, 'C3 %s' % ('PASS' if ok else 'FAIL'))
    if a.report:
        MC.write_text_atomic(a.report, '\n'.join(lines) + '\n', overwrite=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
