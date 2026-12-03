#!/usr/bin/env python3
"""evaluate_transfer.py - evaluation of exp_transfer (exp_transfer/PRE_SPEC.md; camargo A11 item 3, dimitrov D5 item 4).

Passes (fetched to <runs>/<direction>/<treatment>/<source run>/): C2D = Camargo A7 models applied to Dimitrov
dataset_final, D2C = Dimitrov models applied to Camargo dataset_a7; treatments T1 (source standardisation) and T2
(target standardisation, primary).  Per (direction, treatment, arm, split): source-seed-averaged squared errors on
the target's usable frames, pooled RMSE with the subject bootstrap, per-joint RMSE.  References on the same frames:
the target's own selected runs of the same arm (same-lab, seed-averaged), tau0n (physics only) and the trivial
constant (mean target of the target's training split).  Gate: pooled R2 against the trivial reference on the target's
validation split must be above 0, otherwise the arm's ratios are marked "transfer failed" and not read.  Ratios
(paired subject bootstrap): B/G, B/A@B, D/G, B/A, A/G among the transferred arms; penalty = transferred / same-lab per
arm; transferred / tau0n per arm; R2 against trivial with a bootstrap CI.  Primary: T2, both directions, target ramps
(test_primary), B/G and B/A@B.  Writes <out>/transfer.json.  Everything read from pass directories is untrusted data.

Usage
  python3 -I -B evaluate_transfer.py --runs exp_transfer/runs --out exp_transfer/results/eval_files
      [--a7 camargo_data/lumi_results_a7] [--dim-full dimitrov_data/lumi_results] [--directions C2D,D2C]
      [--passes camargo_data/configs_transfer/passes.txt] [--allow-missing <dir>/<treatment>/<run>,...] [--n-boot 10000] [--seed 0]
Refuses to evaluate when a planned pass (passes.txt) is missing or unfinished unless --allow-missing names exactly the missing
passes (the refusal is written to stderr, nothing is written to --out).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, datetime, time  # noqa: E402
import numpy as np  # noqa: E402
import evalcommon as EC  # noqa: E402

SELECTION = {'camargo': os.path.join(EC.PROJECT, 'camargo_data', 'eval_a7', 'stage1', 'selection.json'),
             'dimitrov': os.path.join(EC.PROJECT, 'dimitrov_data', 'eval', 'stage1_blind', 'selection.json')}
DIRECTIONS = {'C2D': dict(source='camargo', target='dimitrov'), 'D2C': dict(source='dimitrov', target='camargo')}
TREATMENTS = ('T2', 'T1')
ARMS = ('A', 'A@B', 'B', 'D', 'G')
PAIRS = (('B', 'G'), ('B', 'A@B'), ('D', 'G'), ('B', 'A'), ('A', 'G'))
PRIMARY_PAIRS = (('B', 'G'), ('B', 'A@B'))
GATE_SPLIT = 'val'
WALK_LABEL = 'walk'
# Confounds, lettered as in exp_transfer/PRE_SPEC.md note 2026-11-01T23:45:46Z item 2 (and 23:56:42Z item 4); every
# ratio carries the letters that apply to it in `confound_ids`, and the report restates them next to the reading.
CONFOUNDS = {
    'a': dict(name='the targets differ (bandwidth; B holds the target tau0n term)', text=(
        'no resampling and no refiltering: Camargo is sampled at 200 Hz with 6 Hz low-pass kinematics and a 6 Hz low-pass wrench, '
        'Dimitrov at 100 Hz with 20 Hz low-pass kinematics and a 20 Hz low-pass wrench, so inputs (velocities, accelerations) and '
        'targets (Y = tau0n + Bg w; tau0n inherits each lab\'s kinematic filter) differ in bandwidth between the labs; and arm B\'s '
        'output layer carries the target\'s own tau0n term exactly (inverse dynamics of the right-leg chain with zero foot load, '
        'gravity and inertial terms from the target\'s kinematics; no measured force enters B or the physics-only reference), while '
        'A, D and G must produce that content from the inputs')),
    'b': dict(name='input columns defined differently', text=(
        'mass_info is the measured SubjectInfo mass on Camargo and the ramp/stair OpenSim model mass on Dimitrov; height_m is the '
        'measured height on Camargo and a hip-to-ankle proxy (/0.491) on Dimitrov (flagged in both alignment tables); the Dimitrov '
        'level/ramp session confound (dimitrov/PRE_SPEC.md) applies to its inputs and targets')),
    'c': dict(name='lab-specific validation activity mix', text=(
        'validation splits are lab-specific activity mixes: Camargo val is treadmill (79 % of its usable frames) plus level ground, '
        'Dimitrov val is walk, sidestep, sit-stand-walk and stand-to-walk; the gate and the val readings rest on these validation mixes, '
        'and the T2 constants (the target\'s meta.norm and D\'s extra statistics) and the trivial mean come from the target\'s training split, '
        'which has its own lab-specific mix (Camargo training includes treadmill); the PRE_SPEC note 2026-11-01T23:45:46Z item 2(c) wording '
        '"the T2 constants ... rest on them" is corrected by the dated review-2 note')),
    'd': dict(name='subject overlap of the same-lab reference', text=(
        'the same-lab runs saw 18 of 22 Camargo and 8 of 10 Dimitrov test subjects in training (level walking), the transferred '
        'models saw none, so the transfer penalty on ramps and stairs mixes subject novelty with lab novelty (penalty_val_subjects '
        'and loses_less_val_subjects restrict it to the never-seen validation subjects); val is subject-matched')),
    'e': dict(name='receptive field of the transferred TCN', text=(
        'the context a transferred TCN uses is its receptive field in frames, not the 201-frame window: Camargo G c128_L4 sees '
        '121 frames = 0.6 s at home and 1.2 s on Dimitrov; Dimitrov G c64_L3 sees 57 frames = 0.57 s at home and 0.285 s on Camargo')),
    'f': dict(name='edge halo in C2D', text=(
        'in C2D the Camargo TCN halo of 60 frames exceeds the 50-frame margin between Dimitrov valid frames and trial ends, so part '
        'of the Dimitrov frames get edge-replicated context (window_clipped in info.json: val 388 of 5149, ramps 4105 of 32164, '
        'stairs 506 of 22048 usable frames); 0 frames in D2C and in every same-lab run; predictions unchanged')),
    'dim': dict(name='Dimitrov caveat', text=(
        'Dimitrov 2023 (10 healthy adults): height is a hip-to-ankle proxy (/0.491), level-ground and ramp trials come from different '
        'sessions (session confound), and the Step-24 kill criterion fired (kernel ridge validation R2 knee 0.258 against the 0.8 '
        'threshold; dimitrov/results/eval_files/gates_final.json), so every Dimitrov reading is from an underpowered dataset')),
}
CONFOUND_RULES = ('confound_ids per statistic: (a) on every transferred statistic (its tau0n clause concerns the statistics with B in '
                  'them: B/G, B/A@B, B/A, B penalty, P_BG, P_BA, B vs tau0n; its resampling/refiltering clause applies to every arm); '
                  '(e) on every statistic with G in it (B/G, D/G, A/G, G penalty, P_BG, G vs tau0n, G RMSE), plus (f) for those in C2D; '
                  '(b) on every transferred statistic; (d) on every transferred / same-lab penalty and penalty ratio on the test splits, '
                  '(c) on the validation split and the gate; (dim) on every C2D statistic (Dimitrov is the target) and on the D2C source models')
# Validation exposure before the LUMI job (exp_transfer/PRE_SPEC.md note 2026-11-01T23:56:42Z item 1); protocol record, restated
# by the report next to the validation readings and the gate.
VALIDATION_EXPOSURE = dict(
    source='exp_transfer/PRE_SPEC.md note 2026-11-01T23:56:42Z item 1',
    smoke_test_utc='2026-11-01T23:16:40Z to 2026-11-01T23:17:27Z (predict_transfer.py code test on this machine, CPU)',
    cross_lab_val_pooled_rmse_seen={'C2D/T2/B_h512_d3_lr1e-3_s0': 0.3035, 'C2D/T1/D_h256_d4_lr1e-3_s0': 0.2716,
                                    'C2D/T2/G_c128_L4_lr1e-3_s0': 0.2974, 'D2C/T2/G_c64_L3_lr3e-4_s0': 0.2800,
                                    'D2C/T1/B_h512_d4_lr1e-3_s0': 0.2983},
    gate_r2_seen={'C2D/T2/B': 0.493, 'C2D/T2/G': 0.514},
    pred_test_deleted_utc='2026-11-01T23:45:46Z',
    same_lab_rerun_utc='2026-11-01T23:47:47Z (same T2 G_c64_L3_lr3e-4_s0, validation only)',
    statement=('five cross-lab smoke passes printed their validation pooled RMSE and two validation gate R2 values were seen before '
               'the LUMI job; no test-split number of any cross-lab pass was computed or seen; the gate and every protocol sentence '
               'of 2026-11-01T22:51:14Z predate the exposure; the notes of 23:45:46Z and 23:56:42Z were written knowing these '
               'validation values and no test value; the LUMI job log prints the validation pooled RMSE per pass as a code check'))
READING_RULES = ('a ratio among transferred arms is read only when both of its arms pass the gate (val R2 > 0 against the trivial '
                 'reference) in that direction and treatment; penalties, R2 against the trivial reference and the tau0n ratios are read '
                 'when the arm passes; P_BG and P_BA are read when both arms pass; splits with at most two subjects print per-subject '
                 'values and no CI reading (two-subject rule); the four primary cells (two directions x B/G, B/A@B; T2, target ramps) '
                 'are read separately, unadjusted, and a general sentence is made only when both directions agree')
PENALTY_PAIRS = (('B', 'G'), ('B', 'A@B'))


def confound_ids(direction, split, arms, kind):
    """Letters of CONFOUNDS that apply to a statistic over `arms` (tuple of arm names) of `kind` in
    ('ratio', 'penalty', 'loses_less', 'vs_tau0n', 'rmse')."""
    ids = ['a', 'b']
    if kind in ('penalty', 'loses_less'):
        ids.append('d' if split != GATE_SPLIT else 'c')
    elif split == GATE_SPLIT:
        ids.append('c')
    if 'G' in arms:
        ids.append('e')
        if direction == 'C2D':
            ids.append('f')
    ids.append('dim')  # both directions involve Dimitrov (as target in C2D, as the source of the models in D2C)
    return ids


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def arms_of(selection_path):
    sel = EC.read_json(selection_path)
    arms = {}
    for m in ('A', 'B', 'D', 'G'):
        v = sel.get(m)
        if isinstance(v, dict):
            v = v.get('config_id')
        if v:
            arms[m] = dict(model=m, config_id=str(v))
    if 'B' in arms:
        arms['A@B'] = dict(model='A', config_id=arms['B']['config_id'])
    return arms


def arm_lookup(arms):
    return {(a['model'], a['config_id']): name for name, a in arms.items()}


def collect_same_lab(root, arms):
    runs, skipped = {}, {}
    if not root or not os.path.isdir(root):
        return runs, {'_root': f'no directory {root}'}
    lookup = arm_lookup(arms)
    for p in sorted(os.listdir(root)):
        d = os.path.join(root, p)
        if not os.path.isdir(d):
            continue
        try:
            model, cid, seed = EC.parse_run_name(p)
        except ValueError:
            continue
        arm = lookup.get((model, cid))
        if arm is None or '_x' in cid:
            continue
        if not EC.run_done(d):
            skipped[p] = 'unfinished'
            continue
        runs.setdefault(arm, {})[seed] = d
    return runs, skipped


def pass_done(d):
    return os.path.exists(os.path.join(d, 'done.txt')) and os.path.exists(os.path.join(d, 'info.json'))


def collect_passes(root, direction, source_arms):
    """treatment -> arm -> seed -> pass dir, from <root>/<direction>/<treatment>/<source run>/."""
    out, skipped, infos = {}, {}, {}
    lookup = arm_lookup(source_arms)
    for t in TREATMENTS:
        tdir = os.path.join(root, direction, t)
        if not os.path.isdir(tdir):
            skipped[f'{direction}/{t}'] = 'no directory'
            continue
        for p in sorted(os.listdir(tdir)):
            d = os.path.join(tdir, p)
            key = f'{direction}/{t}/{p}'
            if not os.path.isdir(d):
                continue
            if not pass_done(d):
                skipped[key] = 'unfinished (no done.txt or info.json)'
                continue
            try:
                model, cid, seed = EC.parse_run_name(p)
            except ValueError as e:
                skipped[key] = str(e)
                continue
            info = EC.read_json(os.path.join(d, 'info.json'))
            if str(info.get('direction')) != direction or str(info.get('treatment')) != t:
                skipped[key] = f"info.json says {info.get('direction')}/{info.get('treatment')}"
                continue
            if str(info.get('source_run_name', p)) != p:
                skipped[key] = f"info.json source_run_name {info.get('source_run_name')!r} differs from the directory name"
                continue
            if str(info.get('model')) != model or str(info.get('config_id')) != cid or int(info.get('seed', -1)) != seed:
                skipped[key] = f"info.json disagrees with the name (model {info.get('model')}, config {info.get('config_id')}, seed {info.get('seed')})"
                continue
            arm = lookup.get((model, cid))
            if arm is None:
                skipped[key] = f'({model}, {cid}) is not a selected source arm'
                continue
            if seed in out.get(t, {}).get(arm, {}):
                skipped[key] = 'duplicate seed'
                continue
            out.setdefault(t, {}).setdefault(arm, {})[seed] = d
            infos[key] = {k: info.get(k) for k in ('direction', 'treatment', 'device', 'device_name', 'tcn_conv_impl', 'total_seconds',
                                                   'finished', 'code_hash', 'standardisation', 'versions', 'model', 'config_id', 'seed',
                                                   'extra_inputs', 'n_extra_cols', 'input_width', 'n_params', 'source_n_params',
                                                   'source_run', 'source_run_name', 'source_fingerprint', 'source_dataset',
                                                   'source_dataset_created', 'target_dataset', 'target_dataset_created',
                                                   'target_split_definition_version', 'n_nonfinite_input_rows_total', 'eval_batch', 'note')}
            infos[key]['splits'] = info.get('splits')
    return out, skipped, infos


def plan_guard(passes_path, runs_root, directions, allow_missing):
    """Every pass of passes.txt (direction treatment source_run ... out) for the requested directions must be fetched and finished
    (done.txt + info.json); otherwise refuse unless --allow-missing names exactly the missing set."""
    planned = []
    with open(passes_path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            f = line.split()
            if len(f) < 3:
                raise SystemExit(f'{passes_path}: cannot parse line {line!r}')
            d, t, src = f[0], f[1], os.path.basename(f[2].rstrip('/'))
            if d in directions:
                planned.append(f'{d}/{t}/{src}')
    missing = sorted(k for k in planned if not pass_done(os.path.join(runs_root, *k.split('/'))))
    allowed = sorted(set(x.strip() for x in (allow_missing or '').split(',') if x.strip()))
    if missing and missing != allowed:
        raise SystemExit(f'REFUSED (exp_transfer/PRE_SPEC.md: {len(planned)} planned passes in {passes_path}): {len(missing)} of {len(planned)} planned '
                         f'passes are missing or unfinished in {runs_root}: ' + ', '.join(missing) +
                         ('\n  --allow-missing was given but names a different set: ' + ', '.join(allowed) if allowed else
                          '\n  rerun with --allow-missing naming exactly these passes to evaluate without them'))
    if allowed and not missing:
        raise SystemExit('--allow-missing given but every planned pass is present; drop the flag')
    return dict(passes_file=os.path.abspath(passes_path), n_planned=len(planned), n_missing=len(missing), missing=missing,
                allow_missing=allowed, directions=sorted(directions))


def penalty_ratio(st_who, same_who, st_ref, same_ref, n_boot, seed, who, ref, smask=None):
    """P = (who_tr / who_same) / (ref_tr / ref_same) with one shared paired subject resample (exp_transfer note
    2026-11-01T23:56:42Z item 2); smask restricts to a subject subset."""
    if st_who is None or same_who is None or st_ref is None or same_ref is None:
        return dict(note='not available (missing group)', reading='not available')
    def pick(a):
        return a if smask is None else a[smask]
    r = EC.boot_double_ratio(pick(st_who['sse']), pick(same_who['sse']), pick(st_ref['sse']), pick(same_ref['sse']), pick(st_who['N']), n_boot, seed)
    r['reading'] = EC.reading_penalty_ratio(r['ratio'], r['ci95'], who, ref)
    r['definition'] = f'({who}_transferred / {who}_same-lab) / ({ref}_transferred / {ref}_same-lab), sqrt of the SSE ratios, one shared paired subject resample'
    r['component_penalties'] = dict(who=f'{who}_transferred / {who}_same-lab', ref=f'{ref}_transferred / {ref}_same-lab')
    return r


def group_stats(data, sp, preds_by_seed, n_boot, seed, mask=None):
    """preds_by_seed: seed -> callable returning the (n, 3) prediction; seed-averaged squared errors.
    mask: optional (n,) bool over the split's usable frames (descriptive subsets, e.g. the level-ground walk frames)."""
    acc, used, per_seed, bad = None, [], [], {}
    si = data.sp[sp]['si'] if mask is None else data.sp[sp]['si'][mask]
    for s in sorted(preds_by_seed):
        try:
            pred = preds_by_seed[s]()
        except (ValueError, OSError) as e:
            bad[str(s)] = str(e)
            continue
        e2 = data.e2_of(sp, pred)
        if mask is not None:
            e2 = e2[mask]
        if not np.isfinite(e2).all():
            bad[str(s)] = f'{int((~np.isfinite(e2)).any(axis=1).sum())} non-finite prediction rows'
            continue
        per_seed.append(float(np.sqrt(e2.mean())))
        used.append(int(s))
        acc = e2 if acc is None else acc + e2
    if acc is None:
        return None, bad
    acc /= float(len(used))
    sse, N = EC.subject_sse(acc, si, data.n_subj)
    b = EC.boot_rmse(sse, N, n_boot, seed)
    return dict(sse=sse, N=N, mse=float(acc.mean()), rmse=b['rmse'], ci95=b['ci95'], n_subjects=b['n_subjects'], n_frames=b['n_frames'],
                per_subject_rmse=b.get('per_subject_rmse'), per_joint_rmse=EC.per_joint_rmse(sse, N), seeds=used, n_seeds=len(used),
                per_seed_rmse=per_seed), bad


def ratio(st1, st2, n_boot, seed, who, ref):
    if st1 is None or st2 is None:
        return dict(note='not available (missing group)', reading='not available')
    r = EC.boot_ratio(st1['sse'], st2['sse'], st1['N'], n_boot, seed)
    r['reading'] = EC.reading(r['ratio'], r['ci95'], who, ref)
    return r


def ratio_subjects(st1, st2, smask, n_boot, seed, who, ref):
    """Paired ratio restricted to the subjects selected by smask (S,) bool (descriptive: the target's validation
    subjects, which no same-lab run saw in training)."""
    if st1 is None or st2 is None:
        return dict(note='not available (missing group)', reading='not available')
    r = EC.boot_ratio(st1['sse'][smask], st2['sse'][smask], st1['N'][smask], n_boot, seed)
    r['reading'] = EC.reading(r['ratio'], r['ci95'], who, ref)
    return r


def r2_vs_trivial(st, triv, n_boot, seed):
    """Pooled R2 = 1 - MSE_model / MSE_trivial with a CI from the paired bootstrap of the RMSE ratio."""
    if st is None or triv is None:
        return None
    r = EC.boot_ratio(st['sse'], triv['sse'], st['N'], n_boot, seed)
    if not EC.isfin(r['ratio']):
        return dict(r2=None, ci95=[None, None])
    out = dict(r2=1.0 - r['ratio'] ** 2, ci95=[1.0 - r['ci95'][1] ** 2, 1.0 - r['ci95'][0] ** 2], rmse_ratio=r['ratio'],
               rmse_ratio_ci95=r['ci95'], n_subjects=r.get('n_subjects'))
    if r.get('per_subject_mse1') and r.get('per_subject_mse2'):  # lets EC.annotate_two_subject apply the two-subject rule to R2 too
        out['per_subject_r2'] = [float(1.0 - a / b) if b > 0 else None for a, b in zip(r['per_subject_mse1'], r['per_subject_mse2'])]
    return out


def strip(st):
    if st is None:
        return None
    return {k: v for k, v in st.items() if k not in ('sse', 'N')}


def evaluate_direction(direction, data, passes, same_lab, tau0n, n_boot, seed):
    train_mean = data.sp['train']['y'].mean(axis=0)
    # the target's validation subjects: never seen in training by any same-lab run (descriptive subset of the test splits)
    val_smask = np.zeros(data.n_subj, dtype=bool)
    val_smask[np.unique(data.sp[GATE_SPLIT]['si'])] = True
    val_subject_names = data.sp[GATE_SPLIT]['subjects']
    per_split = {}
    refs_all = {}
    for sp in EC.SPLITS:
        t0 = time.time()
        idx = data.sp[sp]['idx']
        # descriptive frame subset: level-ground 'walk' frames (the only activity label both labs share)
        walk = EC.label_mask(data, sp, [WALK_LABEL]) if sp == GATE_SPLIT else None
        n_walk = int(walk.sum()) if walk is not None else None
        refs = {}
        refs['trivial'], _ = group_stats(data, sp, {0: (lambda: np.broadcast_to(train_mean, data.sp[sp]['y'].shape).copy())}, n_boot, seed)
        refs['tau0n'], bad_t = group_stats(data, sp, {0: (lambda: np.asarray(tau0n[idx], dtype=np.float64))}, n_boot, seed)
        walk_refs = {}
        if walk is not None and n_walk:
            walk_refs['trivial'], _ = group_stats(data, sp, {0: (lambda: np.broadcast_to(train_mean, data.sp[sp]['y'].shape).copy())}, n_boot, seed, mask=walk)
            walk_refs['tau0n'], _ = group_stats(data, sp, {0: (lambda: np.asarray(tau0n[idx], dtype=np.float64))}, n_boot, seed, mask=walk)
        same, same_walk = {}, {}
        bad = dict(bad_t)
        for arm in ARMS:
            if arm in same_lab:
                preds = {sd: (lambda d=same_lab[arm][sd]: EC.load_pred(d, sp, data)) for sd in same_lab[arm]}
                s, b = group_stats(data, sp, preds, n_boot, seed)
                same[arm] = s
                bad.update({f'same-lab {arm} seed {k}': v for k, v in b.items()})
                if walk is not None and n_walk:
                    same_walk[arm], _ = group_stats(data, sp, preds, n_boot, seed, mask=walk)
        treat = {}
        for t in TREATMENTS:
            st, st_walk = {}, {}
            for arm in ARMS:
                if arm in passes.get(t, {}):
                    preds = {sd: (lambda d=passes[t][arm][sd]: EC.load_pred(d, sp, data)) for sd in passes[t][arm]}
                    s, b = group_stats(data, sp, preds, n_boot, seed)
                    st[arm] = s
                    bad.update({f'{t} {arm} seed {k}': v for k, v in b.items()})
                    if walk is not None and n_walk:
                        st_walk[arm], _ = group_stats(data, sp, preds, n_boot, seed, mask=walk)
            ratios = {}
            for x, y in PAIRS:
                ratios[f'{x}/{y}'] = ratio(st.get(x), st.get(y), n_boot, seed, f'transferred {x}', f'transferred {y}')
            penalty = {arm: ratio(st.get(arm), same.get(arm), n_boot, seed, f'transferred {arm}', f'same-lab {arm}') for arm in ARMS if arm in st}
            penalty_val_subjects = None
            if sp != GATE_SPLIT:
                penalty_val_subjects = {arm: ratio_subjects(st.get(arm), same.get(arm), val_smask, n_boot, seed, f'transferred {arm}',
                                                            f'same-lab {arm}') for arm in ARMS if arm in st}
            vs_tau0n = {arm: ratio(st.get(arm), refs['tau0n'], n_boot, seed, f'transferred {arm}', 'tau0n') for arm in ARMS if arm in st}
            r2 = {arm: r2_vs_trivial(st.get(arm), refs['trivial'], n_boot, seed) for arm in ARMS if arm in st}
            loses_less = {f'P_{x}/{y}': penalty_ratio(st.get(x), same.get(x), st.get(y), same.get(y), n_boot, seed, x, y) for x, y in PENALTY_PAIRS}
            blk = dict(rmse={arm: strip(s) for arm, s in st.items()}, ratios=ratios, penalty=penalty, loses_less=loses_less, vs_tau0n=vs_tau0n,
                       r2_vs_trivial=r2)
            if penalty_val_subjects is not None:
                blk['penalty_val_subjects'] = penalty_val_subjects
                blk['loses_less_val_subjects'] = {f'P_{x}/{y}': penalty_ratio(st.get(x), same.get(x), st.get(y), same.get(y), n_boot, seed, x, y,
                                                                                smask=val_smask) for x, y in PENALTY_PAIRS}
            if st_walk:
                blk['walk_frames'] = dict(n_frames=n_walk, rmse={arm: strip(s) for arm, s in st_walk.items()},
                                          r2_vs_trivial={arm: r2_vs_trivial(st_walk.get(arm), walk_refs['trivial'], n_boot, seed) for arm in st_walk},
                                          note='descriptive: level-ground walk frames of the validation split only; not a gate')
            treat[t] = blk
        same_r2 = {arm: r2_vs_trivial(same.get(arm), refs['trivial'], n_boot, seed) for arm in same}
        per_split[sp] = dict(references={k: strip(v) for k, v in refs.items()}, same_lab={arm: strip(s) for arm, s in same.items()},
                             same_lab_r2_vs_trivial=same_r2, tau0n_r2_vs_trivial=r2_vs_trivial(refs['tau0n'], refs['trivial'], n_boot, seed),
                             treatments=treat, bad=bad, n_frames=int(data.sp[sp]['n']), n_subjects=len(data.sp[sp]['subjects']),
                             subjects=data.sp[sp]['subjects'], train_mean_target=[float(v) for v in train_mean], seconds=round(time.time() - t0, 1))
        if sp != GATE_SPLIT:
            per_split[sp]['val_subjects_in_split'] = dict(subjects=val_subject_names, n_frames=int(np.isin(data.sp[sp]['si'], np.flatnonzero(val_smask)).sum()),
                                                          note='penalty_val_subjects: transferred / same-lab on the frames of these subjects only (unseen by every run)')
        if walk_refs:
            per_split[sp]['walk_frames'] = dict(n_frames=n_walk, references={k: strip(v) for k, v in walk_refs.items()},
                                                same_lab={arm: strip(s) for arm, s in same_walk.items()},
                                                same_lab_r2_vs_trivial={arm: r2_vs_trivial(same_walk.get(arm), walk_refs['trivial'], n_boot, seed) for arm in same_walk},
                                                tau0n_r2_vs_trivial=r2_vs_trivial(walk_refs['tau0n'], walk_refs['trivial'], n_boot, seed))
        refs_all[sp] = refs
        print(f'  {direction} {sp}: {sum(len(v["rmse"]) for v in treat.values())} transferred groups, {len(bad)} bad, {time.time() - t0:.1f} s', flush=True)
    # gate on the validation split
    gate = {}
    for t in TREATMENTS:
        gate[t] = {}
        for arm in ARMS:
            r2 = (per_split.get(GATE_SPLIT, {}).get('treatments', {}).get(t, {}).get('r2_vs_trivial', {}) or {}).get(arm)
            r2v = (r2 or {}).get('r2')
            evaluated = bool(r2) and EC.isfin(r2v)
            ok = bool(evaluated and r2v > 0)
            r2w = ((per_split.get(GATE_SPLIT, {}).get('treatments', {}).get(t, {}).get('walk_frames') or {}).get('r2_vs_trivial') or {}).get(arm)
            if ok:
                status = 'read'
            elif evaluated:
                status = 'transfer failed (val R2 <= 0 against the trivial reference); not read'
            else:
                status = 'not evaluated (no usable pass on the validation split: pass missing or every seed bad); not read'
            gate[t][arm] = dict(passed=ok, evaluated=evaluated, r2_val=r2v, r2_val_walk_frames_descriptive=(r2w or {}).get('r2'), status=status,
                                confound_ids=confound_ids(direction, GATE_SPLIT, (arm,), 'rmse'))

    def why(arm_list, t):
        """'transfer failed for X' or 'not evaluated for X' per failed arm (validation gate)."""
        parts = []
        for a_ in arm_list:
            g_ = gate[t].get(a_, {})
            parts.append(('transfer failed for ' if g_.get('evaluated') else 'not evaluated for ') + a_)
        return '; '.join(parts)

    def gate_tag(r, failed, t):
        """Record the gate on a statistic; a failed gate also replaces the reading (the CI reading is kept as reading_if_gate_passed)."""
        if not failed:
            r['gate'] = 'read'
            return
        txt = why(failed, t)
        r['gate'] = f'{txt}; not read'
        if 'reading' in r:
            r['reading_if_gate_passed'] = r['reading']
        r['reading'] = f'not read ({txt})'

    for sp in per_split:
        for t in TREATMENTS:
            blk = per_split[sp]['treatments'].get(t)
            if not blk:
                continue
            for key, r in blk['ratios'].items():
                x, y = key.split('/')
                failed = [a for a in (x, y) if not gate[t].get(a, {}).get('passed')]
                gate_tag(r, failed, t)
                r['confound_ids'] = confound_ids(direction, sp, (x, y), 'ratio')
            for pkey in ('penalty', 'penalty_val_subjects'):
                for arm, r in (blk.get(pkey) or {}).items():
                    gate_tag(r, [] if gate[t][arm]['passed'] else [arm], t)
                    r['confound_ids'] = confound_ids(direction, sp, (arm,), 'penalty')
            for pkey in ('loses_less', 'loses_less_val_subjects'):
                for key, r in (blk.get(pkey) or {}).items():
                    x, y = key[2:].split('/')
                    failed = [a for a in (x, y) if not gate[t].get(a, {}).get('passed')]
                    gate_tag(r, failed, t)
                    r['confound_ids'] = confound_ids(direction, sp, (x, y), 'loses_less')
            for arm, r in blk['vs_tau0n'].items():
                gate_tag(r, [] if gate[t][arm]['passed'] else [arm], t)
                r['confound_ids'] = confound_ids(direction, sp, (arm,), 'vs_tau0n')
            for arm, r in blk['rmse'].items():
                if isinstance(r, dict):
                    r['confound_ids'] = confound_ids(direction, sp, (arm,), 'rmse')
    EC.annotate_two_subject(per_split)
    return per_split, gate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', required=True, help='fetched results_transfer (contains C2D/ and D2C/)')
    ap.add_argument('--a7', default=os.path.join(EC.PROJECT, 'camargo_data', 'lumi_results_a7'))
    ap.add_argument('--dim-full', default=os.path.join(EC.PROJECT, 'dimitrov_data', 'lumi_results'))
    ap.add_argument('--alignment', default=os.path.join(EC.PROJECT, 'exp_transfer', 'results', 'eval_files', 'alignment.json'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--directions', default='C2D,D2C')
    ap.add_argument('--passes', default=os.path.join(EC.PROJECT, 'camargo_data', 'configs_transfer', 'passes.txt'),
                    help='planned passes (direction treatment source_run ...); every planned pass must be present and finished')
    ap.add_argument('--allow-missing', default='', help='comma-separated <direction>/<treatment>/<run> names allowed to be missing (must equal the missing set)')
    ap.add_argument('--n-boot', type=int, default=EC.N_BOOT)
    ap.add_argument('--seed', type=int, default=EC.SEED)
    a = ap.parse_args(argv)
    t_all = time.time()
    directions = [x.strip() for x in a.directions.split(',') if x.strip()]
    guard = plan_guard(a.passes, a.runs, directions, a.allow_missing)  # refuses (SystemExit) before anything is evaluated
    same_lab_root = {'camargo': a.a7, 'dimitrov': a.dim_full}
    R = dict(created=now(), n_boot=a.n_boot, seed=a.seed, splits=list(EC.SPLITS), arms=list(ARMS), treatments=list(TREATMENTS),
             pairs=[f'{x}/{y}' for x, y in PAIRS], primary_pairs=[f'{x}/{y}' for x, y in PRIMARY_PAIRS],
             penalty_pairs=[f'P_{x}/{y}' for x, y in PENALTY_PAIRS], gate_split=GATE_SPLIT, guard=guard,
             confounds=CONFOUNDS, confound_rules=CONFOUND_RULES, reading_rules=READING_RULES, validation_exposure=VALIDATION_EXPOSURE,
             two_subject_note=EC.TWO_SUBJECT_NOTE, directions={}, definition=(
                 'per (direction, treatment, arm): squared errors averaged over the three source seeds frame by frame on the target\'s '
                 'usable frames, pooled RMSE sqrt(sum SSE / (3 n)) with a subject bootstrap 95 % CI (NBOOT resamples, seed SEED); ratios '
                 'with the paired subject bootstrap; reading by the CI against 1, no margin; R2 = 1 - MSE_model / MSE_trivial (trivial = '
                 'constant mean target of the target\'s training split), CI from the paired bootstrap of the RMSE ratio; gate: val R2 > 0; '
                 'loses_less: P = (who_transferred / who_same-lab) / (ref_transferred / ref_same-lab) with one shared paired subject '
                 'resample, read by the CI against 1 ("loses less" when the upper bound is below 1); two-subject rule for splits with at '
                 'most two subjects').replace('NBOOT', str(a.n_boot)).replace('SEED', str(a.seed)))
    if os.path.exists(a.alignment):
        al = EC.read_json(a.alignment)
        R['alignment'] = {k: al.get(k) for k in ('created', 'definition', 'camargo', 'dimitrov', 'walk_flagged', 'norm_flagged')}
        R['alignment']['path'] = os.path.abspath(a.alignment)
    for direction in directions:
        D = DIRECTIONS[direction]
        tgt = EC.DATASETS[D['target']]
        print(f'== {direction}: target {tgt["dir"]}', flush=True)
        data = EC.Data(tgt['dir'], prefix=tgt['subject_prefix'])
        tau0n = np.load(os.path.join(tgt['dir'], 'tau0n.npy'), mmap_mode='r')
        if tau0n.shape != (data.n_frames, 3):
            raise SystemExit(f'tau0n.npy shape {tau0n.shape} != ({data.n_frames}, 3)')
        src_arms = arms_of(SELECTION[D['source']])
        tgt_arms = arms_of(SELECTION[D['target']])
        passes, sk1, infos = collect_passes(a.runs, direction, src_arms)
        same_lab, sk2 = collect_same_lab(same_lab_root[D['target']], tgt_arms)
        found = {t: {arm: sorted(d) for arm, d in by.items()} for t, by in passes.items()}
        print(f'  source arms {src_arms}\n  passes found: {found}\n  same-lab: {{{", ".join(f"{g}: {sorted(d)}" for g, d in same_lab.items())}}}\n'
              f'  skipped: {len(sk1) + len(sk2)}', flush=True)
        per_split, gate = evaluate_direction(direction, data, passes, same_lab, tau0n, a.n_boot, a.seed)
        R['directions'][direction] = dict(
            source=D['source'], target=D['target'], target_dataset=tgt['dir'], target_dataset_created=data.meta.get('created'),
            target_name=tgt['name'], target_rate_hz=tgt['rate_hz'], source_rate_hz=EC.DATASETS[D['source']]['rate_hz'],
            source_arms=src_arms, target_arms=tgt_arms, passes_found=found, same_lab_found={g: sorted(d) for g, d in same_lab.items()},
            missing=[f'{t}/{arm}' for t in TREATMENTS for arm in ARMS if arm not in passes.get(t, {})], skipped={**sk1, **sk2},
            pass_info=infos, gate=gate, per_split=per_split)
        for t in TREATMENTS:
            print(f'  gate {t}: ' + ', '.join(f"{arm}={'ok' if g['passed'] else 'FAILED'}" for arm, g in gate[t].items()), flush=True)
    prim = {}
    for direction, blk in R['directions'].items():
        tp = blk['per_split'].get('test_primary', {}).get('treatments', {}).get('T2', {})
        prim[direction] = {f'{x}/{y}': tp.get('ratios', {}).get(f'{x}/{y}') for x, y in PRIMARY_PAIRS}
        prim[direction].update({f'P_{x}/{y}': (tp.get('loses_less') or {}).get(f'P_{x}/{y}') for x, y in PENALTY_PAIRS})
    R['primary'] = dict(treatment='T2', split='test_primary', pairs=[f'{x}/{y}' for x, y in PRIMARY_PAIRS],
                        penalty_pairs=[f'P_{x}/{y}' for x, y in PENALTY_PAIRS], per_direction=prim,
                        rule=('four primary cells (direction x pair) read separately by the CI against 1 when both arms pass the gate; the '
                              '"loses less" question is read from P_BG and P_BA only; a general sentence only when both directions agree'))
    R['seconds'] = round(time.time() - t_all, 1)
    os.makedirs(a.out, exist_ok=True)
    EC.write_json(os.path.join(a.out, 'transfer.json'), R)
    print('written', os.path.join(a.out, 'transfer.json'), f'in {R["seconds"]} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
