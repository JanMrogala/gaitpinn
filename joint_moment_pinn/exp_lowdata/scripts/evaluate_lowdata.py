#!/usr/bin/env python3
"""evaluate_lowdata.py - learning-curve evaluation of exp_lowdata (exp_lowdata/PRE_SPEC.md with its notes of 2026-11-01;
camargo A11, dimitrov D5).

Camargo panel: the fetched child runs (results_lowdata -> exp_lowdata/runs, names s4_n<k>_d<j>_<model>_<config>_s<seed>,
seed = draw) plus the A7 selected runs as the 18-subject point.  Dimitrov panel: the Step-24 S4 runs plus the Step-24
selected runs (no new runs), re-evaluated with this code and compared with dimitrov/results/eval_files/secondary.json
S4 (Q3).

Per (dataset, split, arm, size): per-draw per-subject squared-error sums; the draw average of the squared errors is the
mean of the per-draw sums, so every pooled quantity is a mean over the chosen draws.  Pooled RMSE with the subject
bootstrap (exp_common/evalcommon.boot_rmse), per-draw and per-joint RMSE.  Ratios at equal size (B/G, D/G, B/A@B, B/A,
E/G, A/G) with the paired subject bootstrap over the draws both arms share (incomplete cells marked, missing runs
named), per-draw ratio CIs with a draw-consistency count, and the interaction I_k = (pair at k) / (pair at full) with
one shared resample (evalcommon.boot_double_ratio).  Every RMSE and ratio is also computed on the never-trained
subset (the dataset's validation subjects, which no run of any size saw in training).  Reach statistic (pooled,
per draw, never-trained) and the log-log slopes (descriptive, no CI).  Stop reasons per run and per (arm, size); the
primary cell is flagged if any of its runs hit max_epochs.  Primary: Camargo test_primary B/G at k = 1.

Guard: with the Camargo panel the evaluator refuses to compute anything unless every run of
camargo_data/configs_lowdata/plan.csv and every full-point run is finished, or --allow-missing names exactly the
missing runs (they are then named in lowdata.json and the affected cells are marked incomplete).

Writes <out>/lowdata.json (every report number comes from this file).  Everything read from run directories is
untrusted data (json.load, np.load(allow_pickle=False)).

Usage
  python3 -I -B evaluate_lowdata.py --runs exp_lowdata/runs --a7 camargo_data/lumi_results_a7
      --dim-s4 dimitrov_data/lumi_results_s4 --dim-full dimitrov_data/lumi_results
      --secondary dimitrov/results/eval_files/secondary.json --out exp_lowdata/results/eval_files
      [--datasets camargo,dimitrov] [--n-boot 10000] [--seed 0] [--allow-missing run1,run2]
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, csv, datetime, math, re, time  # noqa: E402
import numpy as np  # noqa: E402
import evalcommon as EC  # noqa: E402

S4_RUN = re.compile(r'^s4_n(\d+)_d(\d+)_([A-Za-z]+)_(.+)_s(\d+)$')
ARMS = ('A', 'A@B', 'B', 'D', 'E', 'G')
PAIRS = (('B', 'G'), ('D', 'G'), ('B', 'A@B'), ('B', 'A'), ('E', 'G'), ('A', 'G'))
INTERACTION_PAIRS = (('B', 'G'), ('D', 'G'), ('B', 'A@B'))
COMPARATOR = 'G'
EXPECTED_DRAWS = (0, 1, 2)
CAPPED = 'max_epochs'
PRIMARY = dict(dataset='camargo', split='test_primary', pair='B/G', size=1)
PANELS = {
    'camargo': dict(selection=os.path.join(EC.PROJECT, 'camargo_data', 'eval_a7', 'stage1', 'selection.json'),
                    note='children of 1, 2, 4, 9 training subjects x 3 draws (make_subsets_cam.py), full point = A7 seeds 0-2'),
    'dimitrov': dict(selection=os.path.join(EC.PROJECT, 'dimitrov_data', 'eval', 'stage1_blind', 'selection.json'),
                     note='Step-24 S4 children of 1, 2, 4 training subjects x 3 draws (s4_subsets_dim.py), full point = Step-24 seeds 0-2; '
                          'no new runs; A@B exists only at the full point (single marker)'),
}
DIMITROV_CAVEAT = ('Dimitrov 2023: the Step-24 kill criterion fired (kernel ridge validation R2 below 0.8 on both the knee and the ankle, see '
                   'dimitrov/results/eval_files/gates_final.json kill_criteria), so the dataset is underpowered for this question; '
                   'its height input is a hip-to-ankle proxy and level walking and ramps were recorded in different sessions '
                   '(session confound, dimitrov/PRE_SPEC.md)')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def arms_of(selection_path):
    """arm -> (model, config_id) from a selection.json; A@B = model A at B's configuration."""
    sel = EC.read_json(selection_path)   # flat dict model -> config_id (stage-1 selection)
    arms = {}
    for m in ('A', 'B', 'D', 'E', 'G'):
        v = sel.get(m)
        if isinstance(v, dict):
            v = v.get('config_id')
        if v:
            arms[m] = dict(model=m, config_id=str(v))
    if 'B' in arms:
        arms['A@B'] = dict(model='A', config_id=arms['B']['config_id'])
    return arms


def collect_children(root, arms):
    """arm -> size -> draw -> run dir, from s4_n<k>_d<j>_<model>_<config>_s<seed> directories with done.txt; also the
    training subjects of every (size, draw) as recorded in the configs (checked for agreement across arms)."""
    lookup = {(a['model'], a['config_id']): name for name, a in arms.items()}
    runs, skipped, subjects, conflicts = {}, {}, {}, {}
    if not root or not os.path.isdir(root):
        return runs, {'_root': f'no directory {root}'}, subjects
    for p in sorted(os.listdir(root)):
        d = os.path.join(root, p)
        if not os.path.isdir(d):
            continue
        m = S4_RUN.match(p)
        if not m:
            skipped[p] = 'name does not match s4_n<k>_d<j>_<model>_<config>_s<seed>'
            continue
        if not EC.run_done(d):
            skipped[p] = 'unfinished (no done.txt or metrics.json)'
            continue
        cfg = EC.read_json(os.path.join(d, 'config.json'))
        s4 = cfg.get('s4') or {}
        size = int(s4.get('size', m.group(1)))
        draw = int(s4.get('draw', m.group(2)))
        model = str(cfg.get('model', m.group(3)))
        cid = str(cfg.get('config_id', m.group(4)))
        seed = int(cfg.get('seed', m.group(5)))
        arm = lookup.get((model, cid))
        if arm is None:
            skipped[p] = f'not an arm of this experiment ({model} {cid})'
            continue
        if seed != draw:
            skipped[p] = f'seed {seed} != draw {draw}'
            continue
        if draw in runs.get(arm, {}).get(size, {}):
            skipped[p] = f'duplicate of {os.path.basename(runs[arm][size][draw])}'
            continue
        runs.setdefault(arm, {}).setdefault(size, {})[draw] = d
        ts = sorted(str(x) for x in (s4.get('train_subjects') or []))
        if ts:
            prev = subjects.get((size, draw))
            if prev is not None and prev != ts:
                conflicts[p] = f'train_subjects {ts} differ from {prev}'
            subjects[(size, draw)] = ts
    if conflicts:
        skipped['_train_subject_conflicts'] = conflicts
    return runs, skipped, subjects


def collect_full(root, arms, full_size):
    """arm -> {full_size: {seed: run dir}} from <model>_<config>_s<seed> directories."""
    runs, skipped = {}, {}
    if not root or not os.path.isdir(root):
        return runs, {'_root': f'no directory {root}'}
    lookup = {(a['model'], a['config_id']): name for name, a in arms.items()}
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
        runs.setdefault(arm, {}).setdefault(full_size, {})[seed] = d
    return runs, skipped


def merge(a, b):
    out = {k: {s: dict(v) for s, v in d.items()} for k, d in a.items()}
    for arm, d in b.items():
        for size, dr in d.items():
            out.setdefault(arm, {}).setdefault(size, {}).update(dr)
    return out


def expected_name(name, arm, arms, size, draw, full_size):
    """Run name a missing (arm, size, draw) would have had (for the incomplete-cell notes)."""
    model, cid = arms[arm]['model'], arms[arm]['config_id']
    if size == full_size:
        return f'{model}_{cid}_s{draw}'
    return f's4_n{size}_d{draw}_{model}_{cid}_s{draw}'


def plan_guard(plan_path, runs_root, a7_root, arms, full_size, allow_missing):
    """Refuse to evaluate the Camargo panel unless every planned child run and every full-point run is finished, or
    --allow-missing names exactly the missing set (exp_lowdata note 2026-11-01T23:56:42Z item 9)."""
    with open(plan_path) as fh:
        rows = list(csv.DictReader(fh))
    planned = [r['run_name'] for r in rows]
    missing = [n for n in planned if not EC.run_done(os.path.join(runs_root, n))]
    full_expected = []
    for arm in ARMS:
        if arm not in arms:
            continue
        for s in EXPECTED_DRAWS:
            n = expected_name('camargo', arm, arms, full_size, s, full_size)
            full_expected.append(n)
            if not EC.run_done(os.path.join(a7_root, n)):
                missing.append(f'a7:{n}')
    allowed = sorted({x.strip() for x in (allow_missing or '').split(',') if x.strip()})
    if missing and sorted(set(missing)) != allowed:
        raise SystemExit('REFUSED (exp_lowdata PRE_SPEC note item 9): %d of %d planned runs are missing or unfinished:\n  %s\n'
                         'nothing was evaluated; rerun with --allow-missing %s to evaluate anyway (the missing runs are then named '
                         'in lowdata.json and the affected cells are marked incomplete)'
                         % (len(missing), len(planned) + len(full_expected), '\n  '.join(missing), ','.join(sorted(set(missing)))))
    if allowed and not missing:
        raise SystemExit(f'--allow-missing names {allowed} but every planned run is present; drop the flag')
    return dict(plan=os.path.abspath(plan_path), n_planned_children=len(planned), n_planned_full=len(full_expected),
                missing=sorted(set(missing)), allow_missing=allowed, rows=rows)


def polyfit_loglog(points):
    pts = [(k, v) for k, v in points if EC.isfin(v) and v > 0 and k > 0]
    if len(pts) < 2:
        return None
    x = np.log([p[0] for p in pts])
    y = np.log([p[1] for p in pts])
    co = np.polyfit(x, y, 1)
    return dict(slope=float(co[0]), intercept=float(co[1]), n_points=len(pts), sizes=[int(p[0]) for p in pts])


def draw_consistency(per_draw, pooled_pos, n_subjects=None):
    if n_subjects is not None and n_subjects <= 2:
        # two-subject rule (exp_lowdata note item 4): the per-draw "CIs" are two-subject ranges and are not read
        return dict(n_draws=len(per_draw), n_below=None, n_cover=None, n_above=None, pooled_position=None, consistent=None, qualifier='',
                    ci_read=False, note='not read (two subjects; per-draw CIs are two-subject ranges)')
    pos = [v.get('position') for v in per_draw.values()]
    n_below = sum(p == 'below' for p in pos)
    n_cover = sum(p == 'covers' for p in pos)
    n_above = sum(p == 'above' for p in pos)
    consistent = len(pos) > 0 and all(p == pooled_pos for p in pos)
    return dict(n_draws=len(pos), n_below=n_below, n_cover=n_cover, n_above=n_above, pooled_position=pooled_pos, consistent=consistent,
                qualifier='' if consistent or pooled_pos == 'covers' else 'not consistent across draws',
                rule='pooled "lower"/"higher" is qualified "not consistent across draws" unless every per-draw CI falls on the same side '
                     '(exp_lowdata note item 4); seed = draw, so the per-draw CIs mix draw and seed')


def evaluate_split(name, sp, data, runs, arms, n_boot, seed, full_size, never_mask, never_names, train_subjects_of):
    """All statistics of one split; see the module docstring."""
    t0 = time.time()
    si = data.sp[sp]['si']
    N = np.bincount(si, minlength=data.n_subj).astype(np.float64)
    split_subjects = set(data.sp[sp]['subjects'])
    never_here = sorted(split_subjects & set(never_names))
    nt_mask = never_mask & (N > 0)
    per_draw, per_draw_rmse, run_names, nonfinite, bad = {}, {}, {}, {}, {}
    for arm in ARMS:
        for size in sorted(runs.get(arm, {})):
            for dr in sorted(runs[arm][size]):
                d = runs[arm][size][dr]
                try:
                    pred = EC.load_pred(d, sp, data)
                except (ValueError, OSError) as e:
                    bad[os.path.basename(d)] = str(e)
                    continue
                e2 = data.e2_of(sp, pred)
                nf = int((~np.isfinite(e2)).any(axis=1).sum())
                if nf:
                    nonfinite[os.path.basename(d)] = nf
                sse, _ = EC.subject_sse(e2, si, data.n_subj)
                per_draw.setdefault((arm, size), {})[int(dr)] = sse
                per_draw_rmse.setdefault((arm, size), {})[int(dr)] = float(math.sqrt(e2.mean()))
                run_names.setdefault((arm, size), {})[int(dr)] = os.path.basename(d)

    def mean_sse(arm, size, draws, mask=None):
        s = np.mean([per_draw[(arm, size)][d] for d in draws], axis=0)
        return (s[mask], N[mask]) if mask is not None else (s, N)

    def missing_of(arm, size, draws):
        return [expected_name(name, arm, arms, size, d, full_size) for d in EXPECTED_DRAWS if d not in draws]

    def rmse_block(sse, n, mask=None):
        b = EC.boot_rmse(sse, n, n_boot, seed)
        out = dict(rmse=b['rmse'], ci95=b['ci95'], n_subjects=b['n_subjects'], n_frames=b['n_frames'],
                   per_subject_rmse=b.get('per_subject_rmse'), per_joint_rmse=EC.per_joint_rmse(sse, n))
        if mask is not None:
            out['subjects'] = [data.subject_names[i] for i in np.flatnonzero(mask)]
        return out

    # ---- RMSE per (arm, size)
    rmse = {}
    for (arm, size), dd in sorted(per_draw.items(), key=lambda kv: (ARMS.index(kv[0][0]), kv[0][1])):
        draws = sorted(dd)
        sse, n = mean_sse(arm, size, draws)
        blk = rmse_block(sse, n)
        blk.update(n_draws=len(draws), draws=draws, per_draw_rmse=[per_draw_rmse[(arm, size)][d] for d in draws],
                   full_data=(size == full_size), runs=[run_names[(arm, size)][d] for d in draws],
                   complete=(set(draws) == set(EXPECTED_DRAWS)))
        if not blk['complete']:
            blk['note'] = f'incomplete ({len(draws)} of {len(EXPECTED_DRAWS)} draws)'
            blk['missing_runs'] = missing_of(arm, size, draws)
        blk['per_draw'] = {}
        for d in draws:
            pb = rmse_block(per_draw[(arm, size)][d], N)
            pb_nt = rmse_block(per_draw[(arm, size)][d][nt_mask], N[nt_mask], nt_mask) if nt_mask.any() else None
            blk['per_draw'][str(d)] = dict(run=run_names[(arm, size)][d], rmse=pb['rmse'], ci95=pb['ci95'], per_joint_rmse=pb['per_joint_rmse'],
                                           n_subjects=pb['n_subjects'], per_subject_rmse=pb.get('per_subject_rmse'),
                                           never_trained=({k: pb_nt[k] for k in ('rmse', 'ci95', 'n_subjects', 'n_frames', 'per_subject_rmse')}
                                                          if pb_nt else None))
        if nt_mask.any():
            s_nt, n_nt = mean_sse(arm, size, draws, nt_mask)
            blk['never_trained'] = rmse_block(s_nt, n_nt, nt_mask)
        else:
            blk['never_trained'] = None
        rmse.setdefault(arm, {})[str(size)] = blk

    # ---- paired ratios at equal size
    def paired(arm_a, arm_b, size, draws, mask=None, who=None, ref=None):
        s1, n1 = mean_sse(arm_a, size, draws, mask)
        s2, _ = mean_sse(arm_b, size, draws, mask)
        r = EC.boot_ratio(s1, s2, n1, n_boot, seed)
        r['reading'] = EC.reading(r['ratio'], r['ci95'], who or arm_a, ref or arm_b)
        r['position'] = EC.ci_position(r['ci95'])
        r['draws'] = list(draws)
        return r

    ratios = {}
    for a_, b_ in PAIRS:
        key = f'{a_}/{b_}'
        sizes = sorted({s for (arm, s) in per_draw if arm == a_} & {s for (arm, s) in per_draw if arm == b_})
        for size in sizes:
            shared = sorted(set(per_draw[(a_, size)]) & set(per_draw[(b_, size)]))
            if not shared:
                ratios.setdefault(key, {})[str(size)] = dict(note='no shared draws; not computed', reading='not available',
                                                            draws_a=sorted(per_draw[(a_, size)]), draws_b=sorted(per_draw[(b_, size)]))
                continue
            r = paired(a_, b_, size, shared)
            r['full_data'] = (size == full_size)
            r['complete'] = (set(shared) == set(EXPECTED_DRAWS))
            if not r['complete']:
                r['note'] = f'incomplete ({len(shared)} of {len(EXPECTED_DRAWS)} draws)'
                r['missing_runs'] = sorted(set(missing_of(a_, size, shared) + missing_of(b_, size, shared)))
            r['per_draw'] = {}
            for d in shared:
                pr = EC.boot_ratio(per_draw[(a_, size)][d], per_draw[(b_, size)][d], N, n_boot, seed)
                r['per_draw'][str(d)] = dict(ratio=pr['ratio'], ci95=pr['ci95'], position=EC.ci_position(pr['ci95']),
                                             reading=EC.reading(pr['ratio'], pr['ci95'], a_, b_), n_subjects=pr['n_subjects'],
                                             runs=[run_names[(a_, size)][d], run_names[(b_, size)][d]])
            r['draw_consistency'] = draw_consistency(r['per_draw'], r['position'], r['n_subjects'])
            r['reading_qualified'] = ('not read (two subjects)' if r['n_subjects'] <= 2 else
                                      r['reading'] + (f" ({r['draw_consistency']['qualifier']})" if r['draw_consistency']['qualifier'] else ''))
            if nt_mask.any():
                rn = paired(a_, b_, size, shared, nt_mask)
                rn['subjects'] = [data.subject_names[i] for i in np.flatnonzero(nt_mask)]
                rn['per_draw'] = {}
                for d in shared:
                    pr = EC.boot_ratio(per_draw[(a_, size)][d][nt_mask], per_draw[(b_, size)][d][nt_mask], N[nt_mask], n_boot, seed)
                    rn['per_draw'][str(d)] = dict(ratio=pr['ratio'], ci95=pr['ci95'], position=EC.ci_position(pr['ci95']), n_subjects=pr['n_subjects'],
                                                  per_subject_mse1=pr.get('per_subject_mse1'), per_subject_mse2=pr.get('per_subject_mse2'))
                rn['draw_consistency'] = draw_consistency(rn['per_draw'], rn['position'], rn['n_subjects'])
                rn['reading_qualified'] = ('not read (two subjects)' if rn['n_subjects'] <= 2 else
                                           rn['reading'] + (f" ({rn['draw_consistency']['qualifier']})" if rn['draw_consistency']['qualifier'] else ''))
                r['never_trained'] = rn
            else:
                r['never_trained'] = None
            ratios.setdefault(key, {})[str(size)] = r

    # ---- interaction I_k = (pair at k) / (pair at full), one shared paired resample over four per-subject SSE vectors
    interaction = {}
    for a_, b_ in INTERACTION_PAIRS:
        key = f'{a_}/{b_}'
        if (a_, full_size) not in per_draw or (b_, full_size) not in per_draw:
            interaction[key] = dict(note=f'{a_} or {b_} has no full-data runs; not computed')
            continue
        shared_full = sorted(set(per_draw[(a_, full_size)]) & set(per_draw[(b_, full_size)]))
        if not shared_full:
            interaction[key] = dict(note='no shared seeds at the full point; not computed')
            continue
        sf_a, _ = mean_sse(a_, full_size, shared_full)
        sf_b, _ = mean_sse(b_, full_size, shared_full)
        sizes = sorted({s for (arm, s) in per_draw if arm == a_} & {s for (arm, s) in per_draw if arm == b_} - {full_size})
        blk = {}
        for k in sizes:
            shared = sorted(set(per_draw[(a_, k)]) & set(per_draw[(b_, k)]))
            if not shared:
                blk[str(k)] = dict(note='no shared draws at k; not computed')
                continue
            sk_a, _ = mean_sse(a_, k, shared)
            sk_b, _ = mean_sse(b_, k, shared)
            I = EC.boot_double_ratio(sk_a, sk_b, sf_a, sf_b, N, n_boot, seed)
            I['reading'] = EC.reading_interaction(I['ratio'], I['ci95'], key, k, full_size)
            I['position'] = EC.ci_position(I['ci95'])
            I['draws_k'], I['draws_full'] = shared, shared_full
            I['complete'] = (set(shared) == set(EXPECTED_DRAWS) and set(shared_full) == set(EXPECTED_DRAWS))
            if not I['complete']:
                I['note'] = 'incomplete (%d of %d draws at k, %d of %d at full)' % (len(shared), len(EXPECTED_DRAWS), len(shared_full), len(EXPECTED_DRAWS))
            I['definition'] = ('sqrt[(sum eA_k / sum eB_k) / (sum eA_full / sum eB_full)] over the resampled subjects, one shared paired subject '
                               'resample over the four per-subject SSE vectors; "lower" = the pair ratio is lower at k than at full')
            if nt_mask.any():
                In = EC.boot_double_ratio(sk_a[nt_mask], sk_b[nt_mask], sf_a[nt_mask], sf_b[nt_mask], N[nt_mask], n_boot, seed)
                In['reading'] = EC.reading_interaction(In['ratio'], In['ci95'], key, k, full_size)
                In['position'] = EC.ci_position(In['ci95'])
                In['subjects'] = [data.subject_names[i] for i in np.flatnonzero(nt_mask)]
                I['never_trained'] = In
            else:
                I['never_trained'] = None
            blk[str(k)] = I
        interaction[key] = blk

    # ---- reach: smallest size whose CI lower bound is at or below the comparator's full-data pooled RMSE
    base_blk = rmse.get(COMPARATOR, {}).get(str(full_size))
    base = base_blk['rmse'] if base_blk else None
    base_nt = (base_blk.get('never_trained') or {}).get('rmse') if base_blk else None
    # two-subject rule (note items 3-4): with at most two subjects (Dimitrov validation split, Dimitrov never-trained subset
    # P03/P08) the CI lower bound is a two-subject range, so no reach is read there
    two_split = len(split_subjects) <= 2
    two_nt = len(never_here) <= 2
    reach = {}
    for arm, by_size in rmse.items():
        sizes = sorted(by_size, key=int)

        def first(cond):
            for s in sizes:
                if cond(by_size[s]):
                    return int(s)
            return None
        if two_split:
            k_pool, per_dr, consistent = None, {str(d): None for d in EXPECTED_DRAWS}, None
        else:
            k_pool = first(lambda v: base is not None and EC.isfin(v['ci95'][0]) and v['ci95'][0] <= base)
            per_dr = {}
            for d in EXPECTED_DRAWS:
                per_dr[str(d)] = first(lambda v, d=d: base is not None and str(d) in v['per_draw'] and EC.isfin(v['per_draw'][str(d)]['ci95'][0])
                                       and v['per_draw'][str(d)]['ci95'][0] <= base)
            vals = [x for x in per_dr.values()]
            consistent = (len(set(vals)) == 1 and vals[0] == k_pool)
        if not nt_mask.any() or two_nt:
            k_nt, per_dr_nt, consistent_nt = None, None, None
        else:
            k_nt = first(lambda v: base_nt is not None and v.get('never_trained') and EC.isfin(v['never_trained']['ci95'][0])
                         and v['never_trained']['ci95'][0] <= base_nt)
            per_dr_nt = {}
            for d in EXPECTED_DRAWS:
                per_dr_nt[str(d)] = first(lambda v, d=d: base_nt is not None and isinstance((v['per_draw'].get(str(d)) or {}).get('never_trained'), dict)
                                          and EC.isfin(v['per_draw'][str(d)]['never_trained']['ci95'][0])
                                          and v['per_draw'][str(d)]['never_trained']['ci95'][0] <= base_nt)
            vn = [x for x in per_dr_nt.values()]
            consistent_nt = (len(set(vn)) == 1 and vn[0] == k_nt)
        reach[arm] = dict(k=k_pool, per_draw=per_dr, consistent_across_draws=consistent, ci_read=not two_split,
                          not_read=('two subjects' if two_split else None),
                          never_trained_k=k_nt, never_trained_per_draw=per_dr_nt, never_trained_consistent_across_draws=consistent_nt,
                          never_trained_ci_read=bool(nt_mask.any() and not two_nt),
                          never_trained_not_read=('two subjects' if (nt_mask.any() and two_nt) else None),
                          is_reference=(arm == COMPARATOR),
                          rule='smallest k whose RMSE CI lower bound is at or below the comparator\'s full-data pooled RMSE of the same subset; '
                               'not read with at most two subjects')
    # ---- slopes (descriptive, no CI)
    slope = {}
    for arm, by_size in rmse.items():
        s = polyfit_loglog([(int(k), v['rmse']) for k, v in by_size.items()])
        if s:
            s['note'] = 'least squares of log RMSE on log training subjects, descriptive, no CI' + \
                        ('; E is fitted on at most 50 000 subsampled frames, so its slope is not comparable with the other arms' if arm == 'E' else '')
            slope[arm] = s
    ratio_slope = {}
    for a_, b_ in INTERACTION_PAIRS:
        key = f'{a_}/{b_}'
        pts = [(int(k), v['ratio']) for k, v in ratios.get(key, {}).items() if 'ratio' in v]
        s = polyfit_loglog(pts)
        if s:
            s['slope_difference'] = (slope[a_]['slope'] - slope[b_]['slope']) if a_ in slope and b_ in slope else None
            s['note'] = 'least squares of log(ratio) on log training subjects; equals slope(a) - slope(b) when both arms have the same sizes; descriptive, no CI'
            ratio_slope[key] = s
    # ---- the same slopes on the never-trained subset (note item 3); descriptive, no CI, so no two-subject gate
    slope_nt, ratio_slope_nt = {}, {}
    if nt_mask.any():
        for arm, by_size in rmse.items():
            s = polyfit_loglog([(int(k), v['never_trained']['rmse']) for k, v in by_size.items() if v.get('never_trained')])
            if s:
                s['note'] = 'never-trained subset; least squares of log RMSE on log training subjects, descriptive, no CI' + \
                            ('; E is fitted on at most 50 000 subsampled frames, so its slope is not comparable with the other arms' if arm == 'E' else '')
                slope_nt[arm] = s
        for a_, b_ in INTERACTION_PAIRS:
            key = f'{a_}/{b_}'
            pts = [(int(k), v['never_trained']['ratio']) for k, v in ratios.get(key, {}).items()
                   if isinstance(v.get('never_trained'), dict) and v['never_trained'].get('ratio') is not None]
            s = polyfit_loglog(pts)
            if s:
                s['slope_difference'] = (slope_nt[a_]['slope'] - slope_nt[b_]['slope']) if a_ in slope_nt and b_ in slope_nt else None
                s['note'] = 'never-trained subset; least squares of log(ratio) on log training subjects; descriptive, no CI'
                ratio_slope_nt[key] = s
    # ---- seen-in-training counts per (size, draw)
    seen = {}
    for (size, draw), ts in sorted(train_subjects_of.items()):
        inter = sorted(set(ts) & split_subjects)
        seen.setdefault(str(size), {})[str(draw)] = dict(n_seen=len(inter), seen=inter, n_split_subjects=len(split_subjects), train_subjects=ts)
    out = dict(rmse=rmse, ratios=ratios, interaction=interaction, reach=reach, comparator=COMPARATOR, comparator_full_data_rmse=base,
               comparator_full_data_rmse_never_trained=base_nt, slope=slope, ratio_slope=ratio_slope,
               slope_never_trained=slope_nt, ratio_slope_never_trained=ratio_slope_nt, bad_runs=bad,
               nonfinite_prediction_rows=nonfinite, n_frames=int(data.sp[sp]['n']), n_subjects=len(split_subjects),
               subjects=sorted(split_subjects), seen_in_training=seen,
               never_trained=dict(subjects=never_here, n_subjects=len(never_here), n_frames=int(N[nt_mask].sum()),
                                  definition='the dataset\'s validation subjects (meta split_definition val_subjects): no run of any size saw them in training',
                                  identical_to_full_split=(set(never_here) == split_subjects)),
               seconds=round(time.time() - t0, 1))
    print(f'  {name} {sp}: {sum(len(v) for v in rmse.values())} (arm, size) points, {sum(len(v) for v in ratios.values())} ratios, '
          f'{len(bad)} bad runs, {time.time() - t0:.1f} s', flush=True)
    return out


def evaluate_panel(name, data, runs, arms, n_boot, seed, full_size, never_names, train_subjects_of):
    never_mask = np.zeros(data.n_subj, dtype=bool)
    for s in never_names:
        if s in data.subject_names:
            never_mask[data.subject_names.index(s)] = True
    return {sp: evaluate_split(name, sp, data, runs, arms, n_boot, seed, full_size, never_mask, never_names, train_subjects_of)
            for sp in EC.SPLITS}


def compare_with_secondary(panel, secondary_path, arms, name, data, runs, seed, full_size, n_boot_here, never_names, train_subjects_of):
    """Q3: largest absolute difference between this evaluation and secondary.json S4 (RMSE, CI, per-draw RMSE, B/G ratio).
    secondary.json records its own bootstrap size (Step 24 ran the secondary outcomes with 1000 resamples); the point
    estimates do not depend on it, the CIs do, so the comparison is made at secondary.json's n_boot (the panel is
    re-evaluated at that size for the check only) and the experiment's own panel keeps n_boot_here."""
    if not secondary_path or not os.path.exists(secondary_path):
        return dict(note=f'no secondary.json at {secondary_path}')
    sec = EC.read_json(secondary_path)
    sec_boot = int(sec.get('n_boot') or 0)
    sec_seed = int(sec.get('seed') or 0)
    if sec_boot and (sec_boot != n_boot_here or sec_seed != seed):
        print(f'  Q3: secondary.json used n_boot {sec_boot}, seed {sec_seed}; re-evaluating the panel at that size for the check', flush=True)
        panel = evaluate_panel(name + ' (Q3 check)', data, runs, arms, sec_boot, sec_seed, full_size, never_names, train_subjects_of)
    s4 = (sec.get('S4') or {}).get('sizes') or {}
    comp = sec.get('comparator')
    diffs = []
    n = 0
    for sp, blk in s4.items():
        mine = panel.get(sp)
        if mine is None:
            continue
        for model, by_size in (blk.get('per_model') or {}).items():
            if model not in arms:
                continue
            for size, v in by_size.items():
                m = mine['rmse'].get(model, {}).get(size)
                if m is None:
                    diffs.append(dict(where=f'{sp} {model} n={size}', diff=None, note='missing here'))
                    continue
                d = [abs(v['rmse'] - m['rmse']), abs(v['ci95'][0] - m['ci95'][0]), abs(v['ci95'][1] - m['ci95'][1])]
                if len(v.get('per_draw_rmse', [])) == len(m['per_draw_rmse']):
                    d += [abs(x - y) for x, y in zip(v['per_draw_rmse'], m['per_draw_rmse'])]
                else:
                    diffs.append(dict(where=f'{sp} {model} n={size}', diff=None, note='per_draw_rmse length differs'))
                diffs.append(dict(where=f'{sp} {model} n={size}', diff=max(d)))
                n += 1
        if comp == COMPARATOR:
            for size, r in (blk.get('B_vs_comparator') or {}).items():
                m = mine['ratios'].get(f'B/{COMPARATOR}', {}).get(size)
                if m is None or 'ratio' not in m:
                    diffs.append(dict(where=f'{sp} B/{comp} n={size}', diff=None, note='missing here'))
                    continue
                diffs.append(dict(where=f'{sp} B/{comp} n={size}',
                                  diff=max(abs(r['ratio'] - m['ratio']), abs(r['ci95'][0] - m['ci95'][0]), abs(r['ci95'][1] - m['ci95'][1]))))
                n += 1
    finite = [d['diff'] for d in diffs if d['diff'] is not None]
    return dict(secondary=os.path.abspath(secondary_path), secondary_created=sec.get('created'), comparator_in_secondary=comp,
                secondary_n_boot=sec_boot, secondary_seed=sec_seed, panel_n_boot=n_boot_here,
                compared_at_n_boot=sec_boot or n_boot_here,
                n_compared=n, max_abs_diff=max(finite) if finite else None, tolerance=1e-6,
                passed=bool(finite) and max(finite) <= 1e-6 and not any(d['diff'] is None for d in diffs),
                details=diffs)


def runs_table(runs):
    rows = []
    for arm, by_size in runs.items():
        for size, dr in by_size.items():
            for d, path in dr.items():
                try:
                    info = EC.run_info(path)
                    cfg = EC.read_json(os.path.join(path, 'config.json'))
                    hp = cfg.get('hparams') or {}
                    info['max_epochs'] = hp.get('max_epochs', cfg.get('max_epochs'))
                    info['patience'] = hp.get('patience', cfg.get('patience'))
                    met = EC.read_json(os.path.join(path, 'metrics.json'))
                    res = met.get('resources') or {}
                    info['npar'] = res.get('npar')
                    info['slurm_job_id'] = res.get('slurm_job_id')
                    info['capped'] = (str(info.get('stop_reason')) == CAPPED)
                except (OSError, ValueError) as e:
                    info = dict(error=str(e))
                rows.append(dict(run=os.path.basename(path), arm=arm, size=int(size), draw=int(d), **info))
    return sorted(rows, key=lambda r: (ARMS.index(r['arm']) if r['arm'] in ARMS else 99, r['size'], r['draw']))


def stop_summary(rows, arms_prim=('B', COMPARATOR), size_prim=1):
    """Stop reasons per (arm, size) and the primary-cell flag (exp_lowdata note item 6)."""
    per = {}
    for r in rows:
        key = per.setdefault(r['arm'], {}).setdefault(str(r['size']), dict(counts={}, n_runs=0, n_max_epochs=0, runs_capped=[], max_epochs=set()))
        sr = str(r.get('stop_reason'))
        key['counts'][sr] = key['counts'].get(sr, 0) + 1
        key['n_runs'] += 1
        if r.get('max_epochs') is not None:
            key['max_epochs'].add(int(r['max_epochs']))
        if sr == CAPPED:
            key['n_max_epochs'] += 1
            key['runs_capped'].append(r['run'])
    for arm in per:
        for s in per[arm]:
            per[arm][s]['max_epochs'] = sorted(per[arm][s]['max_epochs'])
    prim_runs = [r for r in rows if r['arm'] in arms_prim and int(r['size']) == size_prim]
    capped = [r['run'] for r in prim_runs if str(r.get('stop_reason')) == CAPPED]
    return dict(per_arm_size=per, primary_runs=[r['run'] for r in prim_runs], primary_capped=bool(capped), primary_capped_runs=capped,
                total_capped=sum(1 for r in rows if str(r.get('stop_reason')) == CAPPED), n_runs=len(rows),
                stop_reasons_seen=sorted({str(r.get('stop_reason')) for r in rows}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', help='Camargo child runs (fetched results_lowdata)')
    ap.add_argument('--a7', default=os.path.join(EC.PROJECT, 'camargo_data', 'lumi_results_a7'))
    ap.add_argument('--dim-s4', default=os.path.join(EC.PROJECT, 'dimitrov_data', 'lumi_results_s4'))
    ap.add_argument('--dim-full', default=os.path.join(EC.PROJECT, 'dimitrov_data', 'lumi_results'))
    ap.add_argument('--secondary', default=os.path.join(EC.PROJECT, 'dimitrov', 'results', 'eval_files', 'secondary.json'))
    ap.add_argument('--plan', default=os.path.join(EC.PROJECT, 'camargo_data', 'configs_lowdata', 'plan.csv'))
    ap.add_argument('--allow-missing', default='', help='comma list of the planned runs that are allowed to be missing (must equal the missing set)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='camargo,dimitrov')
    ap.add_argument('--n-boot', type=int, default=EC.N_BOOT)
    ap.add_argument('--seed', type=int, default=EC.SEED)
    a = ap.parse_args(argv)
    t_all = time.time()
    names = [s.strip() for s in a.datasets.split(',') if s.strip()]
    R = dict(created=now(), n_boot=a.n_boot, seed=a.seed, splits=list(EC.SPLITS), arms=list(ARMS), pairs=[f'{x}/{y}' for x, y in PAIRS],
             interaction_pairs=[f'{x}/{y}' for x, y in INTERACTION_PAIRS], comparator=COMPARATOR, expected_draws=list(EXPECTED_DRAWS),
             primary_definition=PRIMARY, datasets={}, definition=(
                 'per (arm, size): per-draw per-subject squared-error sums; the draw average of the squared errors (seeds at the full point) '
                 'is the mean of the per-draw sums; pooled RMSE sqrt(sum SSE / (3 n)) over the usable frames of the split with a subject '
                 'bootstrap 95 % CI (NBOOT resamples, seed SEED); ratios at equal size with the paired subject bootstrap over the shared draws; '
                 'reading by the CI against 1, no margin; per-draw ratio CIs with a draw-consistency count; interaction I_k = (pair at k) / '
                 '(pair at full) with one shared paired resample; never-trained subset = the validation subjects of the dataset; reach = '
                 'smallest size whose CI lower bound is at or below the comparator\'s full-data RMSE; slopes = least squares of log RMSE '
                 '(or log ratio) on log size, descriptive; one primary cell (Camargo ramps B/G at k = 1), everything else descriptive and '
                 'unadjusted for multiplicity; with at most two subjects no CI is read (per-subject values instead)').replace('NBOOT', str(a.n_boot)).replace('SEED', str(a.seed)),
             dimitrov_caveat=DIMITROV_CAVEAT)
    # guard before anything is evaluated
    guard = None
    if 'camargo' in names:
        arms_c = arms_of(PANELS['camargo']['selection'])
        ds_c = EC.Data(EC.DATASETS['camargo']['dir'], prefix=EC.DATASETS['camargo']['subject_prefix'])
        guard = plan_guard(a.plan, a.runs or '', a.a7, arms_c, len(ds_c.train_subjects), a.allow_missing)
        print(f"  guard: {guard['n_planned_children']} planned children + {guard['n_planned_full']} full-point runs, missing {guard['missing']}", flush=True)
        del ds_c
    for name in names:
        ds = EC.DATASETS[name]
        print(f'== {name}: loading {ds["dir"]}', flush=True)
        data = EC.Data(ds['dir'], prefix=ds['subject_prefix'])
        arms = arms_of(PANELS[name]['selection'])
        full_size = len(data.train_subjects)
        never_names = sorted(str(s) for s in ((data.meta.get('split_definition') or {}).get('val_subjects') or data.sp['val']['subjects']))
        if name == 'camargo':
            child, sk1, tsub = collect_children(a.runs, arms)
            full, sk2 = collect_full(a.a7, arms, full_size)
        else:
            child, sk1, tsub = collect_children(a.dim_s4, arms)
            full, sk2 = collect_full(a.dim_full, arms, full_size)
        runs = merge(child, full)
        for sd in range(len(EXPECTED_DRAWS)):
            tsub[(full_size, sd)] = list(data.train_subjects)
        found = {arm: {str(s): sorted(d) for s, d in sorted(by.items())} for arm, by in runs.items()}
        print(f'  arms {arms}\n  runs found: {found}\n  never-trained subjects: {never_names}\n  skipped: {len(sk1) + len(sk2)}', flush=True)
        panel = evaluate_panel(name, data, runs, arms, a.n_boot, a.seed, full_size, never_names, tsub)
        rows = runs_table(runs)
        entry = dict(dataset=ds['dir'], dataset_created=data.meta.get('created'), name=ds['name'], rate_hz=ds['rate_hz'],
                     full_size=full_size, train_subjects=data.train_subjects, never_trained_subjects=never_names,
                     split_definition_version=(data.meta.get('split_definition') or {}).get('version'), arms=arms, runs_found=found,
                     skipped={**sk1, **sk2}, note=PANELS[name]['note'], per_split=panel, runs_table=rows,
                     stop_reasons=stop_summary(rows), train_subjects_by_size_draw={f'{s}/{d}': v for (s, d), v in sorted(tsub.items())})
        if name == 'dimitrov':
            entry['caveat'] = DIMITROV_CAVEAT
            entry['s4_check'] = compare_with_secondary(panel, a.secondary, arms, name, data, runs, a.seed, full_size, a.n_boot, never_names, tsub)
            print(f"  Q3 check against secondary.json S4: {entry['s4_check'].get('n_compared')} entries, max abs diff "
                  f"{entry['s4_check'].get('max_abs_diff')}, passed {entry['s4_check'].get('passed')}", flush=True)
        if name == 'camargo' and guard:
            entry['plan'] = guard['rows']
            entry['guard'] = {k: v for k, v in guard.items() if k != 'rows'}
        EC.annotate_two_subject(entry['per_split'])
        R['datasets'][name] = entry
    cam = R['datasets'].get('camargo', {}).get('per_split', {}).get(PRIMARY['split'], {})
    prim = cam.get('ratios', {}).get(PRIMARY['pair'], {}).get(str(PRIMARY['size']))
    stop = R['datasets'].get('camargo', {}).get('stop_reasons', {})
    tsb = R['datasets'].get('camargo', {}).get('train_subjects_by_size_draw', {})
    R['primary'] = dict(PRIMARY, result=prim if prim else dict(note='not available (no Camargo k=1 runs evaluated)'),
                        conditional_on_subjects={d: tsb.get(f'1/{d}') for d in EXPECTED_DRAWS},
                        capped=stop.get('primary_capped'), capped_runs=stop.get('primary_capped_runs'),
                        rule='B/G on the Camargo ramps at k = 1 (three one-subject draws, seed = draw), read by the 95 % CI against 1, no margin; '
                             'the pooled reading is qualified by the per-draw CIs; also read on the never-trained subset (descriptive)')
    R['seconds'] = round(time.time() - t_all, 1)
    os.makedirs(a.out, exist_ok=True)
    EC.write_json(os.path.join(a.out, 'lowdata.json'), R)
    print('written', os.path.join(a.out, 'lowdata.json'), f'in {R["seconds"]} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
