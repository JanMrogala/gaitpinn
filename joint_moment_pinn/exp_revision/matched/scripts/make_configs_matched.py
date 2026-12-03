#!/usr/bin/env python3
"""make_configs_matched.py - run configs, chunk files, plan.csv, submit.txt and MANIFEST.sha256 of the matched
physics-layer experiment (PRE_SPEC.md sections 6, 7, 11.4 "Per-task wall time", 12 K1a/K1b, 16.8).

CLI
  make_configs_matched.py --stage {k1a,stage1,stage2,asp,div} --folds data/folds.json --plan plan_final/plan_final.json
      --out configs_matched [--fold-list 0,1,2] [--selection results/eval_files/selection.json] [--tier T0..T4]
      [--k1b-kill] [--measured results/eval_files/projection_<UTC>.json] [--created ISO_UTC] [--overwrite]
  --selection is required for stage2, asp and div (the selected config_id per fold and arm, section 6).  It must be
  the write-once results of select_matched.py without --pilot: mode 'final', all 11 folds and tuned arms, no
  'missing' status, allow_missing false, k1b_kill equal to --k1b-kill, and its sha256 recorded in
  <selection>.sha256; otherwise refused.  Only 'failed' (K3) and 'not_run' (K1b) arms are skipped.
  --fold-list restricts the folds written (e.g. the pilot = --stage stage1 --fold-list 0).  Chunk numbers do not
  depend on --fold-list (chunk = fold x tasks-per-fold + task index), so a later run over more folds (with
  --overwrite and the same --created) reproduces the earlier chunks and cfg files byte for byte.
  --k1b-kill: GB was stopped at K1b (section 12): no GB run in stage 1 of folds 1-10 or in stage 2, and no TCN
  diversity cell (G included; 2026-11-06 decisions note (c)).
  --measured: the projection JSON of project_matched.py written after the pilot; its measured_per_arm
  {max_s_per_check, max_out_s, max_warm_s} recompute each task's -t (11.4: max(planning ceiling, OUT + WARM + 120 x
  the pilot's largest measured seconds per check + 40 s) x 1.10; measured NPAR-3 seconds are packed seconds and get
  no further factor).
  Paths are relative to exp_revision/matched/ (the parent of this script's directory) unless absolute.

Tasks (one array task = one chunk file; 11.4 task table)
  k1a     chunk 0: the 9 K1a runs (A, B, D, AS at h256_d3_lr1e-3; G, GB, GBdup, GD, GS at c64_L4_lr1e-3; seed 0;
          max_checks 8; child f00), NPAR 1
  stage1  per fold f: chunk 5f MLP (A, B, D, AS x 4 configs, NPAR 3), 5f+1..5f+4 G, GB, GD, GS (4 configs, NPAR 1);
          seed 0
  stage2  per fold f: chunk 5f MLP (A, B, D, AS x seeds 1-2 of the selected config, NPAR 1), 5f+1..5f+4 G, GB, GD,
          GS (seeds 1-2, NPAR 1); tier T4 drops GS
  asp     per fold f: chunk f, ASP (model A, extra 'segperm') at AS's selected config, seeds 0-2, NPAR 1; tiers
          T1-T4 drop ASP
  div     per fold f: chunks 4f..4f+3 = A (NPAR 3), B (NPAR 3), G (NPAR 1), GB (NPAR 1), 6 cells each at the arm's
          selected config, seed 1, child f{ff}_{cell}; T2 keeps only k2V and k16V for G and GB, T3/T4 drop G and GB
  -t of a task: list scheduling (longest first) of its per-run ceilings (plan_final.json per_run_seconds; K1a at
  8 checks) on NPAR slots, NPAR-3 ceilings x 3/packing (1.680), x 1.10, rounded up to the minute (11.4).  Runs are
  written into the chunk in decreasing scheduled seconds (xargs -P takes them in file order).

Writes <out>/<stage>/
  cfg/<run_name>.json        config (16.8): run_name, arm, model, seed, config_id, hparams (grid values, optimiser
                             and batch values of section 6, CADENCE, extra per 16.1, TCN window 201 and tile_len 64),
                             dataset data/folds/<child>, out results_matched/<stage>/<run_name>, experiment {name
                             "matched-1", stage, arm, fold, cell, seed, write_wrench, selection_sha256 (stage2, asp,
                             div), plan_final_sha256, tier, k1b_kill, created_utc}
  chunks/chunk_%03d.txt      one config path per line, relative to WORK (configs_matched/<stage>/cfg/<run>.json)
  plan.csv                   run_name, arm, fold, cell, seed, config_id, chunk, npar, timelimit_s, ceiling_s,
                             expected_s, sched_s, task, child (ceiling_s = planning per-run ceiling; sched_s = the
                             value list-scheduled for -t, i.e. max(ceiling x slowdown, measured ceiling))
  submit.txt                 one sbatch line per (fold, NPAR, -t) group (a wave submits its folds' lines)
  MANIFEST.sha256            sha256sum lines of every cfg file (relative to the stage dir)
  build.json                 the generation arguments, input hashes and counts
The stage directory is built in a temporary sibling directory and moved into place; an existing stage
directory is replaced only with --overwrite.

Reads no run output and no test number.  Uses the standard library and numpy only (numpy 1.26 API).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import heapq  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import matched_common as MC  # noqa: E402

STAGES = ('k1a', 'stage1', 'stage2', 'asp', 'div')
TIERS = ('T0', 'T1', 'T2', 'T3', 'T4')
TASK_TYPES = {'k1a': ('K1a',), 'stage1': ('MLP', 'G', 'GB', 'GD', 'GS'), 'stage2': ('MLP', 'G', 'GB', 'GD', 'GS'),
              'asp': ('ASP',), 'div': ('A', 'B', 'G', 'GB')}
NPAR = {('stage1', 'MLP'): 3, ('div', 'A'): 3, ('div', 'B'): 3}       # every other task NPAR 1 (section 6 Packing)
SLACK = 1.10
OVER_S = 40.0
PARTITION_LIMIT_S = 72 * 3600
JOB_SCRIPT = 'scripts_matched/lumi/stage_matched.sbatch'
CFG_ROOT = 'configs_matched'
RESULTS_ROOT = 'results_matched'
ANALOGUE = {'A': 'A', 'AS': 'A', 'ASP': 'A', 'B': 'B', 'D': 'D', 'G': 'G', 'GB': 'G', 'GD': 'G', 'GS': 'G',
            'GBdup': 'G'}
PLAN_CSV_COLS = ('run_name', 'arm', 'fold', 'cell', 'seed', 'config_id', 'chunk', 'npar', 'timelimit_s',
                 'ceiling_s', 'expected_s', 'sched_s', 'task', 'child')
STAGE_SEEDS = {'k1a': (0,), 'stage1': (0,), 'stage2': (1, 2), 'asp': (0, 1, 2), 'div': (1,)}
WRITE_WRENCH_STAGES = ('stage1', 'stage2')
WRITE_WRENCH_ARMS = ('B', 'GB')


def tier_index(tier):
    if tier not in TIERS:
        raise ValueError('unknown tier %r (one of %s)' % (tier, TIERS))
    return TIERS.index(tier)


def npar_of(stage, task):
    return NPAR.get((stage, task), 1)


def chunk_index(stage, fold, task):
    """Deterministic chunk number of a (stage, fold, task type): fold x tasks-per-fold + task index (k1a: 0)."""
    types = TASK_TYPES[stage]
    if task not in types:
        raise ValueError('stage %s has no task %r' % (stage, task))
    if stage == 'k1a':
        return 0
    return int(fold) * len(types) + types.index(task)


def parse_fold_list(text):
    """'0,1,2' or '1-3,5' -> sorted unique fold ints (each 0..10)."""
    out = set()
    for tok in str(text).replace(' ', '').split(','):
        if not tok:
            continue
        if '-' in tok:
            a, b = tok.split('-', 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(tok))
    bad = [f for f in out if not 0 <= f < MC.N_FOLDS]
    if bad or not out:
        raise ValueError('fold list %r: folds must be 0..%d' % (text, MC.N_FOLDS - 1))
    return sorted(out)


def compress_ints(xs):
    """[0, 1, 2, 5, 7, 8] -> '0-2,5,7-8' (slurm --array syntax)."""
    xs = sorted(set(int(x) for x in xs))
    parts, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        parts.append(str(xs[i]) if i == j else '%d-%d' % (xs[i], xs[j]))
        i = j + 1
    return ','.join(parts)


def fmt_hms(seconds):
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return ('%d-%02d:%02d:%02d' % (d, h, m, s)) if d else ('%02d:%02d:%02d' % (h, m, s))


def lpt(times, slots):
    """List scheduling, longest first, on `slots` parallel slots: makespan (as plan_final.py)."""
    h = [0.0] * int(slots)
    for t in sorted(times, reverse=True):
        x = heapq.heappop(h)
        heapq.heappush(h, x + t)
    return max(h) if h else 0.0


def task_timelimit_s(sched_times, npar):
    """-t of a task: LPT makespan of the scheduled per-run seconds x 1.10, rounded up to the minute."""
    return int(math.ceil(lpt(sched_times, npar) * SLACK / 60.0) * 60)


# ---------------------------------------------------------------- task slots (no config ids; shared with project)
def task_slots(stage, folds, tier='T0', k1b_kill=False):
    """[(chunk, fold, task, npar, [(arm, cell, seed, config_id), ...])] of a stage for the given folds, tier and
    K1b state.

    The run list of every task is in arm, grid and cell order (not yet sorted by cost).  Tasks with no run are left
    out (their chunk numbers stay reserved).  config_id is the grid config for k1a and stage1 and None for stage2,
    asp and div (it comes from selection.json; costs do not depend on it)."""
    ti = tier_index(tier)
    out = []
    if stage == 'k1a':
        return [(0, 0, 'K1a', 1, [(arm, None, 0, MC.K1A_CFG[MC.ARM_KIND[arm]]) for arm in MC.K1A_ARMS])]
    for f in folds:
        for task in TASK_TYPES[stage]:
            runs = []
            if stage == 'stage1':
                arms = MC.ARMS_MLP if task == 'MLP' else (task,)
                for arm in arms:
                    if arm == 'GB' and k1b_kill and f != 0:
                        continue
                    runs += [(arm, None, 0, cid) for cid, _ in MC.grid_of(arm)]
            elif stage == 'stage2':
                arms = MC.ARMS_MLP if task == 'MLP' else (task,)
                for arm in arms:
                    if arm == 'GB' and k1b_kill:
                        continue
                    if arm == 'GS' and ti >= 4:
                        continue
                    runs += [(arm, None, s, None) for s in STAGE_SEEDS['stage2']]
            elif stage == 'asp':
                if ti < 1:
                    runs = [('ASP', None, s, None) for s in STAGE_SEEDS['asp']]
            elif stage == 'div':
                arm = task
                cells = MC.DIV_CELLS
                if arm in ('G', 'GB'):
                    if k1b_kill or ti >= 3:
                        cells = ()
                    elif ti == 2:
                        cells = ('k2V', 'k16V')
                runs = [(arm, c, 1, None) for c in cells]
            else:
                raise ValueError('unknown stage %r' % stage)
            if runs:
                out.append((chunk_index(stage, f, task), f, task, npar_of(stage, task), runs))
    return out


# ---------------------------------------------------------------- per-run seconds from plan_final.json
def per_run_seconds(plan, stage, arm, cell=None):
    """(expected_s, ceiling_s) of one run from plan_final.json (11.1); K1a runs at 8 checks."""
    pr = plan['per_run_seconds']
    if stage == 'k1a':
        meas = plan['measured']
        a = 'GB' if arm == 'GBdup' else arm
        base = meas[ANALOGUE[a]]
        fac = plan['constants']['gb_gs_gd_factor'] if a in ('GB', 'GD', 'GS') else 1.0
        k = MC.CADENCE_K1A['max_checks']
        exp_s = base['out_mean'] + fac * base['warm_mean'] + k * pr[a]['per_check_expected_s'] + OVER_S
        max_s = base['out_max'] + fac * base['warm_max'] + k * pr[a]['per_check_ceiling_s'] + OVER_S
        return float(exp_s), float(max_s)
    key = '%s_%s' % (arm, cell) if cell is not None else arm
    return float(pr[key]['expected_s']), float(pr[key]['ceiling_s'])


def packing_slowdown(plan, npar):
    return 3.0 / float(plan['measured']['mlp_packing_npar3']) if npar == 3 else 1.0


def measured_ceiling_s(measured, arm):
    """OUT + WARM + 120 x the largest measured seconds per check + 40 s of an arm (11.4, after the pilot), or None."""
    if not measured:
        return None
    a = {'ASP': 'AS', 'GBdup': 'GB'}.get(arm, arm)
    m = measured.get(a)
    if not m or m.get('max_s_per_check') is None:
        return None
    return float(m.get('max_out_s') or 0.0) + float(m.get('max_warm_s') or 0.0) \
        + MC.CADENCE['max_checks'] * float(m['max_s_per_check']) + OVER_S


def load_measured(path):
    """measured_per_arm of a project_matched.py projection JSON (or a bare {arm: {...}} map)."""
    with open(path) as f:
        d = json.load(f)
    m = d.get('measured_per_arm', d)
    if not isinstance(m, dict):
        raise ValueError('%s: no measured_per_arm map' % path)
    return m


def timed_slots(plan, stage, slots, measured=None):
    """Attach costs to task_slots: [(chunk, fold, task, npar, timelimit_s, [run dicts sorted by sched_s desc])]."""
    out = []
    for chunk, fold, task, npar, runs in slots:
        slow = packing_slowdown(plan, npar)
        rr = []
        for arm, cell, seed, cid in runs:
            exp_s, ceil_s = per_run_seconds(plan, stage, arm, cell)
            sched = ceil_s * slow
            mc = None if stage == 'k1a' else measured_ceiling_s(measured, arm)
            if mc is not None:
                sched = max(sched, mc)
            rr.append(dict(arm=arm, cell=cell, seed=seed, config_id=cid, expected_s=exp_s, ceiling_s=ceil_s,
                           sched_s=sched))
        t = task_timelimit_s([r['sched_s'] for r in rr], npar)
        if t > PARTITION_LIMIT_S:
            raise ValueError('task %s chunk %d: -t %d s above the partition limit (11.4: give it fewer runs)'
                             % (stage, chunk, t))
        order = sorted(range(len(rr)), key=lambda i: (-rr[i]['sched_s'], i))      # stable: ties keep arm/grid order
        out.append((chunk, fold, task, npar, t, [rr[i] for i in order]))
    return out


# ---------------------------------------------------------------- selection
def load_selection(path):
    with open(path) as f:
        sel = json.load(f)
    if 'folds' not in sel:
        raise ValueError('%s has no "folds" block' % path)
    return sel


def validate_selection(sel, k1b_kill=False):
    """Refuse a selection that is not the one write-once stage-1 selection.json (review OPS-2): mode 'final', all 11
    folds and every tuned arm present, allow_missing false, no 'missing' arm status, 'not_run' only for GB under a K1b
    kill, and k1b_kill equal to --k1b-kill.  Returns the list of problems (empty if valid)."""
    errs = []
    if sel.get('mode') != 'final':
        errs.append('mode %r (a stage-2/ASP/diversity tree is built only from the final selection.json, never from '
                    'selection_pilot.json)' % sel.get('mode'))
    if sel.get('allow_missing'):
        errs.append('allow_missing is true (selection made with missing stage-1 runs)')
    if bool(sel.get('k1b_kill')) != bool(k1b_kill):
        errs.append('selection k1b_kill %s but --k1b-kill %s' % (bool(sel.get('k1b_kill')), bool(k1b_kill)))
    folds = sel.get('folds') or {}
    miss = ['%02d' % f for f in range(MC.N_FOLDS) if '%02d' % f not in folds]
    if miss:
        errs.append('folds %s missing' % ', '.join(miss))
    for f in sorted(folds):
        for arm in MC.ARMS_TUNED:
            ent = folds[f].get(arm)
            st = (ent or {}).get('status')
            if ent is None:
                errs.append('fold %s arm %s missing' % (f, arm))
            elif st == 'not_run' and not (arm == 'GB' and k1b_kill):
                errs.append('fold %s arm %s not_run without a K1b kill' % (f, arm))
            elif st not in ('usable', 'failed', 'not_run'):
                errs.append('fold %s arm %s status %r (resubmit until complete; never a K3 event)' % (f, arm, st))
    return errs


def selected_status(sel, fold, arm):
    a = 'AS' if arm == 'ASP' else arm
    return ((sel['folds'].get('%02d' % int(fold)) or {}).get(a) or {}).get('status')


def selected_config(sel, fold, arm):
    """config_id selected for (fold, arm) (ASP -> AS's), or None when its status is not 'usable' (K3)."""
    a = 'AS' if arm == 'ASP' else arm
    ent = (sel['folds'].get('%02d' % int(fold)) or {}).get(a)
    if not ent or ent.get('status') != 'usable' or not ent.get('config_id'):
        return None
    return ent['config_id']


# ---------------------------------------------------------------- configs
def hparams_of(arm, config_id, stage):
    """Resolved-input hparams of a run: grid values + fixed values + cadence + extra (16.1, 16.8)."""
    grid = dict(MC.grid_of('GB' if arm == 'GBdup' else arm))
    if config_id not in grid:
        raise ValueError('config %r is not in the grid of arm %s' % (config_id, arm))
    hp = dict(grid[config_id])
    hp.update(MC.CADENCE_K1A if stage == 'k1a' else MC.CADENCE)
    a = 'GB' if arm == 'GBdup' else arm
    if MC.writes_extra_key(a):
        hp['extra'] = MC.ARM_TRAINER[a][1]
    return hp


def make_config(stage, arm, fold, cell, seed, config_id, tier, k1b_kill, created, plan_sha, sel_sha):
    a = 'GB' if arm == 'GBdup' else arm
    if stage == 'k1a':
        name = MC.run_name_k1a(arm)
    elif stage == 'div':
        name = MC.run_name_div(fold, arm, config_id, cell)
    else:
        name = MC.run_name_main(fold, arm, config_id, seed)
    p = MC.parse_run_name(name)
    exp = {'name': 'matched-1', 'stage': stage, 'arm': arm, 'fold': int(fold), 'cell': cell, 'seed': int(seed),
           'write_wrench': bool(stage in WRITE_WRENCH_STAGES and a in WRITE_WRENCH_ARMS),
           'plan_final_sha256': plan_sha, 'tier': tier, 'k1b_kill': bool(k1b_kill), 'created_utc': created}
    if stage in ('stage2', 'asp', 'div'):
        exp['selection_sha256'] = sel_sha
    return {'run_name': name, 'arm': arm, 'model': MC.ARM_TRAINER[a][0], 'seed': int(seed), 'config_id': config_id,
            'hparams': hparams_of(arm, config_id, stage), 'dataset': 'data/folds/%s' % p['child'],
            'out': '%s/%s/%s' % (RESULTS_ROOT, stage, name), 'experiment': exp}


def build_stage(stage, folds, plan, plan_sha, tier='T0', k1b_kill=False, selection=None, sel_sha=None,
                measured=None, created=None):
    """In-memory configs, chunks, plan rows and submit lines of one stage.

    Returns dict(configs {run_name: cfg}, chunks {chunk: [cfg rel paths]}, plan_rows [...], submit_lines [...],
    tasks [...], skipped [...])."""
    if stage == 'asp' and tier_index(tier) >= 1:
        raise ValueError('ASP is dropped at tier %s (11.4 cost ladder): no asp configs' % tier)
    if stage in ('stage2', 'asp', 'div') and selection is None:
        raise ValueError('--selection is required for stage %s' % stage)
    if stage == 'k1a':
        folds = [0]
    slots = timed_slots(plan, stage, task_slots(stage, folds, tier, k1b_kill), measured)
    configs, chunks, rows, tasks, skipped = {}, {}, [], [], []
    for chunk, fold, task, npar, t, runs in slots:
        paths = []
        for r in runs:
            arm, cell, seed, cid = r['arm'], r['cell'], r['seed'], r['config_id']
            if cid is None:
                cid = selected_config(selection, fold, arm)
                if cid is None:
                    st = selected_status(selection, fold, arm)
                    if st not in ('failed', 'not_run'):
                        raise ValueError('fold %02d arm %s: selection status %r is neither usable, failed (K3) nor '
                                         'not_run (K1b)' % (fold, arm, st))
                    skipped.append(dict(stage=stage, fold=fold, arm=arm, cell=cell, seed=seed,
                                        reason='no usable selected config (K3)' if st == 'failed'
                                        else 'not run (K1b kill)'))
                    continue
            cfg = make_config(stage, arm, fold, cell, seed, cid, tier, k1b_kill, created, plan_sha, sel_sha)
            if cfg['run_name'] in configs:
                raise ValueError('duplicate run name %s' % cfg['run_name'])
            configs[cfg['run_name']] = cfg
            paths.append(('%s/%s/cfg/%s.json' % (CFG_ROOT, stage, cfg['run_name']), cfg, r))
        if not paths:
            continue
        order = sorted(range(len(paths)), key=lambda i: (-paths[i][2]['sched_s'], i))
        paths = [paths[i] for i in order]
        # recompute -t from the runs actually present (a K3-skipped run shortens the task)
        t = task_timelimit_s([p[2]['sched_s'] for p in paths], npar)
        chunks[chunk] = [p[0] for p in paths]
        tasks.append(dict(chunk=chunk, fold=fold, task=task, npar=npar, timelimit_s=t, n_runs=len(paths)))
        for pth, cfg, r in paths:
            rows.append(dict(run_name=cfg['run_name'], arm=cfg['arm'], fold=fold,
                             cell=cfg['experiment']['cell'] or '', seed=cfg['seed'], config_id=cfg['config_id'],
                             chunk=chunk, npar=npar, timelimit_s=t, ceiling_s='%.3f' % r['ceiling_s'],
                             expected_s='%.3f' % r['expected_s'], sched_s='%.3f' % r['sched_s'], task=task,
                             child=cfg['dataset'].split('/')[-1]))
    # submit lines: one per (fold, NPAR, -t)
    groups = {}
    for tk in tasks:
        groups.setdefault((tk['fold'], tk['npar'], tk['timelimit_s']), []).append(tk)
    lines = []
    for (fold, npar, t), tks in sorted(groups.items(), key=lambda kv: (kv[0][0], min(x['chunk'] for x in kv[1]))):
        arr = compress_ints([x['chunk'] for x in tks])
        what = ', '.join('%s %d run%s' % (x['task'], x['n_runs'], '' if x['n_runs'] == 1 else 's') for x in tks)
        lines.append('sbatch -t %s --array=%s --export=ALL,CFGROOT=%s/%s,NPAR=%d %s   # %s fold %02d: %s'
                     % (fmt_hms(t), arr, CFG_ROOT, stage, npar, JOB_SCRIPT, stage, fold, what))
    return dict(configs=configs, chunks=chunks, plan_rows=rows, submit_lines=lines, tasks=tasks, skipped=skipped)


def render_plan_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=PLAN_CSV_COLS, lineterminator='\n')
    w.writeheader()
    for r in sorted(rows, key=lambda r: (int(r['chunk']), r['run_name'])):
        w.writerow(r)
    return buf.getvalue()


def render_submit(stage, built, tier, k1b_kill, created, measured_src):
    tl_gcdh = sum(t['timelimit_s'] for t in built['tasks']) / 3600.0
    by_fold = {}
    for t in built['tasks']:
        by_fold[t['fold']] = by_fold.get(t['fold'], 0.0) + t['timelimit_s'] / 3600.0
    hdr = ['# %s: %d run(s) in %d task(s); tier %s%s; created %s; -t source: %s'
           % (stage, len(built['configs']), len(built['tasks']), tier, ', K1b kill' if k1b_kill else '', created,
              measured_src),
           '# sum of the Timelimits %.3f GCD-h; per fold: %s' % (tl_gcdh, ', '.join('%02d %.3f' % kv
                                                                                 for kv in sorted(by_fold.items()))),
           '# Submit a wave (its folds\' lines) from WORK only when squeue --me lists no exp_matched task and',
           '# project_matched.py passes for it (11.4).  Append every job id to results/eval_files/jobs.txt as',
           '#   <jobid>  # stage=%s fold=<ff> <line comment> submitted <UTC>' % stage]
    return '\n'.join(hdr + built['submit_lines']) + '\n'


def render_manifest(files):
    """files: {relpath: sha256} -> sha256sum lines (two spaces)."""
    return ''.join('%s  %s\n' % (h, p) for p, h in sorted(files.items()))


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(MC.BASE, p)


def read_folds(path):
    with open(path) as f:
        fj = json.load(f)
    folds = fj.get('folds')
    if not isinstance(folds, list) or [int(x.get('fold', -1)) for x in folds] != list(range(MC.N_FOLDS)):
        raise ValueError('%s: "folds" must list folds 0..%d in order' % (path, MC.N_FOLDS - 1))
    return fj


def write_stage(out_root, stage, built, meta, overwrite=False):
    """Write the stage directory atomically-ish (temporary sibling, then rename).  Returns the stage dir."""
    final = os.path.join(out_root, stage)
    if os.path.exists(final) and not overwrite:
        raise FileExistsError('%s exists (use --overwrite)' % final)
    os.makedirs(out_root, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='.%s.' % stage, suffix='.tmp', dir=out_root)
    try:
        os.makedirs(os.path.join(tmp, 'cfg'))
        os.makedirs(os.path.join(tmp, 'chunks'))
        shas = {}
        for name, cfg in sorted(built['configs'].items()):
            rel = 'cfg/%s.json' % name
            MC.write_json_atomic(os.path.join(tmp, rel), cfg)
            shas[rel] = MC.sha256_file(os.path.join(tmp, rel))
        for c, paths in sorted(built['chunks'].items()):
            MC.write_text_atomic(os.path.join(tmp, 'chunks', 'chunk_%03d.txt' % c), '\n'.join(paths) + '\n')
        MC.write_text_atomic(os.path.join(tmp, 'plan.csv'), render_plan_csv(built['plan_rows']))
        MC.write_text_atomic(os.path.join(tmp, 'submit.txt'),
                             render_submit(stage, built, meta['tier'], meta['k1b_kill'], meta['created_utc'],
                                           meta['measured_source']))
        MC.write_text_atomic(os.path.join(tmp, 'MANIFEST.sha256'), render_manifest(shas))
        meta = dict(meta, n_runs=len(built['configs']), n_tasks=len(built['tasks']), tasks=built['tasks'],
                    skipped=built['skipped'], manifest_sha256=MC.sha256_file(os.path.join(tmp, 'MANIFEST.sha256')))
        MC.write_json_atomic(os.path.join(tmp, 'build.json'), meta)
        if os.path.exists(final):
            old = final + '.old-%d' % os.getpid()
            os.replace(final, old)
            os.replace(tmp, final)
            shutil.rmtree(old)
        else:
            os.replace(tmp, final)
    except BaseException:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        raise
    return final


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Configs, chunks, plan.csv and submit.txt of the matched experiment '
                                             '(PRE_SPEC.md 16.8).')
    ap.add_argument('--stage', required=True, choices=STAGES)
    ap.add_argument('--folds', required=True, help='data/folds.json (make_folds.py)')
    ap.add_argument('--plan', required=True, help='plan_final/plan_final.json')
    ap.add_argument('--out', required=True, help='configs_matched')
    ap.add_argument('--fold-list', default=None, help='folds to write, e.g. 0 or 1,2,3 (default all 11)')
    ap.add_argument('--selection', default=None, help='results/eval_files/selection.json (stage2, asp, div)')
    ap.add_argument('--tier', default='T0', choices=TIERS)
    ap.add_argument('--k1b-kill', action='store_true', help='GB stopped at K1b (section 12)')
    ap.add_argument('--measured', default=None, help='projection JSON of project_matched.py (post-pilot -t)')
    ap.add_argument('--created', default=None, help='created_utc stamp (default: now, UTC)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)

    plan_path, folds_path, out_root = resolve(a.plan), resolve(a.folds), resolve(a.out)
    with open(plan_path) as f:
        plan = json.load(f)
    plan_sha = MC.sha256_file(plan_path)
    read_folds(folds_path)
    folds = parse_fold_list(a.fold_list) if a.fold_list else list(range(MC.N_FOLDS))
    if a.stage == 'k1a' and folds not in ([0], list(range(MC.N_FOLDS))):
        raise SystemExit('k1a runs on fold 0 only')
    sel = sel_sha = None
    if a.selection:
        sel_path = resolve(a.selection)
        sel = load_selection(sel_path)
        sel_sha = MC.sha256_file(sel_path)
    if a.stage in ('stage2', 'asp', 'div') and sel is None:
        raise SystemExit('--selection is required for --stage %s' % a.stage)
    if a.stage in ('stage2', 'asp', 'div'):
        errs = validate_selection(sel, a.k1b_kill)
        rec = sel_path + '.sha256'
        rec_sha = None
        if os.path.exists(rec):
            with open(rec) as f:
                rec_sha = next((ln.split()[0] for ln in f if ln.strip() and not ln.startswith('#')), None)
        if rec_sha != sel_sha:
            errs.append('%s does not record the sha256 of %s (select_matched.py writes it once)' % (rec, sel_path))
        if errs:
            raise SystemExit('make_configs_matched: refused selection %s: %s' % (a.selection, '; '.join(errs)))
    measured, msrc = None, 'planning ceilings (plan_final.json per_run_seconds)'
    if a.measured:
        measured = load_measured(resolve(a.measured))
        msrc = 'max(planning, measured) from %s (sha256 %s)' % (a.measured, MC.sha256_file(resolve(a.measured)))
    created = a.created or now_utc()
    try:
        built = build_stage(a.stage, folds, plan, plan_sha, a.tier, a.k1b_kill, sel, sel_sha, measured, created)
    except ValueError as e:
        raise SystemExit('make_configs_matched: %s' % e)
    meta = dict(stage=a.stage, folds=folds if a.stage != 'k1a' else [0], tier=a.tier, k1b_kill=bool(a.k1b_kill),
                created_utc=created, plan_final=a.plan, plan_final_sha256=plan_sha, folds_json=a.folds,
                folds_json_sha256=MC.sha256_file(folds_path), selection=a.selection, selection_sha256=sel_sha,
                measured=a.measured, measured_source=msrc,
                generator_sha256=MC.sha256_file(os.path.abspath(__file__)),
                matched_common_sha256=MC.sha256_file(os.path.join(MC.HERE, 'matched_common.py')))
    try:
        d = write_stage(out_root, a.stage, built, meta, overwrite=a.overwrite)
    except FileExistsError as e:
        raise SystemExit('make_configs_matched: %s' % e)
    print('%s: %d runs, %d tasks -> %s' % (a.stage, len(built['configs']), len(built['tasks']), d))
    for t in built['tasks']:
        print('   chunk %03d fold %02d %-4s NPAR %d  -t %s  %2d runs'
              % (t['chunk'], t['fold'], t['task'], t['npar'], fmt_hms(t['timelimit_s']), t['n_runs']))
    if built['skipped']:
        n_k3 = sum(1 for x in built['skipped'] if 'K3' in x['reason'])
        print('   skipped: %d runs (%d K3: no usable selected config; %d not run: K1b kill)'
              % (len(built['skipped']), n_k3, len(built['skipped']) - n_k3))
    print('   sum of the Timelimits %.3f GCD-h' % (sum(t['timelimit_s'] for t in built['tasks']) / 3600.0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
