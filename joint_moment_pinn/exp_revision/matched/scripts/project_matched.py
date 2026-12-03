#!/usr/bin/env python3
"""project_matched.py - cost projection, wave submission check, cost ladder and stop rule of the matched experiment
(PRE_SPEC.md section 11.4 "Projection", "Committed", "Sequential waves", "Waves and the submission check", "Stop";
section 12 K1, K2; section 16.10).

CLI
  project_matched.py --ledger results/eval_files/ledger.json --runs runs --plan plan_final/plan_final.json
      --configs configs_matched (--next STAGE --wave 1,2,3 | --resubmit STAGE:CHUNK[,CHUNK] ...) [--tier T0]
      [--k1b-kill] --out results/eval_files/projection_<UTC>.json [--overwrite]
  STAGE is k1a, stage1, stage2, asp, div, or asp,div (one ASP/diversity wave of a fold, 11.4); --wave lists the folds
  of the proposed wave in submission order (at most 3 for stage 1; exactly one fold for stage2, asp, div and asp,div;
  K1a fold 0).  --resubmit (repeatable) makes the wave exactly those chunks at their plan.csv -t, even if they were
  submitted before: the resume of an incomplete task and the K1b GB rerun pass the 11.4 check this way (section 6
  run status).  A wave with no task never passes.  The ledger is ledger_matched.py's output (spent, committed and
  the tasks seen in sacct with their configs_matched/<stage> attribution from jobs.txt).  Refused (exit message) if a
  sacct task has no jobs.txt 'stage=' attribution, or an NPAR-3 chunk with complete runs has no attributed sacct task
  (its measured cost would otherwise fall back to the planning value silently).

Measured costs (11.4 "Projection"; run information only: metrics.json keys total_seconds, train_seconds,
checks_run, n_attempts and the curve.csv columns check and seconds of complete runs - done.txt present; nothing
else is read, no test file is opened):
  per run   s_per_check = (seconds at the last check - seconds at check 1) / (checks - 1) (seconds at check 1 if
            one check); WARM = seconds at check 1 - s_per_check (>= 0); OUT = total_seconds - train_seconds and
            total_s = total_seconds, both only for runs with n_attempts == 1.
  NPAR-3 blocks (stage-1 MLP, diversity A and B): GCD-seconds per run = the summed sacct ElapsedRaw x GPUs of the
            finished stage-1 MLP tasks / their runs (diversity A/B: their own finished tasks once measured).
  NPAR-1 MLP blocks (stage 2, ASP): K1a's solo s_per_check x the expected checks of 11.1 + OUT + WARM + 40 s of the
            arm (ASP: AS), until runs of that stage are measured (then their mean total_s + 40 s).
  TCN blocks: the stage-1 (pilot) runs' mean total_s + 40 s (stage 2: its own runs once measured); diversity G/GB:
            stage-1 mean s_per_check x the expected diversity checks of 11.1 + mean OUT + mean WARM + 40 s, until
            diversity runs of that arm and cell are measured.
  An arm with no complete pilot run: K1a's measurement as for the NPAR-1 MLP blocks; with neither, the 11.1
  planning value (flagged 'planning').
Submitted tasks: the (stage, chunk) pairs of tasks_seen in the ledger (array tasks of jobs whose jobs.txt comment
names 'stage=<stage>'), except tasks listed under never_started (cancelled while pending), plus every chunk with a
complete run in runs/<stage>/ (via configs_matched/<stage>/plan.csv).
Projected remaining (tier T) = the expected GCD-h of every planned task of tier T not submitted and not in the
wave.  Wave Timelimit = the -t of the wave's tasks (configs_matched/<next>/plan.csv when present, else the
make_configs_matched.py list scheduling with this projection's measured values) x GPUs.
Check: lhs = spent + committed + wave Timelimit + projected remaining <= 120 GCD-h, evaluated only with committed = 0
(sequential waves: a check with committed > 0 never passes).  Wave sizes len(wave), ..., 1 (prefixes) at the
current tier, then the next tiers; the first passing (tier, size) is used (a tier above --tier is a provisional
cut, 11.4).  t4_projection = spent + committed + the projected remaining tasks of tier T4 (wave included);
stop = t4_projection > 120 (K1 after the pilot; mid-stage trigger later): then no wave passes.

Output keys: measured_per_arm {arm: {n_runs, mean_total_s, mean_s_per_check, mean_out_s, mean_warm_s,
max_s_per_check, max_out_s, max_warm_s, n_total}} (stage 1), measured_by_stage, npar3_gcds_per_run,
cost_per_run_gcdh, projected_remaining_gcdh {tier: x}, spent, committed, wave_timelimit_gcdh, lhs, pass, tier_used,
tier_cut_provisional, largest_passing_wave, t4_projection, stop, checks [...], submitted, inputs and hashes.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

import matched_common as MC  # noqa: E402
import make_configs_matched as MK  # noqa: E402

CAP = MC.CAP_GCDH
OVER_S = MK.OVER_S
METRIC_KEYS = ('total_seconds', 'train_seconds', 'checks_run', 'n_attempts')
FINISHED = ('COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL',
            'DEADLINE')
STAGE_DIRS = ('k1a', 'stage1', 'stage2', 'asp', 'div')


# ---------------------------------------------------------------- run measurements
def read_run(run_dir):
    """Cost measurements of one complete run dir, or None if done.txt is absent.  Reads only METRIC_KEYS of
    metrics.json and the check/seconds columns of curve.csv."""
    if not os.path.exists(os.path.join(run_dir, 'done.txt')):
        return None
    with open(os.path.join(run_dir, 'metrics.json')) as f:
        m = json.load(f)
    info = {k: m.get(k) for k in METRIC_KEYS}
    secs = []
    with open(os.path.join(run_dir, 'curve.csv')) as f:
        rd = csv.DictReader(f)
        if 'check' not in (rd.fieldnames or []) or 'seconds' not in rd.fieldnames:
            raise ValueError('%s/curve.csv is not a row-mode curve (no check/seconds columns)' % run_dir)
        for row in rd:
            secs.append(float(row['seconds']))
    if not secs:
        return None
    spc = (secs[-1] - secs[0]) / (len(secs) - 1) if len(secs) > 1 else secs[0]
    warm = max(0.0, secs[0] - spc)
    one = info.get('n_attempts') in (1, None)
    tot = info.get('total_seconds')
    trn = info.get('train_seconds')
    return {'s_per_check': spc, 'warm_s': warm, 'checks': len(secs),
            'total_s': float(tot) if (one and tot is not None) else None,
            'out_s': float(tot) - float(trn) if (one and tot is not None and trn is not None) else None}


def _mean(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else None


def _max(xs):
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    return max(xs) if xs else None


def summarise(ms):
    return {'n_runs': len(ms), 'n_total': sum(1 for m in ms if m['total_s'] is not None),
            'mean_total_s': _mean([m['total_s'] for m in ms]), 'mean_s_per_check': _mean([m['s_per_check'] for m in ms]),
            'mean_out_s': _mean([m['out_s'] for m in ms]), 'mean_warm_s': _mean([m['warm_s'] for m in ms]),
            'max_s_per_check': _max([m['s_per_check'] for m in ms]), 'max_out_s': _max([m['out_s'] for m in ms]),
            'max_warm_s': _max([m['warm_s'] for m in ms])}


def measure_runs(runs_root):
    """{stage: {key: summary}} with key = arm (k1a: arm incl. GBdup; div: 'arm_cell'), and {stage: set(run names)}
    of complete runs."""
    by, done = {}, {}
    for stage in STAGE_DIRS:
        d = os.path.join(runs_root, stage)
        if not os.path.isdir(d):
            continue
        acc = {}
        for name in sorted(os.listdir(d)):
            try:
                p = MC.parse_run_name(name)
            except ValueError:
                continue
            m = read_run(os.path.join(d, name))
            if m is None:
                continue
            done.setdefault(stage, set()).add(name)
            key = '%s_%s' % (p['arm'], p['cell']) if p['kind'] == 'div' else p['arm']
            acc.setdefault(key, []).append(m)
        by[stage] = {k: summarise(v) for k, v in acc.items()}
    return by, done


# ---------------------------------------------------------------- submitted chunks
def read_plan_csv(configs_root, stage):
    p = os.path.join(configs_root, stage, 'plan.csv')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def submitted_chunks(ledger, done_runs, configs_root):
    """{stage: set(chunk)} of tasks already submitted (sacct) or with a complete run.  A task the ledger lists under
    never_started (cancelled while pending, no allocation) does not count as submitted (review OPS-1)."""
    sub = {}
    never = {r.get('row') for r in ledger.get('never_started', [])}
    for t in ledger.get('tasks_seen', []):
        if t.get('row') in never and not t.get('elapsed_s'):
            continue
        if t.get('stage') in STAGE_DIRS and t.get('task') is not None:
            sub.setdefault(t['stage'], set()).add(int(t['task']))
    for stage, names in done_runs.items():
        rows = read_plan_csv(configs_root, stage) or []
        ch = {r['run_name']: int(r['chunk']) for r in rows}
        for n in names:
            if n in ch:
                sub.setdefault(stage, set()).add(ch[n])
    return sub


NPAR3_TASK = {'stage1': lambda c: c % 5 == 0, 'div': lambda c: c % 4 in (0, 1)}


def check_attribution(ledger, done_runs, configs_root):
    """Refuse a projection whose measured NPAR-3 costs would silently fall back to planning values (review OPS-5):
    every sacct task of the experiment must carry a jobs.txt 'stage=<stage>' attribution, and every NPAR-3 chunk
    (stage-1 MLP, diversity A/B) with a complete run in runs/<stage>/ must have an attributed sacct task."""
    problems = []
    unatt = sorted({str(t.get('job')) for t in ledger.get('tasks_seen', []) if t.get('stage') not in STAGE_DIRS})
    if unatt:
        problems.append('sacct tasks of job(s) %s have no jobs.txt comment "stage=<stage>" (add it to jobs.txt)'
                        % ', '.join(unatt))
    seen = {}
    for t in ledger.get('tasks_seen', []):
        if t.get('stage') in STAGE_DIRS and t.get('task') is not None:
            seen.setdefault(t['stage'], set()).add(int(t['task']))
    for stage, pred in NPAR3_TASK.items():
        rows = read_plan_csv(configs_root, stage) or []
        ch = {r['run_name']: int(r['chunk']) for r in rows}
        chunks = sorted({ch[n] for n in done_runs.get(stage, ()) if n in ch and pred(ch[n])})
        miss = [c for c in chunks if c not in seen.get(stage, set())]
        if miss:
            problems.append('runs/%s holds complete runs of NPAR-3 chunk(s) %s but no sacct task of that stage is '
                            'attributed to them (jobs.txt "stage=%s" comment missing?)' % (stage, miss, stage))
    if problems:
        raise ValueError('; '.join(problems))


def npar3_gcds(ledger, configs_root, stage, task_pred):
    """GCD-seconds per run of finished NPAR-3 tasks of `stage` whose chunk satisfies task_pred, or None."""
    rows = read_plan_csv(configs_root, stage) or []
    runs_in = {}
    for r in rows:
        runs_in[int(r['chunk'])] = runs_in.get(int(r['chunk']), 0) + 1
    gs, n, chunks = 0, 0, set()
    for t in ledger.get('tasks_seen', []):
        if t.get('stage') != stage or t.get('task') is None or not task_pred(int(t['task'])):
            continue
        if (t.get('state') or '') not in FINISHED or not t.get('elapsed_s'):
            continue
        gs += int(t['elapsed_s']) * int(t.get('gpus') or 1)
        chunks.add(int(t['task']))
    for c in chunks:
        n += runs_in.get(c, 0)
    return (gs / n, n) if n else (None, 0)


# ---------------------------------------------------------------- per-run cost model
class CostModel(object):
    """Expected GCD-h per run of every (stage, arm, cell) from the measurements, as 11.4 prescribes."""

    def __init__(self, plan, meas, npar3_s1, npar3_div):
        self.plan, self.meas, self.npar3_s1, self.npar3_div = plan, meas, npar3_s1, npar3_div
        self.used = {}

    def _checks(self, arm, cell=None):
        pr = self.plan['per_run_seconds']
        key = '%s_%s' % (arm, cell) if cell else arm
        return float(pr[key]['checks_expected'])

    def _k1a_based(self, arm, checks):
        k = self.meas.get('k1a', {}).get({'ASP': 'AS'}.get(arm, arm))
        if not k or k['mean_s_per_check'] is None:
            return None
        return k['mean_s_per_check'] * checks + (k['mean_out_s'] or 0.0) + (k['mean_warm_s'] or 0.0) + OVER_S

    def _planning(self, stage, arm, cell, npar):
        e, _ = MK.per_run_seconds(self.plan, stage, arm, cell)
        return e / (float(self.plan['measured']['mlp_packing_npar3']) if npar == 3 else 1.0)

    def gcdh(self, stage, arm, cell, npar):
        key = (stage, arm, cell)
        if key in self.used:
            return self.used[key][0]
        s, src = None, None
        own = self.meas.get(stage, {}).get('%s_%s' % (arm, cell) if cell else arm)
        s1 = self.meas.get('stage1', {}).get({'ASP': 'AS'}.get(arm, arm))
        if npar == 3:
            if stage == 'div' and self.npar3_div is not None:
                s, src = self.npar3_div, 'measured NPAR-3 diversity tasks (sacct GCD-s per run)'
            elif self.npar3_s1 is not None:
                s, src = self.npar3_s1, 'measured NPAR-3 stage-1 tasks (sacct GCD-s per run)'
        elif stage != 'k1a' and own and own['mean_total_s'] is not None:
            s, src = own['mean_total_s'] + OVER_S, 'measured %s mean total_s + 40 s' % stage
        elif MC.ARM_KIND.get(arm) == 'TCN' and stage in ('stage1', 'stage2') and s1 and s1['mean_total_s'] is not None:
            s, src = s1['mean_total_s'] + OVER_S, 'measured stage-1 mean total_s + 40 s'
        elif stage == 'div' and s1 and s1['mean_s_per_check'] is not None:
            s = s1['mean_s_per_check'] * self._checks(arm, cell) + (s1['mean_out_s'] or 0.0) \
                + (s1['mean_warm_s'] or 0.0) + OVER_S
            src = 'stage-1 s/check x expected diversity checks + OUT + WARM + 40 s'
        elif stage in ('stage2', 'asp', 'stage1', 'div'):
            k = self._k1a_based(arm, self._checks(arm, cell))
            if k is not None:
                s, src = k, 'K1a s/check x expected checks + OUT + WARM + 40 s'
        if s is None:
            s, src = self._planning(stage, arm, cell, npar), 'planning (plan_final.json expected, 11.1)'
        g = s / 3600.0
        self.used[key] = (g, src)
        return g


def task_cost(cm, stage, slot):
    chunk, fold, task, npar, runs = slot
    return sum(cm.gcdh(stage, arm, cell, npar) for arm, cell, seed, cid in runs)


def slots_all(stage, tier, k1b):
    return MK.task_slots(stage, list(range(MC.N_FOLDS)), tier, k1b)


def remaining_gcdh(cm, tier, k1b, submitted, exclude):
    """Expected GCD-h of the planned tasks of `tier` not submitted and not in `exclude` {stage: set(chunk)}."""
    tot = 0.0
    for stage in STAGE_DIRS:
        for slot in slots_all(stage, tier, k1b):
            c = slot[0]
            if c in submitted.get(stage, set()) or c in exclude.get(stage, set()):
                continue
            tot += task_cost(cm, stage, slot)
    return tot


def wave_tasks(stage, folds, tier, k1b, submitted):
    return [s for s in MK.task_slots(stage, folds, tier, k1b) if s[0] not in submitted.get(stage, set())]


def resubmit_tasks(stage, chunks, tier, k1b):
    """The planned slots of `chunks` of `stage` at `tier`, whether or not they were submitted before (a resume of an
    incomplete task or the K1b GB rerun; section 6 run status).  A chunk outside the tier's plan is an error."""
    slots = {s[0]: s for s in MK.task_slots(stage, list(range(MC.N_FOLDS)), tier, k1b)}
    bad = [c for c in chunks if c not in slots]
    if bad:
        raise ValueError('resubmit: %s chunk(s) %s are not planned at tier %s%s' % (stage, bad, tier,
                                                                                 ' (K1b kill)' if k1b else ''))
    return [slots[c] for c in sorted(set(chunks))]


WAVE_COMBOS = ({'k1a'}, {'stage1'}, {'stage2'}, {'asp'}, {'div'}, {'asp', 'div'})


def check_wave_shape(stages, wave):
    """11.4 wave units: stage-1 folds (at most 3), a stage-2 fold, an ASP/diversity fold (asp and div together
    allowed), K1a (fold 0)."""
    if set(stages) not in WAVE_COMBOS or len(set(stages)) != len(stages):
        raise ValueError('--next %s: a wave is one stage, or asp,div together (11.4)' % ','.join(stages))
    if stages == ['stage1'] and len(wave) > 3:
        raise ValueError('a stage-1 wave has at most 3 folds (11.4)')
    if stages != ['stage1'] and len(wave) != 1:
        raise ValueError('a %s wave is one fold (11.4: stage 2 by fold, ASP and diversity by fold)' % ','.join(stages))
    if stages == ['k1a'] and wave != [0]:
        raise ValueError('K1a runs on fold 0')


def wave_timelimit_gcdh(plan, configs_root, stage, slots, measured):
    """Sum of the -t of the wave's tasks (GPU 1 each) from plan.csv, else the make_configs list scheduling."""
    rows = read_plan_csv(configs_root, stage)
    tl = {}
    if rows:
        for r in rows:
            tl[int(r['chunk'])] = int(r['timelimit_s'])
    tot, src = 0, set()
    timed = {t[0]: t[4] for t in MK.timed_slots(plan, stage, slots, measured)}
    for s in slots:
        if s[0] in tl:
            tot += tl[s[0]]
            src.add('plan.csv')
        else:
            tot += timed[s[0]]
            src.add('list scheduling')
    return tot / 3600.0, sorted(src)


def project(ledger, plan, runs_root, configs_root, next_stage, wave, tier='T0', k1b=False, resubmit=None):
    """The 11.4 projection and wave check.  next_stage: a stage or a list of stages (asp and div together); wave: the
    folds in submission order.  resubmit {stage: [chunk, ...]}: the wave is exactly these chunks at their -t, even if
    submitted before (resume of an incomplete task, the K1b GB rerun; section 6 run status); wave and next_stage are
    then ignored and no wave-size reduction is tried.  A check whose wave holds no task never passes."""
    if resubmit:
        stages = sorted(resubmit)
    else:
        stages = [next_stage] if isinstance(next_stage, str) else list(next_stage)
    meas, done = measure_runs(runs_root)
    check_attribution(ledger, done, configs_root)
    submitted = submitted_chunks(ledger, done, configs_root)
    n3_s1, n3_s1_runs = npar3_gcds(ledger, configs_root, 'stage1', NPAR3_TASK['stage1'])
    n3_div, n3_div_runs = npar3_gcds(ledger, configs_root, 'div', NPAR3_TASK['div'])
    cm = CostModel(plan, meas, n3_s1, n3_div)
    spent = float(ledger['gcd_h'])
    committed = float(ledger.get('committed_gcd_h') or 0.0)
    measured_t = meas.get('stage1', {})
    tiers = MK.TIERS[MK.TIERS.index(tier):]
    checks, chosen = [], None
    stop_t4 = spent + committed + remaining_gcdh(cm, 'T4', k1b, submitted, {})
    stop = stop_t4 > CAP

    def wave_slots(t, folds):
        if resubmit:
            return {st: resubmit_tasks(st, resubmit[st], t, k1b) for st in stages}
        return {st: wave_tasks(st, folds, t, k1b, submitted) for st in stages}
    sizes = [len(wave)] if resubmit else list(range(len(wave), 0, -1))
    for t in tiers:
        for size in sizes:
            folds = list(wave[:size])
            try:
                ws = wave_slots(t, folds)
            except ValueError as e:
                if t == tier:
                    raise
                checks.append({'tier': t, 'wave': folds, 'n_tasks': 0, 'chunks': [], 'chunks_by_stage': {},
                               'wave_timelimit_gcdh': 0.0, 'timelimit_source': [], 'remaining_gcdh': None,
                               'lhs': None, 'pass': False, 'note': str(e)})
                continue
            wtl, src = 0.0, set()
            for st, sl in ws.items():
                x, sr = wave_timelimit_gcdh(plan, configs_root, st, sl, measured_t)
                wtl += x
                src.update(sr)
            n_tasks = sum(len(v) for v in ws.values())
            rem = remaining_gcdh(cm, t, k1b, submitted, {st: {x[0] for x in sl} for st, sl in ws.items()})
            lhs = spent + committed + wtl + rem
            ok = lhs <= CAP and committed == 0.0 and not stop and n_tasks > 0
            checks.append({'tier': t, 'wave': folds, 'n_tasks': n_tasks,
                           'chunks': sorted(x[0] for sl in ws.values() for x in sl),
                           'chunks_by_stage': {st: [x[0] for x in sl] for st, sl in ws.items()},
                           'wave_timelimit_gcdh': wtl, 'timelimit_source': sorted(src), 'remaining_gcdh': rem,
                           'lhs': lhs, 'pass': ok})
            if ok and chosen is None:
                chosen = checks[-1]
        if chosen is not None:
            break
    full = {}
    for t in MK.TIERS:
        try:
            ws = wave_slots(t, list(wave))
        except ValueError:
            ws = {}
        full[t] = remaining_gcdh(cm, t, k1b, submitted, {st: {x[0] for x in sl} for st, sl in ws.items()})
    ref = chosen or checks[0]
    reasons = []
    if committed > 0:
        reasons.append('committed > 0: a task of the experiment is still queued or running (sequential waves, 11.4)')
    if stop:
        reasons.append('projected T4 %.3f GCD-h > %g: stop (K1 / mid-stage trigger, 11.4)' % (stop_t4, CAP))
    if all(c['n_tasks'] == 0 for c in checks):
        reasons.append('the wave holds no task (every chunk of it was submitted before; use --resubmit for a resume '
                       'or a rerun)')
    if chosen is None and not reasons:
        reasons.append('no tier and wave size passes the 11.4 check')
    cut = None
    if chosen is not None and chosen['tier'] != tier:
        cut = {'from': tier, 'to': chosen['tier'],
               'note': 'provisional until the first run it removes would be submitted; then repeat the check with '
                       'the actual spent GCD-h and apply the cut only if it still fails (11.4)'}
    return {
        'measured_per_arm': {k: v for k, v in sorted(measured_t.items())},
        'measured_by_stage': meas,
        'npar3_gcds_per_run': {'stage1': n3_s1, 'stage1_runs': n3_s1_runs, 'div': n3_div, 'div_runs': n3_div_runs},
        'cost_per_run_gcdh': {'%s|%s|%s' % k: {'gcdh': v[0], 'source': v[1]} for k, v in sorted(
            cm.used.items(), key=lambda kv: tuple('' if x is None else str(x) for x in kv[0]))},
        'projected_remaining_gcdh': full, 'spent': spent, 'committed': committed,
        'wave_timelimit_gcdh': ref['wave_timelimit_gcdh'], 'lhs': ref['lhs'], 'pass': chosen is not None,
        'tier_used': chosen['tier'] if chosen else None, 'tier_cut_provisional': cut,
        'largest_passing_wave': chosen['wave'] if chosen else None, 't4_projection': stop_t4, 'stop': stop,
        'reasons_not_passing': reasons if chosen is None else [], 'checks': checks,
        'submitted': {k: sorted(v) for k, v in sorted(submitted.items())},
        'next': ','.join(stages), 'next_stages': stages, 'wave': list(wave),
        'resubmit': {k: sorted(set(v)) for k, v in sorted((resubmit or {}).items())} or None,
        'tier': tier, 'k1b_kill': bool(k1b), 'cap_gcd_h': CAP}


def parse_resubmit(items):
    """['stage1:2,3', 'stage2:7'] -> {'stage1': [2, 3], 'stage2': [7]}."""
    out = {}
    for it in items or []:
        if ':' not in it:
            raise ValueError('--resubmit %r: use STAGE:CHUNK[,CHUNK]' % it)
        st, cs = it.split(':', 1)
        if st not in STAGE_DIRS:
            raise ValueError('--resubmit %r: unknown stage %s' % (it, st))
        try:
            ch = [int(x) for x in cs.split(',') if x.strip() != '']
        except ValueError:
            raise ValueError('--resubmit %r: chunks must be integers' % it)
        if not ch:
            raise ValueError('--resubmit %r: no chunk' % it)
        out.setdefault(st, []).extend(ch)
    return out


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def resolve(p):
    return p if os.path.isabs(p) else os.path.join(MC.BASE, p)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Projection and 11.4 wave check of the matched experiment (16.10).')
    ap.add_argument('--ledger', required=True)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--plan', default='plan_final/plan_final.json')
    ap.add_argument('--configs', default='configs_matched')
    ap.add_argument('--next', default=None, help='stage of the wave (k1a, stage1, stage2, asp, div) or asp,div')
    ap.add_argument('--wave', default=None, help='folds of the proposed wave, e.g. 1,2,3 (stage 1) or 4 (later stages)')
    ap.add_argument('--resubmit', action='append', default=None, metavar='STAGE:CHUNK[,CHUNK]',
                    help='the wave is these chunks at their -t, submitted before or not (resume of an incomplete task, '
                         'K1b GB rerun); repeatable; replaces --next/--wave')
    ap.add_argument('--tier', default='T0', choices=MK.TIERS)
    ap.add_argument('--k1b-kill', action='store_true')
    ap.add_argument('--out', default=None, help='default results/eval_files/projection_<UTC>.json')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    try:
        resub = parse_resubmit(a.resubmit)
    except ValueError as e:
        raise SystemExit(str(e))
    if resub:
        if a.next or a.wave:
            raise SystemExit('--resubmit replaces --next and --wave')
        stages, wave = sorted(resub), []
    else:
        if not a.next or not a.wave:
            raise SystemExit('--next and --wave are required (or --resubmit)')
        stages = [x for x in a.next.replace(' ', '').split(',') if x]
        if any(x not in STAGE_DIRS for x in stages):
            raise SystemExit('--next: unknown stage in %s' % a.next)
        wave = [int(x) for x in a.wave.replace(' ', '').split(',') if x != '']
        if not wave or any(not 0 <= f < MC.N_FOLDS for f in wave) or len(set(wave)) != len(wave):
            raise SystemExit('--wave must list distinct folds 0..10')
        try:
            check_wave_shape(stages, wave)
        except ValueError as e:
            raise SystemExit(str(e))
    with open(resolve(a.ledger)) as f:
        ledger = json.load(f)
    with open(resolve(a.plan)) as f:
        plan = json.load(f)
    try:
        res = project(ledger, plan, resolve(a.runs), resolve(a.configs), stages, wave, a.tier, a.k1b_kill,
                      resubmit=resub or None)
    except ValueError as e:
        raise SystemExit('project_matched: refused: %s' % e)
    stamp = now_utc()
    res.update(created_utc=stamp, ledger_file=resolve(a.ledger), ledger_sha256=MC.sha256_file(resolve(a.ledger)),
               plan_final_sha256=MC.sha256_file(resolve(a.plan)), runs=resolve(a.runs), configs=resolve(a.configs))
    out = resolve(a.out) if a.out else os.path.join(MC.BASE, 'results', 'eval_files',
                                                    'projection_%s.json' % stamp.replace(':', ''))
    try:
        MC.write_json_atomic(out, res, overwrite=a.overwrite)
    except FileExistsError as e:
        raise SystemExit('project_matched: %s' % e)
    print('spent %.3f + committed %.3f GCD-h; projected T4 %.3f (stop %s)'
          % (res['spent'], res['committed'], res['t4_projection'], res['stop']))
    for c in res['checks']:
        if c['lhs'] is None:
            print('   %s not checkable: %s' % (c['tier'], c.get('note')))
            continue
        print('   %s %s wave %-10s tasks %2d  Timelimit %7.3f  remaining %7.3f  lhs %7.3f  %s'
              % (c['tier'], res['next'], ','.join(str(x) for x in c['wave']) or 'resubmit '
                 + ';'.join('%s:%s' % (k, ','.join(map(str, v))) for k, v in c['chunks_by_stage'].items()),
                 c['n_tasks'], c['wave_timelimit_gcdh'], c['remaining_gcdh'], c['lhs'], 'PASS' if c['pass'] else 'fail'))
    print('result: %s' % ('PASS tier %s wave %s' % (res['tier_used'], res['largest_passing_wave']) if res['pass']
                          else 'NO WAVE PASSES: ' + '; '.join(res['reasons_not_passing'])))
    print('wrote %s' % out)
    return 0 if res['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
