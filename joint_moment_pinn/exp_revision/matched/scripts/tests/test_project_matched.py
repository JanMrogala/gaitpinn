#!/usr/bin/env python3
"""test_project_matched.py - tests of ledger_matched.py, project_matched.py and select_matched.py on synthetic sacct
text, synthetic run directories and a synthetic child (PRE_SPEC.md 11.4, 13 step 3, 16.9, 16.10, 16.14).

  python3 -I -B scripts/tests/test_project_matched.py      (exit 0 = every check PASS)

Ledger (16.10, 13 step 3): a pending array row with empty AllocTRES; a mixed pending/running array; a completed
array with '.batch' energy rows; the 13 step 3 snapshot file (UTC line, squeue output, sacct block in the 16.10
format without ConsumedEnergyRaw) through the CLI --pending-check (PASS, committed 0.5 GCD-h) and a failing variant;
a job cancelled while pending; a started row without a GPU count (error); rows of jobs not in jobs.txt; the
completed-row format returned by LUMI's sacct on 2026-11-06 (read-only query of an exp_pde_pinn job).
Projection (11.4): synthetic K1a and pilot runs and ledger; the projected remaining GCD-h per tier, the wave
Timelimit, lhs, the chosen tier and wave size and the T4 stop are recomputed here independently (plain loops over
the plan, not make_configs_matched.task_slots) and compared; committed > 0 never passes; a large T4 projection stops;
the post-pilot -t of make_configs_matched.py --measured.
Selection (16.9): constant-predictor RMSE against a brute-force value, run status rules, tie-break, K3/K5/K5b
counts, the K1b pilot rule, refusal to rewrite selection.json, --pilot never writing selection.json, and that a
value stored under any other metrics.json key never reaches the output.
Everything is synthetic; no run output of the experiment exists or is read.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)   # python -I drops the script dir; the modules under test live one level up

import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402
import make_configs_matched as MK  # noqa: E402
import ledger_matched as LM  # noqa: E402
import project_matched as PM  # noqa: E402
import select_matched as SM  # noqa: E402

PLAN = os.path.join(MC.BASE, 'plan_final', 'plan_final.json')
RESULTS = []
HDR = 'JobID|JobName|State|Timelimit|ElapsedRaw|ReqTRES|AllocTRES'
REQ = 'billing=7,cpu=7,gres/gpu:a100=1,mem=60G,node=1'
ALLOC = 'billing=14,cpu=14,gres/gpu:mi250=1,mem=60G,node=1'


def check(cond, what):
    RESULTS.append(('PASS ' if cond else 'FAIL ') + what)
    return cond


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol * max(1.0, abs(b))


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def ledger_of(text, jobs_text):
    pre, block = LM.extract_sacct_block(text)
    rows, energy = LM.parse_rows(block)
    td = tempfile.mkdtemp()
    try:
        p = os.path.join(td, 'jobs.txt')
        open(p, 'w').write(jobs_text)
        ids = LM.gcdh.read_jobs(p)
        ann = LM.read_annotations(p)
    finally:
        shutil.rmtree(td)
    return LM.build_ledger(rows, ids, ann, energy), rows


# ---------------------------------------------------------------- ledger
def test_ledger():
    # 1. pending array row, empty AllocTRES
    t = '\n'.join([HDR, '100_[0-4%%2]|exp_matched|PENDING|02:30:00|0|%s|' % REQ]) + '\n'
    led, _ = ledger_of(t, '100  # stage=stage1 fold=00\n')
    check(led['gcd_h'] == 0.0 and close(led['committed_gcd_h'], 5 * 9000 / 3600.0)
          and [x['task'] for x in led['tasks_seen']] == [0, 1, 2, 3, 4]
          and all(x['stage'] == 'stage1' for x in led['tasks_seen']) and led['pending_job_ids'] == ['100']
          and led['job_ids_without_sacct_rows'] == [] and led['energy_J'] is None,
          'ledger: pending array row with empty AllocTRES -> spent 0, committed 12.5 GCD-h, 5 tasks seen')
    # 2. mixed pending/running array (sacct without -X: a .batch step of a running task)
    t = '\n'.join(['JobID|JobName|State|Timelimit|ElapsedRaw|ReqTRES|AllocTRES|ConsumedEnergyRaw',
                   '101_0|exp_matched|RUNNING|00:53:00|600|%s|%s|' % (REQ, ALLOC),
                   '101_0.batch|batch|RUNNING||600||cpu=14,gres/gpu:mi250=1,mem=60G,node=1|',
                   '101_1|exp_matched|RUNNING|00:53:00|100|%s|%s|' % (REQ, ALLOC),
                   '101_[2-3]|exp_matched|PENDING|00:53:00|0|%s||' % REQ]) + '\n'
    led, _ = ledger_of(t, '101 # stage=div fold=00\n')
    want_c = (3180 - 600) + (3180 - 100) + 2 * 3180
    check(close(led['gcd_h'], 700 / 3600.0) and led['committed_s'] == want_c and led['n_tasks'] == 2
          and sorted((x['task'], x['state']) for x in led['tasks_seen'])
          == [(0, 'RUNNING'), (1, 'RUNNING'), (2, 'PENDING'), (3, 'PENDING')],
          'ledger: mixed pending/running array -> spent 700 s, committed (TL - elapsed) + 2 TL')
    # 3. completed array with energy, plus a job not in jobs.txt
    t = '\n'.join(['JobID|JobName|State|Timelimit|ElapsedRaw|ReqTRES|AllocTRES|ConsumedEnergyRaw',
                   '102_0|exp_matched|COMPLETED|00:30:00|1000|%s|%s|' % (REQ, ALLOC),
                   '102_0.batch|batch|COMPLETED||1000||cpu=14,gres/gpu:mi250=1,mem=60G,node=1|3600000',
                   '102_1|exp_matched|COMPLETED|00:30:00|500|%s|%s|' % (REQ, ALLOC),
                   '102_1.batch|batch|COMPLETED||500||cpu=14,gres/gpu:mi250=1,mem=60G,node=1|1800000',
                   '999_0|other|COMPLETED|00:30:00|5000|%s|%s|' % (REQ, ALLOC)]) + '\n'
    led, _ = ledger_of(t, '102\n')
    check(close(led['gcd_h'], 1500 / 3600.0) and led['committed_gcd_h'] == 0.0 and close(led['kwh'], 1.5)
          and led['ignored_sacct_rows'] == ['999_0'] and led['cap_gcd_h'] == 120.0 and not led['cap_reached']
          and all(x['stage'] is None for x in led['tasks_seen']),
          'ledger: completed array -> spent 1500 s, 1.5 kWh, committed 0, foreign job ignored, cap 120')
    # 4. cancelled while pending; non-gres ReqTRES defaults to 1 GPU
    t = '\n'.join([HDR, '103_[0-1]|exp_matched|CANCELLED by 1234|01:00:00|0|%s|' % REQ,
                   '104|exp_matched|PENDING|01:00:00|0|billing=7,cpu=7,mem=60G,node=1|']) + '\n'
    led, _ = ledger_of(t, '103\n104\n')
    check(led['gcd_h'] == 0.0 and len(led['never_started']) == 1 and led['never_started'][0]['n_tasks'] == 2
          and led['committed_s'] == 3600 and led['committed_rows'][0]['gpu_source'] == 'default 1',
          'ledger: cancelled-while-pending row costs 0; pending row without gres counts 1 GPU')
    # 5. a started row without a GPU count is an error
    t = '\n'.join([HDR, '105_0|exp_matched|COMPLETED|01:00:00|50|%s|cpu=7,mem=60G' % REQ]) + '\n'
    try:
        ledger_of(t, '105\n')
        check(False, 'ledger: started row without GPU count raises')
    except ValueError:
        check(True, 'ledger: started row without GPU count raises')
    # 6. the completed-row format returned by LUMI's sacct (-X -P, 16.10 format; read-only query 2026-11-06)
    t = '\n'.join([HDR,
                   '23478703_0|exp_pdepinn|COMPLETED|02:00:00|2216|billing=7,cpu=7,gres/gpu:a100=1,mem=60G,node=1|'
                   'billing=14,cpu=14,gres/gpu:mi250=1,mem=60G,node=1',
                   '23478703_1|exp_pdepinn|COMPLETED|02:00:00|2256|billing=7,cpu=7,gres/gpu:a100=1,mem=60G,node=1|'
                   'billing=14,cpu=14,gres/gpu:mi250=1,mem=60G,node=1']) + '\n'
    led, _ = ledger_of(t, '23478703\n')
    check(close(led['gcd_h'], 4472 / 3600.0) and len(led['foreign_job_names']) == 2 and led['committed_s'] == 0,
          'ledger: LUMI -X -P completed rows parse (4472 GCD-s; job name flagged as not exp_matched)')
    # 7. a header without State/Timelimit is refused
    try:
        LM.parse_rows('JobID|ElapsedRaw|AllocTRES|ConsumedEnergyRaw\n1_0|5|gres/gpu=1|\n')
        check(False, 'ledger: header without State/Timelimit refused')
    except ValueError:
        check(True, 'ledger: header without State/Timelimit refused')


def test_pending_snapshot():
    """13 step 3: snapshot file and the CLI --pending-check."""
    td = tempfile.mkdtemp()
    try:
        snap = os.path.join(td, 'sacct_k1a_pending.txt')
        open(snap, 'w').write('\n'.join([
            'snapshot_utc 2026-11-07T10:00:00Z',
            '             JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)',
            '       24000001_[0]   small-g exp_matc USERNAME PD       0:00      1 (Priority)',
            '',
            HDR,
            '24000001_[0]|exp_matched|PENDING|00:30:00|0|%s|' % REQ,
            'end of snapshot']) + '\n')
        jobs = os.path.join(td, 'jobs.txt')
        open(jobs, 'w').write('# jobs\n24000001  # stage=k1a fold=00 K1a submitted 2026-11-07T09:59:00Z\n')
        chk = os.path.join(td, 'sacct_pending_check.txt')
        rc = quiet(LM.main, [snap, '--jobs', jobs, '--out', os.path.join(td, 'ledger.json'), '--pending-check',
                             '24000001', '--expect-committed-gcdh', '0.5', '--pending-check-out', chk])
        txt = open(chk).read()
        led = json.load(open(os.path.join(td, 'ledger.json')))
        check(rc == 0 and sum(ln.startswith('PASS ') for ln in txt.splitlines()) == 4 and 'overall PASS' in txt and led['gcd_h'] == 0.0
              and close(led['committed_gcd_h'], 0.5) and led['sacct_preamble'][0].startswith('snapshot_utc'),
              '13 step 3: pending K1a snapshot -> (i) (ii) (iii) PASS, committed 0.5 GCD-h, spent 0')
        # failing variant: the job is already running
        snap2 = os.path.join(td, 'snap2.txt')
        open(snap2, 'w').write('\n'.join([HDR, '24000001_0|exp_matched|RUNNING|00:30:00|60|%s|%s' % (REQ, ALLOC)])
                               + '\n')
        chk2 = os.path.join(td, 'chk2.txt')
        rc2 = quiet(LM.main, [snap2, '--jobs', jobs, '--out', os.path.join(td, 'ledger2.json'), '--pending-check',
                              '24000001', '--pending-check-out', chk2])
        check(rc2 == 1 and 'overall FAIL' in open(chk2).read(), '13 step 3: a running job fails the pending check')
        try:
            quiet(LM.main, [snap, '--jobs', jobs, '--out', os.path.join(td, 'ledger.json')])
            check(False, 'ledger CLI refuses to overwrite without --overwrite')
        except SystemExit:
            check(True, 'ledger CLI refuses to overwrite without --overwrite')
    finally:
        shutil.rmtree(td)


# ---------------------------------------------------------------- projection
def write_run(root, stage, name, total, train, secs, n_attempts=1, extra=None):
    d = os.path.join(root, stage, name)
    os.makedirs(d, exist_ok=True)
    m = {'total_seconds': total, 'train_seconds': train, 'n_attempts': n_attempts, 'checks_run': len(secs)}
    m.update(extra or {})
    json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'))
    with open(os.path.join(d, 'curve.csv'), 'w') as f:
        f.write('check,rows_seen,steps,epoch,epoch_frac,train_loss,val_rmse,seconds,val_seconds\n')
        for i, s in enumerate(secs):
            f.write('%d,%d,%d,1,0.1,0.5,0.4,%.4f,0.1\n' % (i + 1, (i + 1) * 2 ** 20, (i + 1) * 256, s))
    open(os.path.join(d, 'done.txt'), 'w').write('done\n')


def make_scenario(td, tcn_spc, tcn_total, mlp_task_s, pending=False, extra_rows=(), extra_jobs='', drop_stage=False):
    """configs (k1a, stage1), K1a runs and fold-0 pilot runs, and a ledger; returns (ledger, runs, configs).
    extra_rows / extra_jobs are appended to the sacct rows and jobs.txt; drop_stage removes the stage= comment of the
    pilot MLP job 301."""
    folds_path = os.path.join(td, 'folds.json')
    json.dump({'folds': [{'fold': i} for i in range(11)]}, open(folds_path, 'w'))
    cfg = os.path.join(td, 'configs_matched')
    for st in ('k1a', 'stage1'):
        quiet(MK.main, ['--stage', st, '--folds', folds_path, '--plan', PLAN, '--out', cfg,
                        '--created', '2026-11-06T21:00:00Z', '--overwrite'])
    runs = os.path.join(td, 'runs')
    for arm in MC.K1A_ARMS:                     # K1a: 8 checks, warm 10 s, s/check 1 (MLP) or 10 (TCN), OUT 20 s
        c = 1.0 if MC.ARM_KIND[arm] == 'MLP' else 10.0
        secs = [10 + c * k for k in range(1, 9)]
        write_run(runs, 'k1a', MC.run_name_k1a(arm), secs[-1] + 20, secs[-1], secs)
    for arm in MC.ARMS_TUNED:                   # pilot fold 0
        for cid, _ in MC.grid_of(arm):
            if MC.ARM_KIND[arm] == 'TCN':
                secs = [15 + tcn_spc * k for k in range(1, 51)]
                write_run(runs, 'stage1', MC.run_name_main(0, arm, cid, 0), tcn_total, tcn_total - 20, secs)
            else:
                secs = [12 + 2.0 * k for k in range(1, 61)]
                write_run(runs, 'stage1', MC.run_name_main(0, arm, cid, 0), 150, 132, secs)
    rows = [HDR, '300_0|exp_matched|COMPLETED|00:30:00|1000|%s|%s' % (REQ, ALLOC),
            '301_0|exp_matched|COMPLETED|00:53:00|%d|%s|%s' % (mlp_task_s, REQ, ALLOC)]
    rows += ['302_%d|exp_matched|COMPLETED|02:30:00|4000|%s|%s' % (i, REQ, ALLOC) for i in (1, 2, 3, 4)]
    jobs = '300 # stage=k1a\n301 # stage=stage1 fold=00\n302 # stage=stage1 fold=00\n'
    if drop_stage:
        jobs = jobs.replace('301 # stage=stage1 fold=00', '301 # fold=00')
    rows += list(extra_rows)
    jobs += extra_jobs
    if pending:
        rows.append('303_[5]|exp_matched|PENDING|00:53:00|0|%s|' % REQ)
        jobs += '303 # stage=stage1 fold=01\n'
    led, _ = ledger_of('\n'.join(rows) + '\n', jobs)
    return led, runs, cfg


def independent(plan, tcn_spc, tcn_total, mlp_task_s, spent, next_stage, wave, k1b=False):
    """Independent re-computation of 11.4 for the synthetic scenario: {(tier, size): (wave_tl, remaining, lhs)} and
    the T4 projection (fold 0 stage 1 and K1a submitted)."""
    pr = plan['per_run_seconds']
    npar3 = mlp_task_s / 16.0
    tcn_s = tcn_total + 40.0

    def k1a_cost(arm, checks):
        return 1.0 * checks + 20 + 10 + 40       # K1a MLP: s/check 1, OUT 20, WARM 10

    def stage1(f):
        if f == 0:
            return 0.0
        return 16 * npar3 + sum(4 * tcn_s for a in ('G', 'GB', 'GD', 'GS') if not (a == 'GB' and k1b))

    def stage2(f, tier):
        s = sum(2 * k1a_cost(a, pr[a]['checks_expected']) for a in ('A', 'B', 'D', 'AS'))
        for a in ('G', 'GB', 'GD', 'GS'):
            if (a == 'GB' and k1b) or (a == 'GS' and tier == 'T4'):
                continue
            s += 2 * tcn_s
        return s

    def asp(f, tier):
        return 0.0 if tier != 'T0' else 3 * k1a_cost('AS', pr['ASP']['checks_expected'])

    def div(f, tier):
        s = 12 * npar3
        ti = MK.TIERS.index(tier)
        for a in ('G', 'GB'):
            if k1b or ti >= 3:
                continue
            cells = ('k2V', 'k16V') if ti == 2 else MC.DIV_CELLS
            s += sum(tcn_spc * pr['%s_%s' % (a, c)]['checks_expected'] + 20 + 15 + 40 for c in cells)
        return s

    stages = [next_stage] if isinstance(next_stage, str) else list(next_stage)

    def remaining(tier, excl):
        tot = 0.0
        for f in range(11):
            if ('stage1', f) not in excl:
                tot += stage1(f)
            if ('stage2', f) not in excl:
                tot += stage2(f, tier)
            if ('asp', f) not in excl:
                tot += asp(f, tier)
            if ('div', f) not in excl:
                tot += div(f, tier)
        return tot / 3600.0

    tl = {'stage1': 3180 + 8220 + 3 * 9000 - (9000 if k1b else 0)}
    res = {}
    for tier in MK.TIERS:
        for size in range(len(wave), 0, -1):
            fs = wave[:size]
            excl = {(st, f) for st in stages for f in fs}
            wtl = len(fs) * tl[stages[0]] / 3600.0 if stages == ['stage1'] else None
            rem = remaining(tier, excl)
            res[(tier, size)] = (wtl, rem, spent + wtl + rem if wtl is not None else None)
    return res, spent + remaining('T4', set())


def test_projection():
    with open(PLAN) as f:
        plan = json.load(f)
    for label, spc, total, mlp_s in (('passes', 9.0, 600.0, 1600), ('tight', 9.0, 1300.0, 1600),
                                     ('stop', 30.0, 3000.0, 5000)):
        td = tempfile.mkdtemp()
        try:
            led, runs, cfg = make_scenario(td, spc, total, mlp_s)
            res = PM.project(led, plan, runs, cfg, 'stage1', [1, 2, 3], 'T0')
            spent = (1000 + mlp_s + 16000) / 3600.0
            ind, t4 = independent(plan, spc, total, mlp_s, spent, 'stage1', [1, 2, 3])
            got = {(c['tier'], len(c['wave'])): (c['wave_timelimit_gcdh'], c['remaining_gcdh'], c['lhs'])
                   for c in res['checks']}
            agree = all(all(close(g, e, 1e-9) for g, e in zip(got[k], ind[k])) for k in got)
            check(agree and len(got) > 0, 'projection (%s): wave Timelimit, remaining and lhs of every evaluated '
                  '(tier, size) equal the independent computation (%d checks)' % (label, len(got)))
            check(close(res['t4_projection'], t4) and res['stop'] == (t4 > 120), 'projection (%s): T4 projection '
                  '%.3f and stop %s' % (label, t4, t4 > 120))
            exp_choice = None
            if not t4 > 120:
                for tier in MK.TIERS:
                    for size in (3, 2, 1):
                        if ind[(tier, size)][2] <= 120:
                            exp_choice = (tier, size)
                            break
                    if exp_choice:
                        break
            got_choice = (res['tier_used'], len(res['largest_passing_wave'])) if res['pass'] else None
            check(got_choice == exp_choice, 'projection (%s): chosen tier/wave %s == independent %s'
                  % (label, got_choice, exp_choice))
            check(close(res['npar3_gcds_per_run']['stage1'], mlp_s / 16.0) and close(res['spent'], spent)
                  and res['submitted'] == {'k1a': [0], 'stage1': [0, 1, 2, 3, 4]},
                  'projection (%s): NPAR-3 GCD-s per run, spent and submitted chunks' % label)
            if label == 'passes':
                lj, oj = os.path.join(td, 'ledger.json'), os.path.join(td, 'projection.json')
                json.dump(led, open(lj, 'w'))
                rc = quiet(PM.main, ['--ledger', lj, '--runs', runs, '--plan', PLAN, '--configs', cfg, '--next', 'stage1',
                                     '--wave', '1,2,3', '--out', oj])
                pj = json.load(open(oj))
                need = {'measured_per_arm', 'projected_remaining_gcdh', 'spent', 'committed', 'wave_timelimit_gcdh',
                        'lhs', 'pass', 'tier_used', 'largest_passing_wave', 't4_projection', 'stop'}
                check(rc == 0 and need <= set(pj) and pj['pass'] and pj['largest_passing_wave'] == [1, 2, 3],
                      'project_matched CLI: exit 0, the 16.10 output keys, wave 1,2,3 passes')
            m = res['measured_per_arm']['G']
            check(m['n_runs'] == 4 and close(m['mean_s_per_check'], spc) and close(m['mean_warm_s'], 15.0)
                  and close(m['mean_out_s'], 20.0) and close(m['mean_total_s'], total),
                  'projection (%s): measured G s/check, WARM, OUT, total' % label)
        finally:
            shutil.rmtree(td)
    # committed > 0 never passes
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600, pending=True)
        res = PM.project(led, plan, runs, cfg, 'stage1', [1, 2, 3], 'T0')
        check(not res['pass'] and res['committed'] > 0 and any('committed' in r for r in res['reasons_not_passing']),
              'projection: committed > 0 (a queued task) never passes')
        # a later stage with a resubmitted (pending) chunk counts it as submitted
        check(5 in res['submitted']['stage1'], 'projection: a pending chunk counts as submitted')
    finally:
        shutil.rmtree(td)
    test_resubmission(plan)
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600)
        res = PM.project(led, plan, runs, cfg, 'stage1', [1, 2, 3], 'T0', k1b=True)
        spent = (1000 + 1600 + 16000) / 3600.0
        ind, t4 = independent(plan, 9.0, 600.0, 1600, spent, 'stage1', [1, 2, 3], k1b=True)
        c0 = res['checks'][0]
        # the configs on disk are the T0 set (with GB), so the wave Timelimit comes from plan.csv for chunks that
        # exist in the K1b plan: GB chunks are not in the K1b wave
        check(close(c0['remaining_gcdh'], ind[('T0', 3)][1]) and close(res['t4_projection'], t4)
              and close(c0['wave_timelimit_gcdh'], ind[('T0', 3)][0]),
              'projection: K1b kill removes GB stage 1/2 and every TCN diversity cell')
        # post-pilot -t (11.4): measured ceiling above the planning ceiling raises the G task's -t
        pj = os.path.join(td, 'projection.json')
        json.dump(res, open(pj, 'w'))
        fj = os.path.join(td, 'folds.json')
        quiet(MK.main, ['--stage', 'stage1', '--folds', fj, '--plan', PLAN, '--out', os.path.join(td, 'c2'),
                        '--created', '2026-11-06T21:00:00Z', '--measured', pj, '--fold-list', '1'])
        rows = list(__import__('csv').DictReader(open(os.path.join(td, 'c2', 'stage1', 'plan.csv'))))
        tl = {r['task']: int(r['timelimit_s']) for r in rows}
        check(tl == {'MLP': 3180, 'G': 8220, 'GB': 9000, 'GD': 9000, 'GS': 9000},
              'post-pilot -t: measured ceilings below the planning ceilings keep the 11.4 values')
        res2 = dict(res, measured_per_arm=dict(res['measured_per_arm'],
                                               G=dict(res['measured_per_arm']['G'], max_s_per_check=20.0)))
        json.dump(res2, open(pj, 'w'))
        quiet(MK.main, ['--stage', 'stage1', '--folds', fj, '--plan', PLAN, '--out', os.path.join(td, 'c2'),
                        '--created', '2026-11-06T21:00:00Z', '--measured', pj, '--fold-list', '1', '--overwrite'])
        rows = list(__import__('csv').DictReader(open(os.path.join(td, 'c2', 'stage1', 'plan.csv'))))
        tl = {r['task']: int(r['timelimit_s']) for r in rows}
        want_g = int(math.ceil(4 * (20 + 15 + 120 * 20.0 + 40) * 1.10 / 60.0) * 60)
        check(tl['G'] == want_g and tl['GB'] == 9000, 'post-pilot -t: G s/check 20 -> -t %d s (max of planning and '
              'measured, list scheduling x 1.10)' % want_g)
    finally:
        shutil.rmtree(td)


def test_resubmission(plan):
    """OPS-1 (resubmissions under the 11.4 check), OPS-4 (asp,div waves; one fold for later stages), OPS-5 (stage
    attribution of sacct tasks)."""
    # fold 1 of stage 1 ran (chunks 5-9), chunk 7 (GB) timed out: its resume must be checkable at its Timelimit
    f1 = ['304_%d|exp_matched|%s|%s|%d|%s|%s' % (c, 'TIMEOUT' if c == 7 else 'COMPLETED',
                                                  '00:53:00' if c == 5 else '02:30:00', 3000, REQ, ALLOC)
          for c in (5, 6, 7, 8, 9)]
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600, extra_rows=f1, extra_jobs='304 # stage=stage1 fold=01\n')
        plain = PM.project(led, plan, runs, cfg, 'stage1', [1], 'T0')
        check(not plain['pass'] and plain['checks'][0]['n_tasks'] == 0
              and any('no task' in r for r in plain['reasons_not_passing']),
              'projection: a wave whose chunks were all submitted before holds 0 tasks and never passes')
        res = PM.project(led, plan, runs, cfg, None, [], 'T0', resubmit={'stage1': [7]})
        c = res['checks'][0]
        check(c['n_tasks'] == 1 and c['chunks'] == [7] and close(c['wave_timelimit_gcdh'], 9000 / 3600.0)
              and close(c['remaining_gcdh'], plain['checks'][0]['remaining_gcdh'])
              and close(c['lhs'], res['spent'] + 9000 / 3600.0 + c['remaining_gcdh']) and res['pass'],
              'projection --resubmit stage1:7: the resumed GB task enters the check at its -t (2.5 GCD-h), lhs %.3f'
              % c['lhs'])
        lj, oj = os.path.join(td, 'ledger.json'), os.path.join(td, 'proj_resub.json')
        json.dump(led, open(lj, 'w'))
        rc = quiet(PM.main, ['--ledger', lj, '--runs', runs, '--plan', PLAN, '--configs', cfg,
                             '--resubmit', 'stage1:7', '--out', oj])
        pj = json.load(open(oj))
        check(rc == 0 and pj['resubmit'] == {'stage1': [7]} and pj['checks'][0]['n_tasks'] == 1,
              'project_matched CLI --resubmit stage1:7')
        try:
            PM.resubmit_tasks('stage1', [7], 'T0', True)
            check(False, 'resubmit: a chunk outside the K1b plan (fold-1 GB) is refused')
        except ValueError:
            check(True, 'resubmit: a chunk outside the K1b plan (fold-1 GB) is refused')
        ok_k1b = [s[0] for s in PM.resubmit_tasks('stage1', [2], 'T0', True)] == [2]
        check(ok_k1b, 'resubmit: the K1b GB rerun (stage1 chunk 2, fold 0) is a planned chunk under --k1b-kill')
    finally:
        shutil.rmtree(td)
    # tasks cancelled while pending (never started) do not count as submitted
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600,
                                       extra_rows=['305_[5-9]|exp_matched|CANCELLED|02:30:00|0|%s|' % REQ],
                                       extra_jobs='305 # stage=stage1 fold=01\n')
        res = PM.project(led, plan, runs, cfg, 'stage1', [1], 'T0')
        check(len(led['never_started']) == 1 and 5 not in res['submitted'].get('stage1', [])
              and res['checks'][0]['n_tasks'] == 5,
              'projection: tasks cancelled while pending (never_started) are not submitted; the wave holds 5 tasks')
    finally:
        shutil.rmtree(td)
    # asp,div as one wave of one fold; later stages one fold per wave
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600)
        spent = (1000 + 1600 + 16000) / 3600.0
        both = PM.project(led, plan, runs, cfg, ['asp', 'div'], [3], 'T0')
        ra = PM.project(led, plan, runs, cfg, 'asp', [3], 'T0')
        rd = PM.project(led, plan, runs, cfg, 'div', [3], 'T0')
        ind, _ = independent(plan, 9.0, 600.0, 1600, spent, ['asp', 'div'], [3])
        cb = both['checks'][0]
        check(cb['n_tasks'] == ra['checks'][0]['n_tasks'] + rd['checks'][0]['n_tasks'] == 5
              and close(cb['wave_timelimit_gcdh'], ra['checks'][0]['wave_timelimit_gcdh'] + rd['checks'][0]['wave_timelimit_gcdh'])
              and close(cb['remaining_gcdh'], ind[('T0', 1)][1]) and cb['chunks_by_stage'] == {'asp': [3], 'div': [12, 13, 14, 15]},
              'projection --next asp,div: ASP and diversity tasks of fold 3 in one wave (Timelimits added, remaining '
              'without both = independent value)')
        bad = 0
        for st, w in ((['stage2'], [1, 2]), (['asp', 'div'], [3, 4]), (['stage1', 'stage2'], [1]), (['stage1'], [1, 2, 3, 4]),
                      (['k1a'], [1])):
            try:
                PM.check_wave_shape(st, w)
            except ValueError:
                bad += 1
        good = 0
        for st, w in ((['stage2'], [4]), (['asp', 'div'], [3]), (['stage1'], [1, 2, 3]), (['div'], [0])):
            try:
                PM.check_wave_shape(st, w)
                good += 1
            except ValueError:
                pass
        check(bad == 5 and good == 4, 'wave shape: one fold for stage2/asp/div/asp,div, at most 3 for stage 1, asp+div '
                                      'the only stage combination')
        lj = os.path.join(td, 'ledger.json')
        json.dump(led, open(lj, 'w'))
        try:
            quiet(PM.main, ['--ledger', lj, '--runs', runs, '--plan', PLAN, '--configs', cfg, '--next', 'stage2',
                            '--wave', '1,2', '--out', os.path.join(td, 'x.json')])
            check(False, 'project_matched CLI refuses a 2-fold stage-2 wave')
        except SystemExit:
            check(True, 'project_matched CLI refuses a 2-fold stage-2 wave')
    finally:
        shutil.rmtree(td)
    # a pilot MLP job without its stage= comment: the measured NPAR-3 cost would fall back silently -> refused
    td = tempfile.mkdtemp()
    try:
        led, runs, cfg = make_scenario(td, 9.0, 600.0, 1600, drop_stage=True)
        try:
            PM.project(led, plan, runs, cfg, 'stage1', [1, 2, 3], 'T0')
            check(False, 'projection refuses an unattributed sacct task')
        except ValueError as e:
            check('stage=' in str(e) and '301' in str(e), 'projection refuses a sacct task without a jobs.txt stage= '
                  'comment and a complete NPAR-3 pilot chunk without an attributed task')
    finally:
        shutil.rmtree(td)


# ---------------------------------------------------------------- selection
def make_child(d, n=4000, seed=7):
    os.makedirs(d)
    rng = np.random.default_rng(seed)
    split = rng.integers(-1, 5, n).astype(np.int8)
    valid = rng.random(n) > 0.1
    Y = rng.normal(0.3, 1.2, (n, 3)).astype(np.float32)
    Y[5] = np.nan
    np.savez_compressed(os.path.join(d, 'frames.npz'), split=split, valid=valid)
    np.save(os.path.join(d, 'Y.npy'), Y)
    tr = np.flatnonzero((split == 0) & valid & np.isfinite(Y).all(1))
    va = np.flatnonzero((split == 1) & valid & np.isfinite(Y).all(1))
    mu = Y[tr].astype(np.float64).mean(0)
    return math.sqrt(((Y[va].astype(np.float64) - mu) ** 2).mean())


def test_selection():
    td = tempfile.mkdtemp()
    try:
        children = os.path.join(td, 'children')
        brute = make_child(os.path.join(children, 'f00'))
        c = SM.constant_predictor_rmse(os.path.join(children, 'f00'))
        check(close(c, brute, 1e-12), 'select: constant-predictor validation RMSE equals the brute-force value')
        runs = os.path.join(td, 'runs', 'stage1')
        SENT = 987.654321

        def put(arm, cid, sel, **kw):
            d = os.path.join(runs, MC.run_name_main(0, arm, cid, 0))
            os.makedirs(d)
            m = dict(selection_metric=sel, best_check=kw.get('best', 10), checks_run=50, steps_to_best=100,
                     rows_seen_at_best=1, n_params=kw.get('npar', 1000), train_seconds=1.0,
                     stop_reason=kw.get('stop', 'early_stopping'), n_attempts=1,
                     test_primary={'all': {'pooled': SENT}}, val={'all': {'pooled': sel}})
            json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'))
            if not kw.get('missing'):
                open(os.path.join(d, 'done.txt'), 'w').write('x\n')
        g = {a: [cid for cid, _ in MC.grid_of(a)] for a in MC.ARMS_TUNED}
        # A: tie on the metric -> fewer params wins
        put('A', g['A'][0], 0.5, npar=2000)
        put('A', g['A'][1], 0.5, npar=1500)
        put('A', g['A'][2], 0.6)
        put('A', g['A'][3], 0.7)
        # B: lowest metric non-finite-after-best is usable and flagged; one above the constant predictor fails
        put('B', g['B'][0], 0.4, stop='non_finite_training_loss', best=3)
        put('B', g['B'][1], c + 0.1)
        put('B', g['B'][2], float('nan'))
        put('B', g['B'][3], 0.45, stop='non_finite_training_loss', best=0)
        # D: all failed (K3)
        for cid in g['D']:
            put('D', cid, c + 1.0)
        # AS: one missing run (no done.txt), others fine; first-check selected
        put('AS', g['AS'][0], 0.3, best=1)
        put('AS', g['AS'][1], 0.2, missing=True)
        put('AS', g['AS'][2], 0.35)
        put('AS', g['AS'][3], 0.36)
        # TCN: G best 0.30; GB best 0.55 (ratio 1.83 <= 2); max_checks flags
        for i, cid in enumerate(g['G']):
            put('G', cid, 0.30 + 0.01 * i, stop='max_checks')
        for i, cid in enumerate(g['GB']):
            put('GB', cid, 0.55 + 0.01 * i)
        for a in ('GD', 'GS'):
            for i, cid in enumerate(g[a]):
                put(a, cid, 0.4 + 0.01 * i)
        body, meta = SM.select(runs, children, [0])
        f0 = body['folds']['00']
        check(f0['A']['config_id'] == g['A'][1], 'select: tie on the metric -> fewer parameters')
        check(f0['B']['config_id'] == g['B'][0] and 'non_finite_after_best' in f0['B']['flags']
              and [e['status'] for e in f0['B']['grid']] == ['usable', 'failed', 'failed', 'failed'],
              'select: status rules (non-finite after a finite best usable+flagged; >= constant, NaN, '
              'non-finite at check 0 failed)')
        check(f0['D']['status'] == 'failed' and body['k3']['D'] == [0] and body['k3']['AS'] == [],
              'select: all configs failed -> K3 fold; a missing run is not a K3 event')
        check(f0['AS']['config_id'] == g['AS'][0] and body['missing_runs'] == [MC.run_name_main(0, 'AS', g['AS'][1], 0)]
              and body['k5b_first_check']['AS']['n_first_check'] == 1,
              'select: missing run listed, selection among complete runs, K5b first-check count')
        check(body['k5_max_checks']['G']['n_max_checks'] == 1 and body['k5_max_checks']['G']['above_25pct'],
              'select: K5 max_checks count and share')
        rule = SM.pilot_rule(body['folds'], meta)
        check(rule['pass'] and close(rule['ratio'], 0.55 / 0.30), 'select: K1b pilot rule passes at ratio 1.83')
        # pilot CLI: writes selection_pilot.json, never selection.json; no value of another key leaks
        ev = os.path.join(td, 'ev')
        folds = os.path.join(td, 'folds.json')
        json.dump({'folds': [{'fold': i} for i in range(11)]}, open(folds, 'w'))
        out_p = os.path.join(ev, 'selection_pilot.json')
        rc = quiet(SM.main, ['--runs', runs, '--folds', folds, '--children', children, '--pilot', '--out', out_p,
                             '--configs', os.path.join(td, 'nocfg')])
        txt = open(out_p).read()
        check(rc == 0 and '987.654321' not in txt and 'test_primary' not in txt
              and json.loads(txt)['pilot_gb_rule']['pass'],
              'select --pilot: selection_pilot.json written, no value of a non-section-6 key in it')
        try:
            quiet(SM.main, ['--runs', runs, '--folds', folds, '--children', children, '--pilot',
                            '--out', os.path.join(ev, 'selection.json')])
            check(False, 'select --pilot refuses selection.json')
        except SystemExit:
            check(True, 'select --pilot refuses selection.json')
        open(os.path.join(ev, 'selection.json'), 'w').write('{}')
        try:
            quiet(SM.main, ['--runs', runs, '--folds', folds, '--children', children,
                            '--out', os.path.join(ev, 'selection.json')])
            check(False, 'select refuses to rewrite selection.json')
        except SystemExit:
            check(True, 'select refuses to rewrite selection.json')
        # final mode: selection.json is written once together with its sha256 record (13 step 4; review OPS-2)
        for fo in range(1, 11):
            make_child(os.path.join(children, MC.child_name(fo)), seed=20 + fo)
        ev2 = os.path.join(td, 'ev2')
        out_f = os.path.join(ev2, 'selection.json')
        rc = quiet(SM.main, ['--runs', runs, '--folds', folds, '--children', children, '--out', out_f, '--allow-missing',
                             '--configs', os.path.join(td, 'nocfg')])
        rec = SM.read_record(out_f)
        check(rc == 0 and rec == MC.sha256_file(out_f) and 'recorded' in open(out_f + '.sha256').read(),
              'select (final): selection.json.sha256 records the file\'s sha256 and the UTC time')
        os.remove(out_f)
        try:
            quiet(SM.main, ['--runs', runs, '--folds', folds, '--children', children, '--out', out_f, '--allow-missing'])
            check(False, 'select refuses to rewrite the selection record')
        except SystemExit:
            check(not os.path.exists(out_f), 'select refuses when the selection record exists (written once)')
        # K1b failure: GB best above 2 x G best, and a non-finite GB run
        shutil.rmtree(os.path.join(runs, MC.run_name_main(0, 'GB', g['GB'][0], 0)))
        put('GB', g['GB'][0], 0.65)
        for i, cid in enumerate(g['GB'][1:]):
            d = os.path.join(runs, MC.run_name_main(0, 'GB', cid, 0))
            m = json.load(open(os.path.join(d, 'metrics.json')))
            m['selection_metric'] = 0.7 + i * 0.01
            json.dump(m, open(os.path.join(d, 'metrics.json'), 'w'))
        body, meta = SM.select(runs, children, [0], const={0: c})
        rule = SM.pilot_rule(body['folds'], meta)
        check(not rule['pass'] and rule['ratio'] > 2.0, 'select: K1b pilot rule stops GB at ratio %.2f > 2' % rule['ratio'])
    finally:
        shutil.rmtree(td)


def main():
    for t in (test_ledger, test_pending_snapshot, test_projection, test_selection):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(False, '%s raised %s: %s' % (t.__name__, type(e).__name__, e))
    print('\n'.join(RESULTS))
    ok = all(r.startswith('PASS') for r in RESULTS)
    print('test_project_matched overall %s (%d checks)' % ('PASS' if ok else 'FAIL', len(RESULTS)))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
