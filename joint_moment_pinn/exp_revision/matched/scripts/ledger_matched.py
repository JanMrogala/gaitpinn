#!/usr/bin/env python3
"""ledger_matched.py - GCD-h ledger (spent and committed) of the matched experiment (PRE_SPEC.md sections 11.3, 11.4
"Committed", 13 step 3 "Pending-row snapshot", 16.10).

CLI
  ledger_matched.py SACCT.txt --jobs results/eval_files/jobs.txt --out results/eval_files/ledger.json [--overwrite]
      [--pending-check JOBID [--expect-committed-gcdh 0.5] --pending-check-out results/eval_files/sacct_pending_check.txt]

SACCT.txt holds the output of (any column order; ConsumedEnergyRaw optional, energy is null without it)
    sacct -j <ids> -P --format=JobID,JobName,State,Timelimit,ElapsedRaw,ReqTRES,AllocTRES[,ConsumedEnergyRaw]
with or without -X (without -X the '.batch' step rows carry the node energy).  The file may contain other lines
before the sacct block (a UTC time line, the output of squeue --me, as in the 13 step 3 snapshot): the block
starts at the first line that begins with 'JobID|' and ends at the first following line without '|'.

jobs.txt: one job id per line, '#' comments (gcdh.read_jobs).  A comment of the form '# stage=<stage> ...' (written
by the operator from the submit.txt line comment) attributes the job's array tasks to configs_matched/<stage>;
project_matched.py uses it to know which chunks were submitted.

Spent (16.10).  gcdh.ledger_from_rows (exp_pde_pinn/scripts/gcdh.py, imported unchanged) on every row that is not
PENDING and whose AllocTRES names a GPU count: GCD-h = sum of ElapsedRaw x GPUs / 3600 over the job and array-task
rows.  A PENDING row is never passed to it (it stops on an AllocTRES without a GPU count).  A non-pending row whose
AllocTRES names no GPU and whose ElapsedRaw is 0 (e.g. cancelled while pending) never started: it is listed under
never_started and costs nothing; such a row with ElapsedRaw > 0 is an error.  The 'Timelimit' column is withheld
from gcdh so that its own committed value (cap 12, other states) is not computed; cap_gcd_h = 120 and cap_reached
are recomputed here.

Committed (11.4).  Computed here (not by gcdh): a PENDING (or REQUEUED, REQUEUE_HOLD, REQUEUE_FED) row counts once per
listed task - an array row 'J_[a-b,c,...]' (optionally '%n') is expanded - x its Timelimit x the GPUs of ReqTRES
(gres/gpu[:type]=N; 1 if ReqTRES names none or is absent); a RUNNING (or SUSPENDED, COMPLETING, CONFIGURING,
RESIZING, STAGE_OUT) row counts (Timelimit - ElapsedRaw, at least 0) x GPUs (AllocTRES, else ReqTRES).  An
UNLIMITED/empty Timelimit counts as the partition limit (72 h).  Step rows ('J_i.batch') never count.

--pending-check JOBID (13 step 3): checks on the snapshot taken while that job is PENDING that (i) its row parses and
is PENDING, (ii) no PENDING row reached gcdh.ledger_from_rows and the spent GCD-h of that job is 0, (iii) its
committed GCD-h equals n_tasks x Timelimit x the GPUs of ReqTRES (and --expect-committed-gcdh, if given, within
1e-9).  Writes PASS/FAIL lines and the parsed fields to --pending-check-out.  Exit 1 if a check fails.

ledger.json: the gcdh.ledger_from_rows keys (gcd_h, gpu_s, energy_J, kwh, n_tasks, jobs, job_ids_without_sacct_rows,
ignored_sacct_rows, note) with cap_gcd_h 120 and cap_reached recomputed, plus committed_gcd_h, committed_s,
committed_rows, tasks_seen [{job, task, state, stage, elapsed_s, gpus, timelimit_s, row}], never_started,
job_annotations, foreign_job_names, energy_available, sacct_preamble, sacct_file, sacct_sha256, jobs_file,
created_utc.  Numbers in it are costs only; no run metric is read.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import datetime  # noqa: E402
import re  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import gcdh  # noqa: E402  (exp_pde_pinn/scripts/gcdh.py locally; only read_jobs, parse_sacct, ledger_from_rows,
#                           parse_timelimit are used)

CAP_GCDH = MC.CAP_GCDH
PARTITION_LIMIT_S = 72 * 3600
PENDING_STATES = ('PENDING', 'REQUEUED', 'REQUEUE_HOLD', 'REQUEUE_FED')
RUNNING_STATES = ('RUNNING', 'SUSPENDED', 'COMPLETING', 'CONFIGURING', 'RESIZING', 'STAGE_OUT')
GPU_RE = re.compile(r'gres/gpu(?::[A-Za-z0-9_]+)?=(\d+)')
ARRAY_RE = re.compile(r'^(?P<job>\d+)_\[(?P<body>[0-9,\-]+)(?:%\d+)?\]$')
TASK_RE = re.compile(r'^(?P<job>\d+)(?:_(?P<task>\d+))?$')
STAGE_RE = re.compile(r'\bstage=([A-Za-z0-9_]+)')
NEED_COLS = ('JobID', 'State', 'Timelimit', 'ElapsedRaw', 'AllocTRES')


def extract_sacct_block(text):
    """(preamble lines, sacct text) of a snapshot file: the block from the 'JobID|' header line to the first
    following line without '|'."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith('JobID|'):
            start = i
            break
    if start is None:
        raise ValueError('no sacct -P header line starting with "JobID|" found')
    block = [lines[start]]
    for ln in lines[start + 1:]:
        if not ln.strip():
            continue
        if '|' not in ln:
            break
        block.append(ln)
    return [ln for ln in lines[:start] if ln.strip()], '\n'.join(block) + '\n'


def parse_rows(sacct_text):
    """Rows as dicts via gcdh.parse_sacct; a missing ConsumedEnergyRaw column is added empty (gcdh requires it).
    Returns (rows, energy_available)."""
    lines = [ln for ln in sacct_text.splitlines() if ln.strip()]
    head = [h.strip() for h in lines[0].split('|')]
    missing = [c for c in NEED_COLS if c not in head]
    if missing:
        raise ValueError('sacct header lacks %s (use -P --format=JobID,JobName,State,Timelimit,ElapsedRaw,ReqTRES,'
                         'AllocTRES)' % missing)
    energy = 'ConsumedEnergyRaw' in head
    if not energy:
        lines = [lines[0] + '|ConsumedEnergyRaw'] + [ln + '|' for ln in lines[1:]]
    try:
        rows = gcdh.parse_sacct('\n'.join(lines) + '\n')
    except SystemExit as e:              # gcdh reports parse errors with SystemExit
        raise ValueError(str(e))
    return rows, energy


def expand_jobid(jid):
    """'123_[0-2,5%2]' -> ('123', [0, 1, 2, 5]); '123_4' -> ('123', [4]); '123' -> ('123', [None])."""
    m = ARRAY_RE.match(jid)
    if m:
        tasks = []
        for tok in m.group('body').split(','):
            if not tok:
                continue
            if '-' in tok:
                a, b = tok.split('-', 1)
                tasks.extend(range(int(a), int(b) + 1))
            else:
                tasks.append(int(tok))
        return m.group('job'), sorted(set(tasks))
    m = TASK_RE.match(jid)
    if m:
        return m.group('job'), [int(m.group('task')) if m.group('task') is not None else None]
    raise ValueError('cannot parse JobID %r' % jid)


def gpus_of(tres):
    m = GPU_RE.search(tres or '')
    return int(m.group(1)) if m else None


def state_of(row):
    return (row.get('State') or '').split()[0].upper() if (row.get('State') or '').strip() else ''


def timelimit_s(row):
    lim = gcdh.parse_timelimit(row.get('Timelimit', ''))
    return PARTITION_LIMIT_S if lim is None else int(lim)


def read_annotations(path):
    """{job id: comment text} of jobs.txt lines that carry a '#' comment after a job id."""
    out = {}
    with open(path) as f:
        for ln in f:
            if '#' not in ln:
                continue
            ids, com = ln.split('#', 1)
            for tok in ids.replace(',', ' ').split():
                tok = tok.split('_')[0].split('.')[0]
                if tok.isdigit():
                    out[tok] = com.strip()
    return out


def build_ledger(rows, job_ids, annotations=None, energy_available=True):
    """The ledger dict (see the module docstring) from parsed rows and the job ids of jobs.txt."""
    annotations = annotations or {}
    wanted = set(job_ids)
    to_gcdh, tasks_seen, committed_rows, never_started, foreign, pending_jobs = [], [], [], [], [], set()
    committed_s = 0
    for r in rows:
        jid = r['JobID']
        job = jid.split('_')[0].split('.')[0]
        if job not in wanted:
            continue                                   # reported by gcdh as ignored (passed below)
        if '.' in jid:
            continue                                   # step rows: handled after the parent rows are classified
        st = state_of(r)
        name = r.get('JobName')
        if name is not None and name not in (MC.JOB_NAME, ''):
            foreign.append({'row': jid, 'JobName': name})
        _, tasks = expand_jobid(jid)
        el = int(r.get('ElapsedRaw') or 0)
        lim = timelimit_s(r)
        stage = None
        sm = STAGE_RE.search(annotations.get(job, ''))
        if sm:
            stage = sm.group(1)
        if st in PENDING_STATES:
            g = gpus_of(r.get('ReqTRES')) or 1
            c = len(tasks) * lim * g
            committed_s += c
            pending_jobs.add(job)
            committed_rows.append({'row': jid, 'state': st, 'n_tasks': len(tasks), 'timelimit_s': lim,
                                   'elapsed_s': el, 'gpus': g, 'gpu_source': 'ReqTRES' if gpus_of(r.get('ReqTRES'))
                                   else 'default 1', 'committed_s': c})
            for t in tasks:
                tasks_seen.append({'job': job, 'task': t, 'state': st, 'stage': stage, 'elapsed_s': 0, 'gpus': g,
                                   'timelimit_s': lim, 'row': jid})
            # a requeued task that ran before keeps its earlier elapsed time as spent (never a PENDING row)
            if st != 'PENDING' and el > 0 and gpus_of(r.get('AllocTRES')) and len(tasks) == 1:
                to_gcdh.append({k: v for k, v in r.items() if k != 'Timelimit'})
            continue
        g_alloc = gpus_of(r.get('AllocTRES'))
        if g_alloc is None:
            if el > 0:
                raise ValueError('%s: state %s, ElapsedRaw %d, but AllocTRES %r names no GPU count'
                                 % (jid, st, el, r.get('AllocTRES')))
            never_started.append({'row': jid, 'state': st, 'n_tasks': len(tasks)})
            for t in tasks:
                tasks_seen.append({'job': job, 'task': t, 'state': st, 'stage': stage, 'elapsed_s': 0, 'gpus': 0,
                                   'timelimit_s': lim, 'row': jid})
            continue
        if len(tasks) != 1:
            raise ValueError('%s: an array range row in state %s with an allocation' % (jid, st))
        to_gcdh.append({k: v for k, v in r.items() if k != 'Timelimit'})
        if st in RUNNING_STATES:
            c = max(0, lim - el) * g_alloc
            committed_s += c
            committed_rows.append({'row': jid, 'state': st, 'n_tasks': 1, 'timelimit_s': lim, 'elapsed_s': el,
                                   'gpus': g_alloc, 'gpu_source': 'AllocTRES', 'committed_s': c})
        tasks_seen.append({'job': job, 'task': tasks[0], 'state': st, 'stage': stage, 'elapsed_s': el,
                           'gpus': g_alloc, 'timelimit_s': lim, 'row': jid})
    started = {x['JobID'] for x in to_gcdh}
    for r in rows:                                     # step rows of started tasks (energy from '.batch')
        jid = r['JobID']
        if '.' in jid and jid.split('.')[0] in started:
            to_gcdh.append({k: v for k, v in r.items() if k != 'Timelimit'})
    others = [{k: v for k, v in r.items() if k != 'Timelimit'} for r in rows
              if r['JobID'].split('_')[0].split('.')[0] not in wanted]
    for r in to_gcdh:
        if state_of(r) in PENDING_STATES:
            raise AssertionError('internal: a PENDING row reached gcdh.ledger_from_rows')
    led = gcdh.ledger_from_rows(to_gcdh + others, list(job_ids))
    led['cap_gcd_h'] = CAP_GCDH
    led['cap_reached'] = led['gcd_h'] >= CAP_GCDH
    led['committed_s'] = committed_s
    led['committed_gcd_h'] = committed_s / 3600.0
    led['committed_note'] = ('PENDING rows: n_tasks x Timelimit x GPUs(ReqTRES); RUNNING rows: (Timelimit - '
                             'ElapsedRaw) x GPUs; computed by ledger_matched.py (16.10)')
    led['committed_rows'] = committed_rows
    led['tasks_seen'] = tasks_seen
    led['never_started'] = never_started
    led['pending_job_ids'] = sorted(pending_jobs)
    led['job_ids_without_sacct_rows'] = [j for j in led['job_ids_without_sacct_rows']
                                         if j not in pending_jobs and not any(x['job'] == j for x in tasks_seen)]
    led['job_annotations'] = {j: annotations[j] for j in job_ids if j in annotations}
    led['foreign_job_names'] = foreign
    led['energy_available'] = bool(energy_available)
    if not energy_available:
        led['energy_J'] = None
        led['kwh'] = None
    return led


def pending_check(led, rows, job):
    """13 step 3 checks for job `job`: [(name, ok, detail)] and the parsed fields."""
    out = []
    mine = [r for r in rows if r['JobID'].split('_')[0].split('.')[0] == job and '.' not in r['JobID']]
    pend = [r for r in mine if state_of(r) == 'PENDING']
    fields = [{'JobID': r['JobID'], 'JobName': r.get('JobName'), 'State': r.get('State'),
               'Timelimit': r.get('Timelimit'), 'ElapsedRaw': r.get('ElapsedRaw'), 'ReqTRES': r.get('ReqTRES'),
               'AllocTRES': r.get('AllocTRES'), 'n_tasks': len(expand_jobid(r['JobID'])[1])} for r in mine]
    out.append(('(i) the job\'s row parses and is PENDING', bool(pend), '%d row(s), %d PENDING' % (len(mine), len(pend))))
    spent_job = led['jobs'].get(job, {}).get('gcd_h', 0.0)
    out.append(('(ii) no PENDING row passed to gcdh.ledger_from_rows; spent of the job 0',
                job not in led['jobs'] or spent_job == 0.0,
                'job %s in the gcdh ledger: %s' % (job, 'yes' if job in led['jobs'] else 'no')))
    want = sum(len(expand_jobid(r['JobID'])[1]) * timelimit_s(r) * (gpus_of(r.get('ReqTRES')) or 1) for r in pend)
    got = sum(c['committed_s'] for c in led['committed_rows'] if c['row'].split('_')[0] == job)
    out.append(('(iii) committed = n_tasks x Timelimit x GPUs(ReqTRES)', bool(pend) and got == want,
                'committed %.6g GCD-h, expected %.6g GCD-h' % (got / 3600.0, want / 3600.0)))
    return out, fields, got / 3600.0


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main(argv=None):
    ev = os.path.join(MC.BASE, 'results', 'eval_files')
    ap = argparse.ArgumentParser(description='Spent and committed GCD-h of the matched experiment (PRE_SPEC 16.10).')
    ap.add_argument('sacct', help='file with sacct -P output (other lines before the block are allowed)')
    ap.add_argument('--jobs', default=os.path.join(ev, 'jobs.txt'))
    ap.add_argument('--out', default=os.path.join(ev, 'ledger.json'))
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--pending-check', default=None, metavar='JOBID', help='13 step 3 snapshot check of this job')
    ap.add_argument('--expect-committed-gcdh', type=float, default=None)
    ap.add_argument('--pending-check-out', default=os.path.join(ev, 'sacct_pending_check.txt'))
    a = ap.parse_args(argv)

    with open(a.sacct) as f:
        text = f.read()
    try:
        pre, block = extract_sacct_block(text)
        rows, energy = parse_rows(block)
        ids = gcdh.read_jobs(a.jobs)
        if not ids:
            raise ValueError('%s lists no job id' % a.jobs)
        led = build_ledger(rows, ids, read_annotations(a.jobs), energy)
    except ValueError as e:
        if a.pending_check:
            MC.write_text_atomic(a.pending_check_out, 'FAIL parse: %s\nchecked_utc %s\n' % (e, now_utc()),
                                 overwrite=a.overwrite)
        raise SystemExit('ledger_matched: %s' % e)
    led.update(created_utc=now_utc(), sacct_file=os.path.abspath(a.sacct), sacct_sha256=MC.sha256_file(a.sacct),
               jobs_file=os.path.abspath(a.jobs), sacct_preamble=pre)
    status = 0
    if a.pending_check and os.path.exists(a.pending_check_out) and not a.overwrite:
        raise SystemExit('ledger_matched: %s exists (use --overwrite)' % a.pending_check_out)
    if a.pending_check:
        checks, fields, got = pending_check(led, rows, str(a.pending_check))
        if a.expect_committed_gcdh is not None:
            checks.append(('(iii) committed equals the expected value', abs(got - a.expect_committed_gcdh) < 1e-9,
                           'expected %.6g GCD-h' % a.expect_committed_gcdh))
        lines = ['%s %s: %s' % ('PASS' if ok else 'FAIL', n, d) for n, ok, d in checks]
        lines += ['parsed %s' % ', '.join('%s=%s' % kv for kv in sorted(fd.items())) for fd in fields]
        lines += ['sacct_file %s sha256 %s' % (os.path.abspath(a.sacct), led['sacct_sha256']),
                  'checked_utc %s' % led['created_utc'],
                  'overall %s' % ('PASS' if all(ok for _, ok, _ in checks) else 'FAIL')]
        MC.write_text_atomic(a.pending_check_out, '\n'.join(lines) + '\n', overwrite=a.overwrite)
        print('\n'.join(lines))
        status = 0 if all(ok for _, ok, _ in checks) else 1
    try:
        MC.write_json_atomic(a.out, led, overwrite=a.overwrite)
    except FileExistsError as e:
        raise SystemExit('ledger_matched: %s' % e)
    print('ledger: %d jobs, %d task rows, spent %.3f GCD-h, committed %.3f GCD-h%s; cap %.0f%s'
          % (len(led['jobs']), led['n_tasks'], led['gcd_h'], led['committed_gcd_h'],
             '' if led['kwh'] is None else ', %.4f kWh' % led['kwh'], CAP_GCDH,
             ' REACHED' if led['cap_reached'] else ''))
    if led['pending_job_ids']:
        print('   pending jobs: %s' % ', '.join(led['pending_job_ids']))
    if led['job_ids_without_sacct_rows']:
        print('   no sacct rows for job ids: %s' % ', '.join(led['job_ids_without_sacct_rows']))
    if led['foreign_job_names']:
        print('   rows with a job name other than %s: %d' % (MC.JOB_NAME, len(led['foreign_job_names'])))
    print('wrote %s' % a.out)
    return status


if __name__ == '__main__':
    sys.exit(main())
