#!/usr/bin/env python3
"""Shared helpers of the three report generators (exp_lowdata, exp_physinputs, exp_transfer).

Number formatting, sacct parsing, the wording scan (nothing is written when it fails) and the "what the author knew"
blocks, all read from the raw result files named below; no result number is typed anywhere in the generators.
"""
import collections, json, math, os, re, sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, '..'))
for p in (HERE, os.path.join(PROJECT, 'camargo', 'scripts')):
    if p not in sys.path:
        sys.path.insert(0, p)
import evalcommon as EC  # noqa: E402

try:
    from evaluate_a10 import WORDING_PATTERNS  # the stricter scan named by the three PRE_SPEC notes
    WORDING_SOURCE = 'camargo/scripts/evaluate_a10.WORDING_PATTERNS'
except Exception as _e:  # pragma: no cover - evaluate_a10 pulls in the A10 evaluation stack
    WORDING_PATTERNS = tuple(EC.FORBIDDEN) + (r"pre-?specif", r"pre-?regist")
    WORDING_SOURCE = f'same tuple as evaluate_a10.WORDING_PATTERNS (import failed: {type(_e).__name__})'

A7_GATES = os.path.join(PROJECT, 'camargo_data', 'eval_a7', 'final', 'gates.json')
DIM_GATES = os.path.join(PROJECT, 'dimitrov', 'results', 'eval_files', 'gates_final.json')
DIM_SECONDARY = os.path.join(PROJECT, 'dimitrov', 'results', 'eval_files', 'secondary.json')
REGRESSION = os.path.join(PROJECT, 'exp_physinputs', 'results', 'eval_files', 'regression_test.txt')
LUMI_UTC_OFFSET_H = 2   # sacct prints LUMI local time (EET, UTC+2 on 2026-11-02); checked against the 00:05 UTC submission
SPLIT = {'val': 'validation', 'test_primary': 'ramps (test_primary)', 'test_secondary': 'stairs (test_secondary)'}
SPLIT_SHORT = {'val': 'val', 'test_primary': 'ramps', 'test_secondary': 'stairs'}
ARMDESC = {'A': 'physics-off MLP', 'B': 'hard-ID PINN (wrench network through the physics layer)',
           'D': 'MLP with tau0n and B(q) g as extra inputs', 'E': 'kernel ridge', 'G': 'TCN (201-frame window)',
           'A@B': "physics-off MLP at B's configuration", 'tau0n': 'physics-only reference (zero external foot load)',
           'trivial': 'training-mean reference'}
CAM_PRESPEC = os.path.join(PROJECT, 'camargo', 'PRE_SPEC.md')


def _a7_unblind():
    """First read of the A7 test splits, from the heading date and the 'started HH:MM:SS UTC' of item 5 of the A7 execution
    record, part 2 (camargo/PRE_SPEC.md); restated in Amendment A11 item 1."""
    try:
        text = open(CAM_PRESPEC).read()
        i = text.index('### A7 execution record, part 2')
        head = text[i:text.index('\n', i)]
        day = re.search(r'\((\d{4}-\d\d-\d\d),', head)
        m = re.search(r'started (\d\d:\d\d:\d\d) UTC', text[i:])
        when = f'{day.group(1)}T{m.group(1)}Z' if (day and m) else 'a time not parsed from the record'
    except (OSError, ValueError):
        when = 'a time not parsed (camargo/PRE_SPEC.md unreadable)'
    return (f'The Camargo A7 test splits were first read in the A7 final evaluation started {when} '
            f'(camargo/PRE_SPEC.md "A7 execution record, part 2", item 5; restated in Amendment A11 item 1)')


A7_UNBLIND = _a7_unblind()
DIM_UNBLIND_FILE = os.path.join(PROJECT, 'dimitrov', 'results', 'eval_files', 'unblind_time.txt')


class Refuse(Exception):
    pass


def f(x, n=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return 'n/a'
    if isinstance(x, bool):
        return 'yes' if x else 'no'
    if isinstance(x, int):
        return str(x)
    return f'{x:.{n}f}'


def _bound(v, n):
    """A CI bound; when it would print as 1.000... while differing from 1, add decimals until its side of 1 shows (max 6)."""
    s = f'{v:.{n}f}'
    k = n
    while v != 1 and float(s) == 1.0 and k < 6:
        k += 1
        s = f'{v:.{k}f}'
    return s


def ci(c, n=3):
    if not c or len(c) != 2 or any(v is None or (isinstance(v, float) and math.isnan(v)) for v in c):
        return 'n/a'
    return f'[{_bound(c[0], n)}, {_bound(c[1], n)}]'


CI_NOTE = ('Ratios and CI bounds are printed to 3 decimals; a bound that would round to 1.000 while differing from 1 is printed '
           'with as many decimals as needed to show its side of 1 (e.g. 0.9998 or 1.0002).')


def rci(d, n=3, key=None):
    if not d:
        return 'n/a'
    key = key or ('ratio' if 'ratio' in d else 'rmse' if 'rmse' in d else 'r2')
    if key not in d:
        return 'n/a'
    return f'{f(d[key], n)} {ci(d.get("ci95"), n)}'


def per_subject_values(r, key=None):
    if key == 'r2' and r.get('per_subject_r2'):
        return list(r['per_subject_r2'])
    if r.get('per_subject_ratio'):
        return list(r['per_subject_ratio'])
    if r.get('per_subject_rmse'):
        return list(r['per_subject_rmse'])
    if r.get('per_subject_mse1') and r.get('per_subject_mse2'):
        return [math.sqrt(a / b) if b else float('nan') for a, b in zip(r['per_subject_mse1'], r['per_subject_mse2'])]
    return []


def cell(r, n=3, key=None):
    """One statistic for a table cell: value [CI]; two-subject rule (ci_read False): value (two subjects: v1, v2)."""
    if not r or not isinstance(r, dict):
        return 'n/a'
    key = key or ('ratio' if 'ratio' in r else 'rmse' if 'rmse' in r else 'r2' if 'r2' in r else None)
    if key is None or key not in r:
        return r.get('note', 'n/a') if isinstance(r.get('note'), str) else 'n/a'
    if r.get('ci_read', True) is False:
        ps = per_subject_values(r, key)
        if ps:
            return f'{f(r[key], n)} (two subjects: {", ".join(f(v, n) for v in ps)}; no CI read)'
        return f'{f(r[key], n)} (two subjects; no CI read)'
    return f'{f(r[key], n)} {ci(r.get("ci95"), n)}'


def read_code(r):
    """Short reading code for a ratio dict: lower / higher / n.d. (CI covers 1) / not read / n/a."""
    if not r or 'ratio' not in r:
        return 'n/a'
    if r.get('ci_read', True) is False:
        return 'not read (two subjects)'
    if isinstance(r.get('gate'), str) and r['gate'] != 'read':
        return 'not read (gate)'
    pos = r.get('position') or EC.ci_position(r.get('ci95'))
    code = {'below': 'lower', 'above': 'higher', 'covers': 'n.d.'}.get(pos, pos or 'n/a')
    q = (r.get('draw_consistency') or {}).get('qualifier')
    return code + ('*' if q else '')


def J(p):
    with open(p) as fh:
        return json.load(fh)


def table(head, rows):
    out = ['| ' + ' | '.join(str(h) for h in head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def sacct(path):
    """Per job (array prefix): tasks, elapsed GPU-s, start/end (LUMI local), states, GPUs per task, array indices; the .batch
    step rows carry the only ConsumedEnergyRaw values (array rows leave that column empty)."""
    rows = [ln.rstrip('\n').split('|') for ln in open(path) if ln.strip()]
    head, body = rows[0], rows[1:]
    ix = {k: i for i, k in enumerate(head)}
    jobs = {}
    for r in body:
        jid = r[ix['JobID']]
        pre = jid.split('_')[0].split('.')[0]
        j = jobs.setdefault(pre, dict(n=0, gpu_s=0, start=None, end=None, states=set(), gpus=set(), tasks=[],
                                      n_batch=0, batch_s=0, energy_J=0, array_energy_filled=0, batch=[]))
        if '.' in jid:
            assert jid.endswith('.batch'), jid
            el, en = int(r[ix['ElapsedRaw']]), int(r[ix['ConsumedEnergyRaw']] or 0)
            j['n_batch'] += 1
            j['batch_s'] += el
            j['energy_J'] += en
            j['batch'].append((jid.split('.')[0], el, en))
            continue
        j['n'] += 1
        j['gpu_s'] += int(r[ix['ElapsedRaw']])
        j['array_energy_filled'] += bool(r[ix['ConsumedEnergyRaw']].strip())
        j['states'].add(r[ix['State']])
        m = re.search(r'gres/gpu:\w+=(\d+)', r[ix['AllocTRES']])
        j['gpus'].add(m.group(1) if m else '?')
        j['tasks'].append(jid.split('_')[1] if '_' in jid else '-')
        s, e = r[ix['Start']], r[ix['End']]
        j['start'] = s if j['start'] is None or s < j['start'] else j['start']
        j['end'] = e if j['end'] is None or e > j['end'] else j['end']
    return jobs


def to_utc(local, with_date=True):
    t = datetime.fromisoformat(local) - timedelta(hours=LUMI_UTC_OFFSET_H)
    return t.strftime('%Y-%m-%dT%H:%M:%SZ') if with_date else t.strftime('%H:%M:%SZ')


def task_range(tasks):
    try:
        ks = sorted(int(t) for t in tasks)
    except ValueError:
        return ', '.join(tasks)
    return f'{ks[0]}-{ks[-1]}' if len(ks) > 1 and ks == list(range(ks[0], ks[-1] + 1)) else ', '.join(str(k) for k in ks)


def jobs_table(jobs, roles=None):
    """Markdown table of the sacct jobs plus the totals dict (tasks, gpu_s, gcd_h, energy_J, kwh)."""
    roles = roles or {}
    rows, tot = [], dict(tasks=0, gpu_s=0, energy_J=0, batch_rows=0, states=set())
    for jid, j in sorted(jobs.items()):
        assert j['gpus'] <= {'1'}, (jid, j['gpus'])
        rows.append([jid, roles.get(jid, ''), task_range(j['tasks']), j['n'], j['gpu_s'], f(j['gpu_s'] / 3600, 3),
                     to_utc(j['start']), to_utc(j['end']), ', '.join(sorted(j['states'])), j['energy_J'], f(j['energy_J'] / 3.6e6, 4)])
        tot['tasks'] += j['n']; tot['gpu_s'] += j['gpu_s']; tot['energy_J'] += j['energy_J']; tot['batch_rows'] += j['n_batch']
        tot['states'] |= j['states']
    tot['gcd_h'] = tot['gpu_s'] / 3600
    tot['kwh'] = tot['energy_J'] / 3.6e6
    head = ['job', 'role', 'array tasks', 'tasks', 'GPU-s', 'GCD-h', 'start (UTC)', 'end (UTC)', 'state', 'energy (J, .batch rows)', 'kWh']
    return table(head, rows), tot


def read_stamp(path):
    try:
        return open(path).read().strip()
    except OSError:
        return None


def stamp_time(text):
    m = re.search(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', text or '')
    return m.group(0) if m else None


def prespec_events(path):
    """(timestamp, heading) of every heading of PRE_SPEC.md that carries an ISO timestamp, plus the first timestamp in the file."""
    text = open(path).read()
    ev = []
    for ln in text.split('\n'):
        if ln.startswith('#'):
            m = re.search(r'(\d{4}-\d\d-\d\dT[\d:]+Z)', ln)
            if m:
                ev.append((m.group(1), ln.lstrip('# ').strip()))
    first = re.search(r'\d{4}-\d\d-\d\dT[\d:]+Z', text)
    return (first.group(0) if first else None), ev


def scan(text):
    hits = []
    for pat in WORDING_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            a, b = max(0, m.start() - 40), min(len(text), m.end() + 40)
            hits.append((pat, text[a:b].replace('\n', ' ')))
    return hits


def write_checked(out, lines):
    text = re.sub(r'(\d{2}:\d{2}:\d{2}(?:\.\d+)?)\+00:00', r'\1Z', '\n'.join(lines))  # ISO offsets written by the evaluators -> Z
    hits = scan(text)
    if hits:
        msg = '\n'.join(f'  pattern {p!r}: ...{s}...' for p, s in hits[:40])
        raise Refuse(f'generated text violates the wording rules ({len(hits)} hits, {WORDING_SOURCE}); nothing was written:\n{msg}')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as fh:
        fh.write(text)
    print('wrote', out, len(text.split()), 'words;', len(WORDING_PATTERNS), 'wording patterns, 0 hits')


def kill_sentence(gdim):
    kc = gdim['kill_criteria']['krr_r2']
    r2 = kc['r2']
    return (f"Step-24 kill criterion (dimitrov/results/eval_files/gates_final.json): kernel ridge E centred validation R2 hip "
            f"{f(r2['hip_flexion_r'])}, knee {f(r2['knee_angle_r'])}, ankle {f(r2['ankle_angle_r'])} against the {f(kc['threshold'], 1)} "
            f"threshold on knee or ankle; underpowered = {f(kc['underpowered'])}, so the dataset is underpowered for the question.")


def dim_caveat_text(s, n_subjects=None):
    """Render-time rewrite of the Dimitrov caveat string stored by the evaluators: the stored strings name the ramps only, but the
    level trials (training split) and the ramp and stair trials (both test splits) are the two sessions; adds the participant count."""
    s = (s or '').strip()
    if not s:
        return 'Dimitrov 2023 caveat text missing from the evaluation file.'
    s = s.replace('level walking and ramps were recorded in different sessions (session confound, dimitrov/PRE_SPEC.md)',
                  'the level trials (the training split) were recorded in one session and the ramp and stair trials (both test splits) '
                  'in another, so the session confound applies to every Dimitrov test result (dimitrov/PRE_SPEC.md)')
    s = s.replace('level-ground and ramp trials come from different sessions (session confound)',
                  'level-ground trials (training) and ramp and stair trials (both test splits) come from different sessions (session confound)')
    if n_subjects is not None and 'healthy adults' not in s:
        s = s.replace('Dimitrov 2023:', f'Dimitrov 2023 ({n_subjects} healthy adults):', 1)
    if not s.endswith('.'):
        s += '.'
    return s


CAVEAT_JSON_NOTE = ('The caveat string stored in the evaluation json names the ramps as the other session; the report text above '
                    'widens it to both test splits (ramps and stairs), which is what dimitrov/PRE_SPEC.md records. The json is unchanged.')


def dim_caveat_lines(gdim, caveat_text, n_subjects=None):
    return [dim_caveat_text(caveat_text, n_subjects), kill_sentence(gdim)]


def gate_ratio(g, key):
    d = g.get(key) or (g.get('secondary') or {}).get(key) or {}
    return rci(d) if 'ratio' in d else 'n/a'


def other_ratio(g, arm, split):
    d = (g.get('others') or {}).get(f'{arm}_vs_G_{split}') or {}
    return rci(d) if 'ratio' in d else 'n/a'


def val_rmse(g, arm):
    m = (g.get('models') or {}).get(arm) or {}
    v = ((m.get('rmse') or {}).get('val') or {}).get('all')
    if v is None:
        v = ((g.get('best_data_only') or {}).get('val_pooled_rmse') or {}).get(arm)
    return f(v, 4)


def known_lines(ga7, gdim, sec=None, d_vs_g=False, c_vs_g=False, exclusions=False):
    """'What the author knew before this experiment' from the unblinded A7 and Step-24 gate files (1000 resamples) and, with sec,
    from dimitrov/results/eval_files/secondary.json S4."""
    L = [f"- Camargo 2021 (A7, {ga7.get('n_boot')} resamples): B/G ramps (K3) {gate_ratio(ga7, 'K3')}, stairs {gate_ratio(ga7, 'K3_test_secondary')}; "
         f"B/A@B ramps (K4) {gate_ratio(ga7, 'K4')}, stairs {gate_ratio(ga7, 'K4_test_secondary')}; seed-averaged validation pooled RMSE "
         f"B {val_rmse(ga7, 'B')} against G {val_rmse(ga7, 'G')} N m/kg.",
         f"- Dimitrov 2023 (Step 24, {gdim.get('n_boot')} resamples): B/G ramps (K3) {gate_ratio(gdim, 'K3')}, stairs {gate_ratio(gdim, 'K3_test_secondary')}; "
         f"B/A@B ramps (K4) {gate_ratio(gdim, 'K4')}, stairs {gate_ratio(gdim, 'K4_test_secondary')}."]
    if d_vs_g:
        L.append(f"- D/G (physics features as inputs against the TCN): A7 ramps {other_ratio(ga7, 'D', 'test_primary')}, A7 stairs "
                 f"{other_ratio(ga7, 'D', 'test_secondary')}; Dimitrov ramps {other_ratio(gdim, 'D', 'test_primary')}, Dimitrov stairs "
                 f"{other_ratio(gdim, 'D', 'test_secondary')}.")
    if c_vs_g:
        L.append(f"- C/G ramps: A7 {other_ratio(ga7, 'C', 'test_primary')}, Dimitrov {other_ratio(gdim, 'C', 'test_primary')} (C is in no contrast here).")
    if exclusions:
        cells = [('A7 ramps', ga7, 'test_primary'), ('A7 stairs', ga7, 'test_secondary'),
                 ('Dimitrov ramps', gdim, 'test_primary'), ('Dimitrov stairs', gdim, 'test_secondary')]

        def summary(arm):
            pos = {}
            for lab, g, sp in cells:
                d = (g.get('others') or {}).get(f'{arm}_vs_G_{sp}') or {}
                pos.setdefault(EC.ci_position(d.get('ci95')) if 'ratio' in d else 'n/a', []).append(lab)
            words = {'above': 'higher RMSE than G', 'below': 'lower RMSE than G', 'covers': 'no detectable difference from G'}
            if list(pos) == ['above']:
                return f'{arm} had higher RMSE than G on every test split'
            return f'{arm}/G: ' + '; '.join(f"{words.get(p, p)} on {', '.join(labs)}" for p, labs in pos.items())

        def values(arm):
            return ', '.join(f"{lab} {other_ratio(g, arm, sp)}" for lab, g, sp in cells)

        L.append(f"- Arms C, H and F are not in this experiment. {summary('H')} (H/G {values('H')}). {summary('C')} "
                 f"(C/G {values('C')}). {summary('F')} (F/G {values('F')}); F also takes about 15 CPU-minutes per run. "
                 f"The choice rests on these unblinded A7 and Step-24 results.")
    if sec is not None:
        s4 = sec['S4']['sizes']
        parts = []
        def s4cell(sp, d):
            if sp == 'val':   # two subjects: the stored interval is the range of the two subject values, no CI read
                lo, hi = d['ci95']
                return f"{f(d['ratio'])} (two subjects, range {f(lo)} to {f(hi)}; no CI read)"
            return rci(d)
        for sp in ('val', 'test_primary', 'test_secondary'):
            bv = (s4.get(sp) or {}).get('B_vs_comparator') or {}
            parts.append(SPLIT_SHORT[sp] + ' ' + ', '.join(f"{k}: {s4cell(sp, bv[k])}" for k in sorted(bv, key=lambda x: int(x))))
        L.append(f"- Dimitrov S4 (Step 24, {sec.get('n_boot')} resamples; dimitrov/results/eval_files/secondary.json) B/G at 1 / 2 / 4 / 8 "
                 f"training subjects: " + '; '.join(parts) + ". The validation split has two subjects (P03, P08): the stored interval is the "
                 f"range of the two subject values (that file holds no per-subject values) and is not read as a CI.")
    return L


def dimitrov_unblind():
    t = stamp_time(read_stamp(DIM_UNBLIND_FILE) or '')
    return t or 'stamp file missing'


def now_utc():
    return datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')


EXPLORATORY = ('This experiment is exploratory (camargo/PRE_SPEC.md Amendment A11 item 1; dimitrov/PRE_SPEC.md Amendment D5 item 1): '
               'it was designed after the Camargo A7 and Dimitrov Step-24 test splits had been read, so its primary cells are '
               'exploratory as well and nothing in it is confirmatory.')
POST_UNBLIND_RULE = ('After the unblinding stamp no evaluation code (evaluators, statistics, exp_common/evalcommon.py) is changed; '
                     'only report text and figure layout (titles, ticks, legends, captions, never plotted values) may change, and '
                     'any such change is recorded in LOG.md with the code hashes before and after.')
EARLY_STOP_LIMIT = ('Every network arm was early-stopped on the validation subjects of its own dataset, and the control '
                    'configurations were selected on them in A7 and Step 24; validation-split statistics are therefore optimistic '
                    'for those arms and are read descriptively.')


def two_subject_note(subjects):
    subjects = list(subjects)
    return (f"Two-subject splits ({', '.join(subjects)}): the interval printed is the range of the two per-subject values, "
            f"the per-subject values are printed in that subject order, and no CI reading is made from them. A pooled ratio of two "
            f"subjects can lie outside the two per-subject ratios (it is a ratio of pooled sums of squares, not a mean of ratios).")


def coarse_bootstrap_sentence(subjects):
    subjects = list(subjects)
    n = len(subjects)
    return (f"{n}-subject split ({', '.join(subjects)}): the subject bootstrap has at most {math.comb(2 * n - 1, n)} distinct "
            f"resamples, so its percentile interval is coarse and every reading on it is descriptive.")


def participants_sentence(name, n_subjects, val_subjects, train_conditions, test_conditions):
    """'<name>: N healthy adults; N-k training subjects ..., k validation subjects (ids), test on ... of all N.'"""
    val_subjects = list(val_subjects)
    k = len(val_subjects)
    return (f"{name}: {n_subjects} healthy adults; training on the {train_conditions} of {n_subjects - k} subjects, "
            f"{k} validation subjects ({', '.join(val_subjects)}) held out of every training set, test on the {test_conditions} "
            f"of all {n_subjects} subjects.")


def freeze_sentence(exp_dir):
    """Code freeze from <exp_dir>/results/eval_files/code_sha256.txt: file count, names and the file's mtime (UTC)."""
    p = os.path.join(PROJECT, exp_dir, 'results', 'eval_files', 'code_sha256.txt')
    try:
        lines = [ln.split() for ln in open(p) if ln.strip()]
        when = datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except OSError:
        return f'code_sha256.txt missing from {exp_dir}/results/eval_files.'
    names = ', '.join(ln[1] for ln in lines)
    return (f"Code freeze: sha256 of {len(lines)} files written to `{exp_dir}/results/eval_files/code_sha256.txt` at {when} "
            f"({names}).")


def job_log_completion(paths):
    """Counts from the LUMI job logs (read as text): run starts/ends and return codes ([run_config] lines), xargs/job status
    lines, hosts per run start and per array task (the 'start ... host' header line), and lines with Traceback / time limit /
    out of memory / NaN."""
    c = dict(files=0, starts=0, ends=0, rc=collections.Counter(), status=collections.Counter(), hosts=collections.Counter(),
             task_hosts=collections.Counter(), traceback=0, timelimit=0, oom=0, nan=0, finished=[])
    for p in paths:
        c['files'] += 1
        for ln in open(p, errors='replace'):
            m = re.match(r'start \S+ host (\S+) job \d+', ln)
            if m:
                c['task_hosts'][m.group(1)] += 1
            if '[run_config]' in ln:
                m = re.search(r' start (\S+) \((\S+)\) on (\S+)', ln)
                if m:
                    c['starts'] += 1
                    c['hosts'][m.group(3)] += 1
                m = re.search(r' end (\S+) rc (\d+) after', ln)
                if m:
                    c['ends'] += 1
                    c['rc'][int(m.group(2))] += 1
            m = re.search(r'xargs status (\d+)', ln) or re.search(r'^end \S+ status (\d+) after', ln)
            if m:
                c['status'][int(m.group(1))] += 1
            m = re.search(r"finished: (\{[^}]*\})", ln)
            if m:
                c['finished'].append(m.group(1))
            if 'Traceback' in ln:
                c['traceback'] += 1
            if 'TIME LIMIT' in ln.upper():
                c['timelimit'] += 1
            if 'out of memory' in ln.lower():
                c['oom'] += 1
            if re.search(r'\bnan\b', ln, flags=re.IGNORECASE):
                c['nan'] += 1
    return c


def energy_note(jobs, hosts=None):
    """ConsumedEnergyRaw is node-level: the kWh figures are upper bounds; implied mean power per .batch row (energy / elapsed)."""
    powers = [en / el for j in jobs.values() for _, el, en in j['batch'] if el > 0 and en > 0]
    shared = ''
    if hosts:
        multi = {h: n for h, n in hosts.items() if n > 1}
        if multi:
            shared = (' The job logs place ' + ', '.join(f'{n} array tasks on {h}' for h, n in sorted(multi.items())) +
                      ', so each of those rows counts the whole shared node.')
    if powers and min(powers) == max(powers):
        pw = f' Implied mean power (energy / elapsed of the .batch row): {f(powers[0], 0)} W.'
    else:
        pw = f' Implied mean power per task (energy / elapsed of each .batch row): {f(min(powers), 0)} to {f(max(powers), 0)} W.' if powers else ''
    return ('Energy: ConsumedEnergyRaw is read from the .batch step rows and is a node-level counter, so a task that shared its node '
            'with other work is charged for the whole node; the kWh figures are therefore upper bounds on this experiment\'s own '
            'consumption.' + shared + pw)
