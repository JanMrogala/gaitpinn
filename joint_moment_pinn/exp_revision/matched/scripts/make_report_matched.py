#!/usr/bin/env python3
"""make_report_matched.py - REPORT_matched.md and tables T1-T9 (CSV + Markdown) of the matched physics-layer experiment
(PRE_SPEC.md sections 9.2-9.4 wording, 10, 14, 15, 16.12).

Every number comes from eval_matched.json (evaluate_matched.py) and figures.json (plots_matched.py); nothing is typed.  The
reading words are those evaluate_matched.py wrote by the fixed rules of 9.3/9.4; this script only arranges them.  Before
anything is written the whole text (report and every table) is scanned:
  - reportcommon.WORDING_PATTERNS (via reportcommon.scan; "pre-spec" is the only allowed form of the label),
  - "equivalent"/"same" applied to results and causal verbs (9.3 "Forbidden wording"),
  - "only", "appears with ... only", "does not help the TCN/MLP" in the 9.4 statements unless the interaction's 95 % CI
    excludes 1 (and then the sentence must say exploratory),
  - "fail" in the section 10 text unless S1 or S2 reads "higher".
A hit refuses the whole output (nothing written).

  python3 -I -B scripts/make_report_matched.py --eval results/eval_files/eval_matched.json --figures results/figures \
      --out results/REPORT_matched.md [--overwrite]

Revision after the independent check (wf_0cd8cf66-c69, 24 findings; PRE_SPEC.md 13 step 7: only report text and figure
layout may change after unblinding).  Besides eval_matched.json and figures.json the generator now also READS, as untrusted
data (json.load, np.load(allow_pickle=False)), the records next to the evaluator output and the frozen texts it quotes:
  results/eval_files/unblind_record.json (+ .sha256), first_test_read_utc.txt   (blinding record, operational notes, K5/K5b
                                                                                 seed-0 counts, amendments, freeze-2 hashes)
  PRE_SPEC.md section 14                                                         (X1-X14, quoted in full)
  exp_revision/failure/results/FAILURE_ANALYSIS.md                               (A13 values beside DC5, quoted)
  runs/k1a/*/metrics.json                                                        (which T8 rows hold a K1a benchmark run)
  data/phases.npz, data/dataset_a7, data/folds, camargo_data/balance_a10/flags.npz (descriptive count of the odd-run middle
                                                                                 rows, via the frozen w0_phases functions)
No statistic, CI, reading or evaluator output is recomputed or changed.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import reportcommon as RC  # noqa: E402  (exp_common, imported unchanged)

EXTRA_FORBIDDEN = (r'\bthe same (?:RMSE|error|accuracy|performance)\b', r'\bequally (?:accurate|good|well)\b',
                   r'\bcaus(?:e|es|ed|ing|al(?:ly)?)\b', r'\bis due to the physics\b', r'\bthanks to\b')
ONLY_WORDS = (r'\bonly\b', r'appears with .* only', r'does not help the (?:TCN|MLP)')
FAIL_WORD = r'\bfail(?:s|ed|ing)?\b'   # the verb; the A13 title 'failure analysis' is a name
FAMS = ('P', 'S-stairs', 'S-info', 'S-shift')
# plain names for the report (tables-4); the two seed-0 comparison arms as in the F5 legend.  Local to the report;
# matched_common.PLAIN_NAMES is frozen and unchanged.
PLAIN = dict(MC.PLAIN_NAMES)
PLAIN.update({'A@B': "MLP at the physics-layer MLP's settings", 'G@GB': "TCN at the physics-layer TCN's settings"})
CHECK_ID = 'wf_0cd8cf66-c69'
CHECK_N = 24
CONDITIONS = ('ID', 'ramp ascent', 'ramp descent', 'stair ascent', 'stair descent')
PHASE_ORDER = ('SW', 'DS1', 'SS1', 'SS2', 'DS2', 'NSS', 'MULTI', 'INC')


class Refuse(Exception):
    pass


# --------------------------------------------------------------------------------------------- auxiliary records
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _read_text(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def _despec(s):
    """The report's only allowed form of the label (reportcommon wording scan): 'pre-specification' -> 'pre-spec'."""
    return re.sub(r'(?i)\bpre-?specifi(?:cation|ed)\b', 'pre-spec', s)


def prespec_section14(path):
    """The X1-X14 bullets of PRE_SPEC.md section 14, verbatim (continuation lines joined)."""
    txt = _read_text(path)
    m = re.search(r'^## 14\. .*?$(.*?)^## 15\. ', txt, flags=re.M | re.S)
    if not m:
        raise Refuse('PRE_SPEC.md: section 14 not found')
    out = []
    for ln in m.group(1).splitlines():
        if ln.startswith('- '):
            out.append(ln[2:].strip())
        elif ln.startswith('  ') and out:
            out[-1] += ' ' + ln.strip()
    ids = [re.match(r'\*\*(X\d+)', b).group(1) if re.match(r'\*\*(X\d+)', b) else None for b in out]
    if ids != ['X%d' % i for i in range(1, 15)]:
        raise Refuse('PRE_SPEC.md section 14: expected X1-X14, got %s' % ids)
    return list(zip(ids, out))


def a13_values(path):
    """Values quoted verbatim from A13 FAILURE_ANALYSIS.md for DC5: the 'B minus' excess table rows of the stair
    conditions and its definition sentence, and the early-stance Mz attribution shares with their definition."""
    txt = _read_text(path)
    lines = txt.splitlines()
    out = dict(path=path)
    dm = re.search(r'Where B\'s squared error differs from G\'s and A@B\'s \(([^)]*)\)', txt)
    if not dm:
        raise Refuse('FAILURE_ANALYSIS.md: definition of the B-minus table not found')
    out['excess_def'] = dm.group(1)
    head = next((ln for ln in lines if ln.startswith('| condition | B minus |')), None)
    if head is None:
        raise Refuse('FAILURE_ANALYSIS.md: B-minus table header not found')
    hcols = [c.strip() for c in head.strip('|').split('|')]
    rows = {}
    for ln in lines:
        mm = re.match(r'\| (stair ascent|stair descent|stairs) \| (G|A@B) \| ', ln)
        if mm:
            cells = [c.strip() for c in ln.strip('|').split('|')]
            rows['%s|%s' % (mm.group(1), mm.group(2))] = dict(zip(hcols, cells))
    need = ['%s|%s' % (c, y) for c in ('stair ascent', 'stair descent') for y in ('G', 'A@B')]
    if any(k not in rows for k in need):
        raise Refuse('FAILURE_ANALYSIS.md: B-minus rows missing (%s)' % [k for k in need if k not in rows])
    out['excess'] = rows
    sm = re.search(r'the share of component j is ([^.]*?)\. ', txt)
    if not sm:
        raise Refuse('FAILURE_ANALYSIS.md: attribution share definition not found')
    out['share_def'] = sm.group(1)
    ahead = next((ln for ln in lines if ln.startswith('| condition | phase | Fx | Fy | Fz | Mx | My | Mz |')), None)
    if ahead is None:
        raise Refuse('FAILURE_ANALYSIS.md: attribution share table not found')
    acols = [c.strip() for c in ahead.strip('|').split('|')]
    mz = {}
    start = lines.index(ahead)
    for ln in lines[start + 2:]:
        if not ln.startswith('|'):
            break
        cells = dict(zip(acols, [c.strip() for c in ln.strip('|').split('|')]))
        if cells.get('condition') in ('stair ascent', 'stair descent') and cells.get('phase') == 'stance, early third':
            mz[cells['condition']] = cells['Mz']
    if set(mz) != {'stair ascent', 'stair descent'}:
        raise Refuse('FAILURE_ANALYSIS.md: early-stance Mz shares not found')
    out['mz'] = mz
    return out


def k1a_runs(base):
    """Arm, max_checks and stop reason of each K1a benchmark run (runs/k1a/*/metrics.json, untrusted data)."""
    out = []
    for p in sorted(glob.glob(os.path.join(base, 'runs', 'k1a', '*', 'metrics.json'))):
        with open(p) as fh:
            m = json.load(fh)
        out.append(dict(arm=str(m.get('arm')), max_checks=m.get('max_checks'), checks_run=m.get('checks_run'),
                        stop_reason=m.get('stop_reason'), seed=m.get('seed')))
    return out


def odd_run_rows(base):
    """Descriptive count (wrench-1): evaluated test rows that are the middle row of an odd-length air_l run.  The frozen
    phase builder (w0_phases.phase_arrays, run positions i < L/2 -> SS1) puts that row in SS1; implementation note 12 says
    SS2.  Computed with the frozen w0_phases functions from dataset_a7 frames, flags.npz air_l and the base children, and
    checked against data/phases.npz on every test row.  Returns a dict, or a string saying why it is not available."""
    try:
        import numpy as np
        import w0_phases as W0
    except Exception as e:      # pragma: no cover
        return 'not computed (%s)' % e
    ds = os.path.join(base, 'data', 'dataset_a7')
    flags = os.path.join(MC.PROJECT, 'camargo_data', 'balance_a10', 'flags.npz')
    php = os.path.join(base, 'data', 'phases.npz')
    for p in (ds, flags, php, os.path.join(base, 'data', 'folds')):
        if not os.path.exists(p):
            return 'not computed (%s missing)' % p
    with np.load(php, allow_pickle=False) as z:
        ph = np.asarray(z['phase'])
    with open(os.path.join(ds, 'meta.json')) as fh:
        meta = json.load(fh)
    with np.load(os.path.join(ds, 'frames.npz'), allow_pickle=False) as z:
        fr = {k: np.asarray(z[k]) for k in ('stance', 'trial_id', 'label_id')}
    with np.load(flags, allow_pickle=False) as z:
        air = np.asarray(z['air_l']).astype(bool)
    full = W0.phase_arrays(fr['stance'].astype(bool), fr['trial_id'].astype(np.int64), air)[0]
    cond = W0.test_conditions(os.path.join(base, 'data', 'folds'), fr, list(meta['labels']))[0]
    ev = cond >= 0
    mism = int(np.sum(full[ev] != ph[ev]))
    ss = np.flatnonzero((full == W0.PHASES['SS1']) | (full == W0.PHASES['SS2']))
    brk = np.flatnonzero(np.diff(ss) != 1) + 1
    first, last = ss[np.r_[0, brk]], ss[np.r_[brk, ss.size] - 1]
    L = last - first + 1
    odd = L % 2 == 1
    mid = first[odd] + (L[odd] - 1) // 2
    out = dict(mismatch_vs_phases_npz=mism, n_runs=int(first.size), n_odd_runs=int(odd.sum()),
               mid_all_ss1=bool(np.all(full[mid] == W0.PHASES['SS1'])), phases_sha256=_sha256(php), by_condition={})
    aff = mid[ev[mid]]
    for k, nm in enumerate(W0.CONDITIONS):
        m = cond == k
        out['by_condition'][nm] = dict(rows=int(np.sum(cond[aff] == k)), test_rows=int(np.sum(m)),
                                       ss1=int(np.sum(m & (ph == W0.PHASES['SS1']))),
                                       ss2=int(np.sum(m & (ph == W0.PHASES['SS2']))))
    return out


def load_aux(eval_path, figs_dir):
    """Every record the revised text reads besides eval_matched.json (see the module docstring)."""
    ed = os.path.dirname(os.path.abspath(eval_path))
    aux = dict(eval_dir=ed)
    up = os.path.join(ed, 'unblind_record.json')
    aux['unblind'] = json.load(open(up)) if os.path.exists(up) else None
    sp = up + '.sha256'
    aux['unblind_sha_recorded'] = _read_text(sp).split()[0] if os.path.exists(sp) else None
    aux['unblind_sha_now'] = _sha256(up) if os.path.exists(up) else None
    fp = os.path.join(ed, 'first_test_read_utc.txt')
    aux['first_read'] = _read_text(fp).strip() if os.path.exists(fp) else None
    aux['x'] = prespec_section14(os.path.join(MC.MATCHED, 'PRE_SPEC.md'))
    aux['a13'] = a13_values(os.path.join(MC.MATCHED, '..', 'failure', 'results', 'FAILURE_ANALYSIS.md'))
    aux['k1a'] = k1a_runs(MC.MATCHED)
    aux['odd'] = odd_run_rows(MC.MATCHED)
    here = os.path.dirname(os.path.abspath(__file__))
    aux['code_now'] = {n: _sha256(os.path.join(here, n)) for n in
                       ('evaluate_matched.py', 'matched_common.py', 'plots_matched.py', 'make_report_matched.py')
                       if os.path.exists(os.path.join(here, n))}
    return aux


def _inside(path, root):
    """True if path is root or lies below it (real paths), as evaluate_matched._inside."""
    p, r = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([p, r]) == r


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def f(x, n=3):
    return RC.f(x, n) if fin(x) or isinstance(x, (bool, int)) else 'n/a'


def ci(c, n=3):
    return RC.ci(c, n) if c else 'n/a'


def lv(x):
    if not fin(x):
        return 'n/a'
    s = '%.2f' % x
    return s.rstrip('0').rstrip('.')


def rmse_cell(r, n=4):
    if not r or not fin(r.get('rmse')):
        return 'n/a'
    return '%s %s' % (f(r['rmse'], n), ci(r.get('ci95') or r.get('ci95_fold'), n))


def ptxt(p, n_boot):
    if not fin(p):
        return 'n/a'
    return ('< %g' % (2.0 / n_boot)) if p == 0 else '%.4f' % p


def md_table(head, rows):
    """reportcommon.table with '|' inside a cell written as ' / ' (keeps the Markdown columns)."""
    def c(x):
        return str(x).replace('|', ' / ')
    return RC.table([c(h) for h in head], [[c(x) for x in r] for r in rows])


class Tables:
    """Collects T1-T9 as rows; renders CSV and Markdown."""

    def __init__(self):
        self.t = {}

    def add(self, name, title, head, rows, note=None):
        self.t[name] = dict(title=title, head=head, rows=rows, note=note)

    def md(self, name):
        t = self.t[name]
        out = '**%s. %s**\n\n' % (name, t['title'])
        out += md_table(t['head'], t['rows']) if t['rows'] else '(no rows in this evaluation)\n'
        if t['note']:
            out += '\n' + t['note'] + '\n'
        return out

    def csv(self, name):
        t = self.t[name]
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(t['head'])
        for r in t['rows']:
            w.writerow(r)
        return buf.getvalue()


def k1a_cost_note(aux, cost=None):
    """tables-2: say that each tuned arm's T8 row (and F10) pools its K1a benchmark run, and what GBdup is.  Read from
    runs/k1a/*/metrics.json and the k1a wave of the unblind record; the evaluator's grouping is unchanged."""
    runs = (aux or {}).get('k1a') or []
    if not runs:
        return 'K1a benchmark runs: not found under runs/k1a.'
    waves = ((aux or {}).get('unblind') or {}).get('waves') or (cost or {}).get('waves') or []
    folds = sorted({fo for w in waves if 'k1a' in (w.get('stages') or []) for fo in (w.get('folds') or [])})
    arms = [a for a in MC.ARMS_TUNED + MC.ARMS_EXPL if a in {r['arm'] for r in runs}]
    mc = sorted({r.get('max_checks') for r in runs if r.get('max_checks') is not None})
    stops = sorted({str(r.get('stop_reason')) for r in runs})
    seeds = sorted({r.get('seed') for r in runs if r.get('seed') is not None})
    chk = sorted({r.get('checks_run') for r in runs if r.get('checks_run') is not None})
    per = (cost or {}).get('per_arm') or {}
    sets_min = all(fin(((per.get(a) or {}).get('checks_run') or {}).get('min')) and
                   ((per.get(a) or {}).get('checks_run') or {}).get('min') == min(chk) for a in arms) if chk else False
    none = [a for a in MC.ARMS_TUNED + MC.ARMS_EXPL if a not in arms and a in per]
    return ('The rows of %s each include that arm\'s one K1a benchmark run (runs/k1a; max_checks %s, checks run %s, fold '
            '%s, seed %s, stop reason %s), pooled with its stage-1 and stage-2 runs by the evaluator%s; each adds one '
            '"%s" stop reason to its row, which K5 (selected runs only) does not count. GBdup is the K1a duplicate GB run '
            '(section 12 K1a: two identical GB runs, compared bitwise in X7), not an arm. The diversity runs have their own '
            'rows (arm / div)%s. F10 uses the same per-arm medians and ranges.' % (
                ', '.join(arms), '/'.join(str(x) for x in mc), '/'.join(str(x) for x in chk),
                '/'.join(str(x) for x in folds) or 'n/a', '/'.join(str(x) for x in seeds), '/'.join(stops),
                ('; in each of these rows the lower end of "checks run" (%s) is the K1a run, and the ranges of the other '
                 'cost columns include this short run' % min(chk)) if sets_min else '',
                '/'.join(stops), ('; %s has no K1a run' % ', '.join(none)) if none else ''))


# --------------------------------------------------------------------------------------------- tables
def build_tables(ev, aux=None):
    T = Tables()
    tabs = ev.get('tables') or {}
    nb = (ev.get('meta') or {}).get('n_boot') or MC.N_BOOT
    # T1
    t1 = tabs.get('T1') or {}
    rows = []
    for fo in t1.get('folds', []):
        c = fo.get('counts') or {}
        rows.append([fo['fold'], ' '.join(fo['test']), ' '.join(fo['val']), c.get('train_id', 'n/a'), c.get('val_id', 'n/a'),
                     '%s / %s / %s' % (c.get('test_id', 'n/a'), c.get('test_ramp', 'n/a'), c.get('test_stair', 'n/a'))])
    sel = t1.get('selected') or {}
    arms = [a for a in MC.ARMS_TUNED if any(k.startswith(a + '|') for k in sel)]
    rows2 = []
    for fo in range(MC.N_FOLDS):
        r = [fo]
        for a in arms:
            s = sel.get('%s|%02d' % (a, fo)) or {}
            r.append('%s (%s)' % (s.get('config_id') or 'none', f(s.get('selection_metric'), 4)))
        rows2.append(r)
    grid_rows = []
    for a in arms:
        for fo in range(MC.N_FOLDS):
            s = sel.get('%s|%02d' % (a, fo)) or {}
            g = s.get('grid') or []
            if g:
                grid_rows.append([a, fo] + ['%s %s (%s)' % (x.get('config_id'), f(x.get('selection_metric'), 4),
                                                            x.get('status')) for x in g])
    note = md_table(['fold'] + arms, rows2) if arms else ''
    if grid_rows:
        width = max(len(r) for r in grid_rows)
        grid_rows = [r + [''] * (width - len(r)) for r in grid_rows]
        note += '\nValidation RMSE of every grid point (seed 0, stage 1; section 8 item 9):\n\n' + md_table(
            ['arm', 'fold'] + ['grid %d' % (i + 1) for i in range(max(len(r) for r in grid_rows) - 2)], grid_rows)
    T.add('T1', 'Folds (section 3) and the selected config with its validation RMSE (N m/kg) per arm and fold',
          ['fold', 'test', 'validation', 'train ID rows', 'val ID rows', 'test ID / ramp / stair rows'], rows,
          note=note or None)
    # T2
    reg = ev.get('register') or {}
    fams = ev.get('families') or {}
    rows = []
    for fam in FAMS:
        fm = fams.get(fam) or {}
        for cid in MC.FAMILIES[fam]:
            e = reg.get(cid) or {}
            if not e.get('estimable'):
                rows.append([fam, cid, e.get('label', MC.LABELS[cid]), e.get('frames', ''), 'not estimable', '', '', '', '',
                             e.get('reading', 'not estimable'), '', '', '', '', 'removed before Holm: %s; family m = %s'
                             % (e.get('removed_reason'), fm.get('m'))])
                continue
            rob = e.get('robust') or {}

            def lvl(key):     # the stored level of interval (a), (d), (g) (recompute-01: label every interval's level)
                v = (rob.get(key) or {}).get('level')
                return '%s %%' % lv(v) if fin(v) else 'level n/a'
            robtxt = ('a (%s) %s; b %d/%d below 1, p %s; c LOFO %s-%s; d %s (%s) %s; e (95 %%) %s; f %s; g %s' % (
                lvl('a'), ci((rob.get('a') or {}).get('ci_fold')), (rob.get('b') or {}).get('n_below', 0),
                (rob.get('b') or {}).get('n', 0), f((rob.get('b') or {}).get('p'), 4),
                f(((rob.get('c') or {}).get('range') or [None, None])[0]), f(((rob.get('c') or {}).get('range') or [None, None])[1]),
                f((rob.get('d') or {}).get('ratio_unweighted')), lvl('d'), ci((rob.get('d') or {}).get('ci_unweighted')),
                ci((rob.get('e') or {}).get('ci95_subject_only')),
                ', '.join(f(v) for v in ((rob.get('f') or {}).get('per_seed') or {}).values()) or 'n/a',
                ('(%s, BCa) %s' % (lvl('g'), ci((rob.get('g') or {}).get('ci_bca')))) if 'g' in rob else 'n/a'))
            sp = list((e.get('rmse_x') or {}).keys())
            rx = '; '.join('%s %s' % (MC_SPLIT(s), rmse_cell(e['rmse_x'][s])) for s in sp)
            ry = '; '.join('%s %s' % (MC_SPLIT(s), rmse_cell(e['rmse_y'][s])) for s in sp)
            jx = '; '.join('%s %s' % (MC_SPLIT(s), '/'.join(f(v, 4) for v in e['joint_rmse_x'][s])) for s in sp)
            jy = '; '.join('%s %s' % (MC_SPLIT(s), '/'.join(f(v, 4) for v in e['joint_rmse_y'][s])) for s in sp)
            extra = []
            if e.get('k3_drop'):
                extra.append('K3 drop: %s' % ' '.join(e['k3_drop']))
            extra += e.get('flags') or []
            rows.append([fam, cid, e['label'], e.get('frames', ''), f(e['ratio']), ci(e.get('ci95')),
                         '%s (%s %%)' % (ci(e.get('ci_holm')), lv(e.get('holm_level'))), ptxt(e.get('p_holm'), nb),
                         f(e.get('half_width')), e.get('reading'), robtxt, '%s; %s' % (rx, ry), '%s; %s' % (jx, jy),
                         e.get('n_subjects'), '; '.join(extra)])
    famnote = []
    for fam in FAMS:
        fm = fams.get(fam) or {}
        if fm.get('m'):
            famnote.append('%s: m = %d (of %d), Holm step levels %s %%%s' % (
                fam, fm['m'], len(MC.FAMILIES[fam]), ', '.join(lv(x) for x in fm['levels']),
                ('; removed before Holm: %s' % ', '.join('%s (%s)' % kv for kv in fm['removed'].items())) if fm.get('removed') else ''))
        else:
            famnote.append('%s: not estimable' % fam)
    V = ev.get('V') or {}
    vrows = []
    for vid in MC.V:
        e = V.get(vid) or {}
        vrows.append([vid, MC.V[vid][2], '%s/%s' % (MC.V[vid][0], MC.V[vid][1]), e.get('label', MC.LABELS[vid]),
                      f(e.get('ratio')), ci(e.get('ci95_fold')), ci(e.get('ci95_subject')), f(e.get('half_width_fold')),
                      e.get('reading')])
    T.add('T2', 'Register of the families P, S-stairs, S-info and S-shift (Holm within each family, familywise 0.05; seed-and-'
                'subject bootstrap) and the V estimands', ['family', 'id', 'label', 'frames', 'ratio', '95 % CI',
                                                           'Holm-level CI', 'Holm-adjusted p', 'CI half-width', 'reading',
                                                           'robustness (a)-(g)', 'pooled RMSE X; Y (N m/kg)',
                                                           'hip/knee/ankle RMSE X; Y', 'subjects', 'K3 / flags'], rows,
          note='\n'.join('- ' + x for x in famnote) + '\n\n' +
          'Robustness column (section 9.1): (a) fold-cluster bootstrap CI, (d) unweighted ratio with its CI and (g) the BCa '
          'interval (P1, P2) are printed at the level stated in the cell, the contrast\'s Holm level (section 9.3); (e) the '
          'subject-only bootstrap CI is always the 95 % interval (the evaluator stores only that level; section 9.1 reports '
          '(e) and does not read it), so in rows with a Holm level above 95 % one cell holds intervals at two levels. (b) '
          'sign test on the 22 per-subject ratios, (c) range of the 11 leave-one-fold-out ratios, (f) the three per-seed '
          'ratios.\n\n' + md_table(
              ['id', 'estimand', 'pair', 'label', 'ratio', '95 % fold-cluster CI', '95 % subject CI (sensitivity)',
               'CI half-width', 'reading'], vrows))
    # T3
    t3 = tabs.get('T3') or {}
    rows = []
    for k in sorted(t3):
        arm, fs = k.split('|', 1)
        r = t3[k]
        rows.append([arm, PLAIN.get(arm, arm), fs] + [rmse_cell(r.get(j)) for j in ('pooled', 'hip', 'knee', 'ankle')]
                    + [r.get('label', 'exploratory')])
    # tables-3: the "seed 0 only" arms and the tier are read from the evaluator output, not typed
    s0 = sorted({k.split('|', 1)[0] for k, r in t3.items() if (r or {}).get('seed_mode') == 'seed0'})
    tier = (ev.get('meta') or {}).get('tier')
    T.add('T3', 'Absolute RMSE (N m/kg, 95 %% CI) per arm and frame set; seed-and-subject bootstrap%s; tier %s; exploratory'
          % (('; rows labelled "seed 0 only" (%s): subject bootstrap of seed 0, no seed draw' % ', '.join(
              '%s = %s' % (a, PLAIN.get(a, a)) for a in s0)) if s0 else '; no row is "seed 0 only"', tier),
          ['arm', 'name', 'frames', 'pooled', 'hip', 'knee', 'ankle', 'label'], rows)
    # T4
    t4 = tabs.get('T4') or {}
    T.add('T4', 'Degradation D_X = RMSE(shifted) / RMSE(ID) per arm (walk-only sensitivity); exploratory',
          ['arm | frames', 'D_X', '95 % CI', 'subjects', 'label'],
          [[k, f(v.get('ratio')), ci(v.get('ci95')), v.get('n_subjects'), v.get('label', 'exploratory')]
           for k, v in sorted(t4.items())])
    # T5
    t5 = tabs.get('T5') or {}
    T.add('T5', 'Slopes of ln(pooled RMSE) on incline / step height per arm and slope differences X - Y (shared resample; '
                'c = 0 sensitivity); exploratory', ['arm or pair | frames | direction | c0', 'slope or difference', '95 % CI',
                                                    'unit', 'label'],
          [[k, f(v.get('slope', v.get('difference')), 5), ci(v.get('ci95'), 5), v.get('unit'), v.get('label', 'exploratory')]
           for k, v in sorted(t5.items())])
    # T6
    t6 = tabs.get('T6') or ev.get('diversity') or {}
    rows = [[k, rmse_cell(v), ci(v.get('ci95_fold'), 4), '%s folds; %s' % (v.get('folds'), v.get('label', 'exploratory'))]
            for k, v in sorted((t6.get('rmse') or {}).items())]
    for name in ('R_div', 'R_vol'):
        for k, v in sorted((t6.get(name) or {}).items()):
            rows.append(['%s %s' % (name, k), '%s %s' % (f(v.get('ratio')), ci(v.get('ci95') or v.get('ci95_subject'))),
                         ci(v.get('ci95_fold')), v.get('label', 'exploratory')])
    for k, v in sorted((t6.get('steps_per_check') or {}).items()):
        rows.append(['steps_per_check %s' % k, f(v, 1), '', ''])
    T.add('T6', 'Diversity vs volume (seed 1 only): RMSE per arm and cell, R_div and R_vol with 95 % CIs of the subject '
                'bootstrap (no seed draw; exploratory), the 95 % fold-cluster CI as the sensitivity, steps per check; I_div '
                'and I_vol are V1-V4 in T2', ['arm | cell | frames', 'value [95 % subject CI]',
                                             '95 % fold-cluster CI (sensitivity)', 'folds / label'], rows)
    # T7
    W = ev.get('wrench') or {}
    rows = []
    for k, c in sorted((W.get('cells') or {}).items()):
        rows.append([k, int(c['n']), '/'.join(f(x, 4) for x in c['rmse_dw']), '/'.join(f(x, 4) for x in c['mean_dw']),
                     '/'.join(f(x, 4) for x in c['mean_w_bw']), '/'.join(f(x, 3) for x in c['sse_eF']),
                     '/'.join(f(x, 3) for x in c['sse_eM']), '/'.join(f(x, 3) for x in c['cross2']),
                     '/'.join(f(x, 2) for x in (c.get('R_force') or [])), '/'.join(f(x, 2) for x in (c.get('R_moment') or [])),
                     '; '.join('%s %s' % (jn, '/'.join(f(x, 2) for x in rr))
                               for jn, rr in zip(('hip', 'knee', 'ankle'), c.get('R') or []))])
    rows_ex = []
    for k, e in sorted((W.get('excess') or {}).items()):
        for ph, r in sorted(e['phases'].items(), key=lambda kv: _phase_key(kv[0])):
            rows_ex.append([k, ph, int(r['n']), f(r['row_share']), f(r['excess_mse_per_row'], 6),
                            '%s %s' % (f(r['dSSE'], 4), ci(r['dSSE_ci95'], 4)),
                            (f(r['share_of_total_dSSE']) if r.get('share_of_total_dSSE') is not None else
                             ('share not defined' if r.get('is_phase', True) else 'n/a (not a phase)')),
                            f(r.get('ratio')), '/'.join(f(x) for x in r.get('joint_ratio') or [])])
    hyp = [[k, v.get('label', ''), v.get('reading', 'descriptive values')]
           for k, v in sorted((W.get('hypotheses') or {}).items())]
    w0 = ((tabs.get('T7') or {}).get('w0')) or {}
    # wrench-6: only the five test conditions (w0.json also holds phase_codes, provenance, ... at the top level)
    w0rows = [[k, w0[k].get('complete_contacts'), w0[k].get('pattern_ok'), f(w0[k].get('share')), w0[k].get('nss'),
               w0[k].get('multi'), w0[k].get('pass'), w0[k].get('fallback')]
              for k in (w0.get('conditions_order') or CONDITIONS) if isinstance(w0.get(k), dict)]
    # wrench-3: every sub-table under T7 gets a labelled caption
    cap_ex = ('**T7b. Location of the excess error (section 10 item 4):** per pair X-Y (B-A, GB-G), condition and phase: rows '
              'and row share of the phase; excess MSE per row = dSSE_phase / n_phase with dSSE the difference of the '
              'seed-averaged squared-error sums of X and Y **summed over the three joints (hip, knee, ankle), so 3 times '
              'the pooled-MSE scale** ((N m/kg)^2 per row; implementation note 2); dSSE with its 95 % seed-and-subject '
              'bootstrap CI; share of total dSSE only for the phase rows SW, DS1, SS1, SS2, DS2, NSS, MULTI, INC and only '
              'when the total dSSE CI excludes 0 and no phase has a dSSE of the opposite sign ("share not defined" '
              'otherwise; the stance/swing aggregates and contact thirds are "n/a (not a phase)"); ratio X/Y = pooled RMSE '
              'ratio in the phase; joint ratios = hip/knee/ankle RMSE ratios. SS1/SS2 rows: see the disclosure on '
              'odd-length air_l runs in section 10. Exploratory, not blind (X12).')
    cap_hyp = ('**T7c. Descriptive checks and hypotheses of section 10** (DC1, DC4, DC5: descriptive checks; HW2, HW3: '
               'hypotheses, not blind; HW5: descriptive only) with their label and reading; the values are listed '
               'above the T7 table. Exploratory, not blind (X12).')
    cap_w0 = ('**T7d. Gate W0 per test condition** (section 10 "Gate W0", from w0.json, written before the final '
              'evaluation): complete right contacts, contacts with exactly one interior air_l run (pattern DS1-SS-DS2), '
              'their share (threshold %s), NSS and MULTI contacts, pass, fallback to the five normalised-time bins.'
              % f(w0.get('threshold_share'), 2))
    T.add('T7', 'Wrench analysis per condition x phase (B, GB): dw RMSE and mean (Fx Fy Fz in BW, Mx My Mz in BW m), mean '
                'measured w_bw, SSE of e_F, e_M and 2 sum(e_F e_M) per joint (hip/knee/ankle), force and moment group '
                'shares, single-component shares R_ij per joint i and component j (Fx/Fy/Fz/Mx/My/Mz); exploratory, not '
                'blind (X12)',
          ['arm | condition | phase', 'rows', 'RMSE dw', 'mean dw', 'mean w_bw', 'SSE e_F', 'SSE e_M', 'cross', 'R force',
           'R moment', 'R_ij (joint: Fx/Fy/Fz/Mx/My/Mz)'], rows,
          note=cap_ex + '\n\n' +
          md_table(['pair | condition', 'phase', 'rows', 'row share', 'excess MSE per row (dSSE / n, 3 joints summed)',
                    'dSSE [95 % CI]', 'share of total dSSE', 'ratio X/Y (pooled RMSE)', 'joint ratios (hip/knee/ankle)'],
                   rows_ex) + '\n' + cap_hyp + '\n\n' +
          md_table(['check', 'label', 'reading'], hyp) + '\n' +
          ((cap_w0 + '\n\n' + md_table(['W0 condition', 'complete contacts', 'pattern ok', 'share', 'NSS', 'MULTI', 'pass',
                                        'fallback'], w0rows))
           if w0rows else 'W0 counts: not available in this evaluation.\n'))
    # T8
    cost = ev.get('costs') or {}
    rows = []
    for k, d in sorted((cost.get('per_arm') or {}).items()):
        def mr(key):
            v = d.get(key)
            return '%s (%s-%s)' % (f(v['median'], 1), f(v['min'], 1), f(v['max'], 1)) if v else 'n/a'
        rows.append([k, d['n_runs'], mr('n_params'), mr('train_seconds'), mr('checks_run'), mr('best_check'),
                     mr('rows_seen_at_best'), mr('steps_to_best'), mr('val_seconds_mean'), mr('n_attempts'),
                     ', '.join('%s %d' % kv for kv in sorted(d['stop_reasons'].items())), d.get('resumed')])
    led = cost.get('ledger') or {}
    T.add('T8', 'Cost per arm (median and range over runs); exploratory. ' + k1a_cost_note(aux, cost),
          ['arm', 'runs', 'n_params', 'train s', 'checks run', 'best check', 'rows to best', 'steps to best',
           'validation s per check', 'attempts', 'stop reasons', 'resumed runs'], rows,
          note='Ledger: %s GCD-h, %s kWh; tier %s; waves %s.' % (
              f(led.get('gcd_h', led.get('spent_gcd_h')), 2), f(led.get('kwh'), 2), cost.get('tier'), cost.get('waves')))
    # T9
    t9 = tabs.get('T9') or {}
    T.add('T9', 'Register of every reported number with its label and family',
          ['id', 'family', 'label', 'estimable'],
          [[r['id'], r['family'], r['label'], r.get('estimable')] for r in t9.get('rows', [])],
          note='Exploratory 95 %% CIs: %s (of which absolute-RMSE CIs: %s); V descriptive 95 %% CIs: %s. %s.' % (
              t9.get('n_exploratory_ci'), t9.get('n_absolute_rmse_ci'), t9.get('n_v_ci'), t9.get('note', '')))
    return T


def MC_SPLIT(s):
    return {'test_primary': 'ramps', 'test_secondary': 'stairs', 'test_level': 'ID'}.get(s, s)


# --------------------------------------------------------------------------------------------- report text
def _hw(x):
    return 'half-width %s' % f(x)


def when_cell(c, reg):
    """readings-01..03: the full section 9.3 reading of the contrast (margin and S1/S2 parentheses included) with its
    Holm-level CI and half-width, as in T2."""
    e = reg.get(c.get('id')) or {}
    if not fin(c.get('ratio')):
        return '%s: %s' % (c.get('id'), e.get('reading') or c.get('reading'))
    return '%s: %s (%s %s, %s, %s %% CI, family %s)' % (
        c.get('id'), e.get('reading') or c.get('reading'), f(c['ratio']), ci(c.get('ci')), _hw(e.get('half_width')),
        lv(c.get('level')), c.get('family'))


_QRAT = re.compile(r'(?P<pair>[A-Z@]+/[A-Z@]+) (?P<r>-?\d+\.\d+) (?P<ci>\[[^\]]+\]) \((?P<lv>[\d.]+) % CI\)')


def qualifier_with_hw(text, ev):
    """readings-03: add the half-width beside every ratio [CI] of an evaluator qualifier text.  The half-width is read
    from the register (Holm-level CI) or the exploratory entry whose printed ratio and CI match; nothing is computed."""
    reg = ev.get('register') or {}
    exp = ev.get('exploratory') or {}
    cands = []
    for cid, e in reg.items():
        if e.get('estimable'):
            x, y = (MC.PAIRS_P.get(cid) or MC.PAIRS_S.get(cid) or (None, None, None))[:2]
            cands.append(('%s/%s' % (x, y), e.get('ratio'), e.get('ci_holm'), e.get('half_width'), e.get('holm_level')))
    for k, e in exp.items():
        cands.append((k.split('|')[0], e.get('ratio'), e.get('ci95'), e.get('half_width'), 95.0))

    def rep(m):
        hits = [c for c in cands if c[0] == m.group('pair') and fin(c[1]) and f(c[1]) == m.group('r')
                and ci(c[2]) == m.group('ci') and lv(c[4]) == m.group('lv')]
        hws = {f(c[3]) for c in hits}
        if len(hws) != 1:
            raise Refuse('qualifier ratio %r: no unique half-width in the evaluator output' % m.group(0))
        return '%s %s %s (%s %% CI, %s)' % (m.group('pair'), m.group('r'), m.group('ci'), m.group('lv'), _hw(hits[0][3]))
    return _QRAT.sub(rep, text)


def v_sentences(ev):
    """readings-04: what V1-V4 say (section 8 item 5 and 9.4), from the V entries of eval_matched.json."""
    V = ev.get('V') or {}
    meaning = {'I_div': ('(%s/%s at k16V) / (%s/%s at k2V)', 'with 16 than with 2 training subjects at fixed volume V'),
               'I_vol': ('(%s/%s at k16all) / (%s/%s at k16V)', 'with all training rows than with V rows at 16 training '
                                                                'subjects')}
    out = []
    for vid in MC.V:
        x, y, est = MC.V[vid]
        e = V.get(vid) or {}
        form, where = meaning[est]
        rd = str(e.get('reading') or '')
        code = 'lower' if rd.startswith('lower') else 'higher' if rd.startswith('higher') else \
            'nd' if rd.startswith('no detectable difference') else rd
        if not e.get('estimable') or not fin(e.get('ratio')):
            out.append('%s (%s, %s/%s): not estimable.' % (vid, est, x, y))
            continue
        what = {'lower': 'the %s/%s ratio on %s is lower %s' % (x, y, e.get('frames'), where),
                'higher': 'the %s/%s ratio on %s is higher %s' % (x, y, e.get('frames'), where),
                'nd': 'no detectable difference in the %s/%s ratio on %s %s' % (x, y, e.get('frames'), where.replace(
                    'with 16 than with 2', 'between 16 and 2').replace('with all training rows than with V rows',
                                                                      'between all training rows and V rows'))}
        out.append('%s = %s = %s = %s %s (95 %% fold-cluster CI, %s): %s; %s.' % (
            vid, est, form % (x, y, x, y), f(e['ratio']), ci(e.get('ci95_fold')), _hw(e.get('half_width_fold')),
            e.get('reading'), what.get(code, 'reading %s' % code)))
    return out


def report_lines(ev, T, figs, aux=None):
    aux = aux or {}
    meta = ev.get('meta') or {}
    reg = ev.get('register') or {}
    q = ev.get('question') or {}
    L = []
    L.append('# Matched physics-layer experiment on Camargo 2021 (subject-disjoint folds): report')
    L.append('')
    L.append('Generated from `eval_matched.json` (mode %s, created %s, %s resamples, tier %s). Every number below is read '
             'from the evaluator output; the reading words follow PRE_SPEC.md sections 9.3 and 9.4 mechanically. '
             'Population: 22 healthy adults (Camargo et al. 2021); nothing here applies to clinical groups.'
             % (meta.get('mode'), meta.get('created_utc'), meta.get('n_boot'), meta.get('tier')))
    if meta.get('mode') != 'final':
        L.append('')
        L.append('**This is not the final evaluation** (mode %s): the numbers come from pseudo or synthetic predictions '
                 'and say nothing about the experiment.' % meta.get('mode'))
    L.append('')
    L.append('## 1. Labels and error control')
    L.append('')
    L.append('Labels: "pre-spec (primary), blind", "pre-spec (primary), analogue seen in A7", "pre-spec (secondary), blind", '
             '"pre-spec (secondary), analogue seen in A7", "pre-spec estimand (descriptive)", "exploratory". Nothing '
             'outside P, the three S families and V is called pre-spec. P1 (TCN + physics layer vs TCN, ramps) is the only '
             'blind primary contrast (X1 states what was known when it was written).')
    L.append('')
    L.append('Error control is per family (P, S-stairs, S-info and S-shift, each familywise 0.05, Holm within the family). '
             'No family-wise error statement covers a combination of families: across the four families the chance of at '
             'least one false "lower/higher" reading under a global null is at most 0.20 (0.185 if the families were '
             'independent). V\'s descriptive 95 %% CIs and the exploratory 95 %% CIs (count in T9) carry no error control; '
             'about 5 %% of the comparison CIs are expected to exclude their null value (1 for ratios, 0 for dSSE and '
             'slopes) by chance, and about 5 %% of the absolute-RMSE CIs (%s of them, T9) are expected to miss their true '
             'value.' % ((ev.get('tables') or {}).get('T9') or {}).get('n_absolute_rmse_ci', 'n/a'))
    fams = ev.get('families') or {}
    rem = ['%s: %s (m = %s of %d, step 1 at %s %%)' % (
        fam, ', '.join('%s (%s)' % kv for kv in (fams.get(fam) or {}).get('removed', {}).items()),
        (fams.get(fam) or {}).get('m'), len(MC.FAMILIES[fam]),
        lv((fams.get(fam) or {}).get('step1_level')) if (fams.get(fam) or {}).get('m') else 'n/a (not estimable)')
           for fam in FAMS if (fams.get(fam) or {}).get('removed')]
    if rem:
        L.append('')
        L.append('Removed before Holm (decided on validation data before the test read): ' + '; '.join(rem) + '.')
    L.append('')
    L.append('## 2. When does the physics layer lower the error (section 9.4)')
    L.append('')
    wt = (q.get('when_table') or {}).get('cells') or {}
    rows = []
    for pair in ('MLP', 'TCN'):
        r = [pair]
        for cond in ('ID of the unseen subjects', 'ramps', 'stairs'):
            r.append(when_cell(wt.get('%s|%s' % (pair, cond)) or {}, reg))
        rows.append(r)
    L.append(md_table(['pair', 'ID of the unseen subjects', 'ramps', 'stairs'], rows))
    L.append('Caption: %s. Each cell gives the contrast\'s full section 9.3 reading as in T2 (with the "by at least 5 %%" '
             'margin and the S1/S2 parentheses where they apply), its ratio with the CI at its Holm level and the CI '
             'half-width; robustness qualifiers are in T2.' % (q.get('when_table') or {}).get('caption', ''))
    L.append('')
    L.append('**Ramp statement (family P, decision table):** ' + (q.get('ramp_statement') or {}).get('text', 'n/a') + '.')
    L.append('')
    for cid in ('P1', 'P2'):
        qs = (q.get('qualifiers') or {}).get(cid) or []
        if qs:
            L.append('**Qualifiers of the %s reading:** %s.' % (cid, '; '.join(qualifier_with_hw(x, ev) for x in qs)))
            L.append('')
    L.append('**Stairs (family S-stairs, secondary):** S1 (TCN): %s; S2 (MLP): %s.' % (
        _reading_with_ci(reg.get('S1')), _reading_with_ci(reg.get('S2'))))
    L.append('')
    L.append('**Diversity vs volume (V1-V4, pre-spec estimands, descriptive; section 9.4 last paragraph):** whether the '
             'physics-vs-direct ratio changes with participant diversity at fixed volume (I_div) or with volume at fixed '
             'diversity (I_vol); seed 1, 95 % fold-cluster CIs, no error control. A "lower" I_div means that the ratio '
             'X/Y (physics arm over direct arm) is lower with 16 than with 2 training subjects, not that an RMSE is lower.')
    L.append('')
    for s in v_sentences(ev):
        L.append('- ' + s)
    L.append('')
    L.append('## 3. Contrast register (T2)')
    L.append('')
    L.append(T.md('T2'))
    L.append('## 4. Absolute RMSE, degradation, slopes (T3-T5)')
    L.append('')
    for t in ('T3', 'T4', 'T5'):
        L.append(T.md(t))
    L.append('## 5. Diversity vs volume (T6)')
    L.append('')
    L.append('V1-V4 are read descriptively (seed 1, 95 % fold-cluster CIs; "lower", "higher" or "no detectable difference", '
             'always followed by "(descriptive)"); with 11 clusters the percentile interval tends to be too narrow. '
             'Definitions (section 8 item 5): I_div(X, Y) = (X/Y at k16V) / (X/Y at k2V) and I_vol(X, Y) = (X/Y at k16all) '
             '/ (X/Y at k16V), where kNV is N training subjects at the fixed volume V and k16all the 16 subjects with all '
             'their rows; X is the physics arm and Y its direct partner (V1, V3: GB/G; V2, V4: B/A). The readings say how '
             'the ratio X/Y changes, not how an RMSE changes:')
    L.append('')
    for s in v_sentences(ev):
        L.append('- ' + s)
    L.append('')
    L.append(T.md('T6'))
    L.append('## 6. Where the physics arms\' stair errors lie (exploratory; T7)')
    L.append('')
    sec10, _ = section10_lines(ev, aux)
    L.extend(sec10)
    L.append(T.md('T7'))
    L.append('## 7. Folds, selection and cost (T1, T8)')
    L.append('')
    L.append(T.md('T1'))
    L.append(T.md('T8'))
    L.extend(k5_lines(ev, aux))
    L.append('')
    L.append('## 8. Register of every reported number (T9)')
    L.append('')
    L.append(T.md('T9'))
    L.append('## 9. Figures')
    L.append('')
    fig_notes = figure_notes(aux)
    for name in sorted((figs or {}).get('figures', {}), key=lambda s: int(re.sub(r'\D', '', s) or 0)):
        L.append('- `%s`: %s%s' % (name, figs['figures'][name]['caption'],
                                   (' *Report note: %s*' % fig_notes[name]) if name in fig_notes else ''))
    if not figs:
        L.append('- figures.json not found')
    L.append('')
    L.append('## 10. Disclosures (PRE_SPEC.md section 14 quoted in full, with the record of this evaluation)')
    L.append('')
    for x in disclosure_lines(ev, aux):
        L.append(x)
    L.append('')
    L.append('## 11. Provenance')
    L.append('')
    L.append('Input hashes: ' + ', '.join('%s %s' % (k, v[:16]) for k, v in sorted((meta.get('hashes') or {}).items())) + '.')
    L.append('Children checked against the folds rule: %d of %d; phases.npz: %s; test files read: %s.' % (
        sum(1 for v in (meta.get('children_checked') or {}).values() if v), len(meta.get('children_checked') or {}),
        'yes' if meta.get('phases') else 'no', meta.get('test_files_opened')))
    L.extend(blinding_lines(ev, aux))
    L.append(RC.CI_NOTE)
    L.append('')
    L.append('Report text and figure layout revised after the independent check (%s, %d findings); no number, reading or '
             'evaluator output changed; the pre-check version is results/v1_before_check/.' % (CHECK_ID, CHECK_N))
    return L


def figure_notes(aux):
    """Notes appended to the figures.json captions (report text only; plots_matched.py is not touched here)."""
    return {
        'F8.png': ('the error bars are drawn in the left panel only; the right panel shows point estimates only (same '
                   'ramp RMSE in N m/kg; the CIs of those cells are in T6).'),
        'F10.png': k1a_cost_note(aux),
    }


def k5_lines(ev, aux):
    """K5 and K5b with both denominators labelled (disclosures-5) and the reason qualifier 4 does or does not fire."""
    meta = ev.get('meta') or {}
    k5, k5b = ev.get('k5') or {}, ev.get('k5b') or {}
    ns = sorted({(k5.get(a) or {}).get('n') for a in k5})
    seeds = meta.get('seeds') or []
    L = ['K5 (stop at max_checks) and K5b (best check 1) per arm, counted by the evaluator over the selected runs of all '
         'seeds (n = %s per arm = %d folds x %d seeds): ' % ('/'.join(str(x) for x in ns), MC.N_FOLDS, len(seeds)) +
         '; '.join('%s %s/%s, %s/%s' % (a, (k5.get(a) or {}).get('max_checks'), (k5.get(a) or {}).get('n'),
                                        (k5b.get(a) or {}).get('first_check'), (k5b.get(a) or {}).get('n')) for a in k5)
         + '.']
    ke = ((aux.get('unblind') or {}).get('k_events')) or ((ev.get('costs') or {}).get('k_events')) or {}
    u5, u5b = ke.get('K5_max_checks') or {}, ke.get('K5b_first_check') or {}
    if u5 or u5b:
        L.append('')
        L.append('The unblind record (written before the final run; the counts of select_matched.py) counts the same '
                 'events over the seed-0 selected runs (n_selected = %s per arm, one per fold): K5 %s; K5b %s.' % (
                     '/'.join(str(x) for x in sorted({(v or {}).get('n_selected') for v in list(u5.values()) + list(u5b.values())})),
                     '; '.join('%s %s/%s' % (a, v.get('n_max_checks'), v.get('n_selected')) for a, v in sorted(u5.items())),
                     '; '.join('%s %s/%s (folds %s)' % (a, v.get('n_first_check'), v.get('n_selected'), v.get('folds')) for a, v in sorted(u5b.items()))))
    direct = {cid: MC.PAIRS_P[cid][1] for cid in MC.PAIRS_P}
    parts, fire = [], []
    for cid, a in sorted(direct.items()):
        e, u = k5b.get(a) or {}, u5b.get(a) or {}
        above = bool(e.get('n')) and e['first_check'] / e['n'] > 0.25
        fire += [a] if above else []
        parts.append('%s for %s: %s/%s over all seeds%s' % (
            a, cid, e.get('first_check'), e.get('n'),
            ('; %s/%s in the seed-0 count' % (u.get('n_first_check'), u.get('n_selected'))) if u else ''))
    others = sorted({a for a, e in k5b.items() if a not in direct.values() and e.get('n') and e['first_check'] / e['n'] > 0.25}
                    | {a for a, u in u5b.items() if a not in direct.values() and u.get('above_25pct')})
    L.append('')
    L.append('K5b and qualifier 4 (sections 9.4 and 12): the qualifier is added when more than 25 %% of the selected runs of a '
             'primary pair\'s direct arm have best check 1; the evaluator applies it on the all-seeds count. Direct arms: %s. '
             '%s%s' % ('; '.join(parts),
                       ('Above 25 %%: %s, so qualifier 4 is added to its reading. ' % ', '.join(fire)) if fire else
                       'Neither is above 25 %, so qualifier 4 is not added. ',
                       ('%s %s above 25 %% in at least one of the two counts; %s not the direct arm of a primary pair, so '
                        'this is reported and does not change any reading.' % (
                            ', '.join(others), 'is' if len(others) == 1 else 'are',
                            'it is' if len(others) == 1 else 'they are')) if others else ''))
    for a in ('A', 'B', 'G', 'GB'):     # the primary arms (12 K5)
        d = k5.get(a) or {}
        if d.get('n') and fin(d.get('share')) and d['share'] > 0.25:
            L.append('')
            L.append('K5 limitation: more than 25 %% of the selected runs of %s (%s) stopped at max_checks (%s of %s); this '
                     'is a stated limitation, and the runs were not rerun.' % (a, PLAIN.get(a, a),
                                                                              d.get('max_checks'), d.get('n')))
    return L


def blinding_lines(ev, aux):
    """disclosures-4: the blinding record of section 13 step 6 (unblind record UTC and sha256, first test read, the code
    freeze 2 hashes) and the current hashes of the four evaluation-side files."""
    u = aux.get('unblind') or {}
    L = []
    if not u:
        return ['Blinding record: unblind_record.json not found.']
    sha_ok = aux.get('unblind_sha_recorded') and aux.get('unblind_sha_recorded') == aux.get('unblind_sha_now')
    L.append('Blinding record (section 13 step 6): unblind record written %s (results/eval_files/unblind_record.json, '
             'sha256 %s as recorded in unblind_record.json.sha256; the file %s that record); first test read %s '
             '(first_test_read_utc.txt; evaluate_matched.py --final run once); evaluator output created %s.' % (
                 u.get('utc'), aux.get('unblind_sha_recorded'), 'matches' if sha_ok else 'does NOT match',
                 aux.get('first_read'), (ev.get('meta') or {}).get('created_utc')))
    now = aux.get('code_now') or {}
    L.append('Code freeze 2 hashes (unblind record): ' + '; '.join(
        '%s %s%s' % (k, v, '' if now.get(k) == v else (' (current file %s: changed after the unblind record%s)' % (
            (now.get(k) or 'missing')[:16],
            '; after unblinding only report text and figure layout may change, section 13 step 7'
            if k in ('make_report_matched.py', 'plots_matched.py') else '')))
        for k, v in sorted((u.get('code_sha256') or {}).items())) + '.')
    L.append('Pre-spec hash in the unblind record: %s; selection.json sha256 %s; tier %s; ledger %s GCD-h, %s kWh.' % (
        u.get('prespec_sha256'), u.get('selection_sha256'), u.get('tier'), f((u.get('ledger') or {}).get('gcd_h'), 2),
        f((u.get('ledger') or {}).get('kwh'), 2)))
    return L


def _reading_with_ci(e):
    if not e or not e.get('estimable'):
        return 'not estimable'
    return '%s, %s %s (%s %% CI, %s)' % (e.get('reading'), f(e['ratio']), ci(e.get('ci_holm')), lv(e.get('holm_level')),
                                        _hw(e.get('half_width')))


def compact(o, n=4):
    """Short text of a nested dict of numbers (rounded) for the section 10 lines."""
    if isinstance(o, dict):
        return ', '.join('%s %s' % (k, compact(v, n)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return '[' + ', '.join(compact(v, n) for v in o) + ']'
    if isinstance(o, float):
        return '%.*g' % (n, o) if fin(o) else 'n/a'
    return 'n/a' if o is None else str(o)


def g4(x):
    return compact(x, 4) if isinstance(x, float) else ('n/a' if x is None else str(x))


def _phase_key(name):
    """Row order of phases, aggregates and thirds: SW DS1 SS1 SS2 DS2 NSS MULTI INC, stance, swing, early, mid, late."""
    order = list(PHASE_ORDER) + ['stance', 'swing', 'third early', 'third mid', 'third late']
    return (order.index(name), name) if name in order else (len(order), name)


def _by_cond_label(d, cond_first=True):
    """{'<phase> <condition>': v} -> {condition: [(phase, v), ...]} in phase order."""
    out = {}
    for k, v in d.items():
        cond = next((c for c in CONDITIONS if k.endswith(' ' + c)), None)
        ph = k[:-len(cond) - 1] if cond else k
        out.setdefault(cond or 'all', []).append((ph, v))
    return {c: sorted(v, key=lambda kv: _phase_key(kv[0])) for c, v in out.items()}


def hyp_values(k, v):
    """wrench-2, wrench-7: the values of one section 10 check or hypothesis with every list entry labelled, contact thirds
    in the order early, mid, late, and no share for the stance/swing aggregates (implementation note 2)."""
    kind = k.split('|')[0]
    unit = '(N m/kg)^2 per row, three joints summed'
    if kind == 'DC1':
        bc = v.get('by_condition') or {}
        parts = ['excess MSE per row (%s), stance / swing: %s' % (unit, '; '.join(
            '%s %s / %s' % (c, g4(x[0]), g4(x[1])) for c, x in bc.items()))]
        agg = ['%s %s (row share %s)' % (a, g4((v.get(a) or {}).get('excess_mse_per_row')),
                                         g4((v.get(a) or {}).get('row_share'))) for a in ('stance', 'swing') if v.get(a)]
        if agg:
            parts.append('both stair directions: ' + ', '.join(agg))
        parts.append('share of total dSSE: n/a (the stance/swing aggregates get no share, implementation note 2)')
        return ('check: %s; ' % v['text'] if v.get('text') else '') + '; '.join(parts)
    if kind == 'DC4':
        return 'swing share of the arm\'s stair SSE %s (DC4: swing rows contribute less than 10 %% of the stair SSE)' % (
            g4(v.get('swing_share')))
    if kind == 'DC5':
        t = v.get('excess_by_third') or {}
        return 'excess MSE per row by contact third (%s): %s' % (unit, '; '.join(
            '%s early %s, mid %s, late %s' % (c, g4((x or {}).get('early')), g4((x or {}).get('mid')),
                                              g4((x or {}).get('late'))) for c, x in t.items()))
    if kind == 'DC5_Mz':
        r = v.get('R_Mz_early_stance') or {}
        return ('single-component share R_Mz in early stance (contact third early; R_ij = 1 - MSE(e_i - Bg_ij dw_j) / '
                'MSE(e_i), section 10 quantity 3), hip / knee / ankle: %s' % '; '.join(
                    '%s %s' % (c, ' / '.join(g4(y) for y in (x or []))) for c, x in r.items()))
    if kind == 'HW2':
        ss, ds, d = v.get('ss'), v.get('ds'), v.get('difference')
        lab = 'SS - DS' if fin(ss) and fin(ds) and fin(d) and abs((ss - ds) - d) <= 1e-9 * max(1.0, abs(d)) else 'difference'
        return ('stair-ascent stance, excess MSE per row (%s): single support (SS1 + SS2) %s, double support (DS1 + DS2) '
                '%s; %s %s %s (95 %% seed-and-subject bootstrap CI; "supported descriptively" requires the CI to exclude '
                '0)' % (unit, g4(ss), g4(ds), lab, g4(d), compact(v.get('ci95'))))
    if kind == 'HW3':
        return ('stair-ascent stance, (N m/kg)^2: SSE(e_F) hip / knee / ankle %s; SSE(e_M) hip / knee / ankle %s '
                '(HW3: SSE(e_F) > SSE(e_M) for the knee and hip)' % (
                    ' / '.join(g4(x) for x in v.get('sse_eF') or []), ' / '.join(g4(x) for x in v.get('sse_eM') or [])))
    if kind == 'HW5':
        d = _by_cond_label(v.get('mean_dFy_by_phase') or {})
        return 'mean vertical-force error dFy (BW) per phase: %s' % '; '.join(
            '%s: %s' % (c, ', '.join('%s %s' % (ph, g4(x)) for ph, x in xs)) for c, xs in d.items())
    return compact({kk: vv for kk, vv in v.items() if kk not in ('label', 'reading', 'text', 'detail')})


def a13_lines(aux):
    """wrench-4: the A13 values beside DC5 and DC5_Mz, quoted from FAILURE_ANALYSIS.md, with the scale differences."""
    a = (aux or {}).get('a13')
    if not a:
        return ['- A13 values beside DC5: FAILURE_ANALYSIS.md not available.']
    ex = a['excess']
    rows = []
    for y in ('G', 'A@B'):
        rows.append('B minus %s: %s' % (y, '; '.join(
            '%s early %s, mid %s, late %s (total %s)' % (c, ex['%s|%s' % (c, y)]['early'], ex['%s|%s' % (c, y)]['mid'],
                                                         ex['%s|%s' % (c, y)]['late'], ex['%s|%s' % (c, y)]['total'])
            for c in ('stair ascent', 'stair descent'))))
    return [
        '- A13 values beside DC5 (A13, descriptive, A7 B runs; quoted from exp_revision/failure/results/'
        'FAILURE_ANALYSIS.md section 3, "B minus" table; in brackets the share of the condition\'s total): ' +
        '; '.join(rows) + '. **Scale:** A13\'s values are the "%s", i.e. per frame and per joint over all rows of the '
        'condition, while DC5 here divides each third\'s dSSE by the rows of that third and sums over the three joints '
        '(3 times the pooled-MSE scale); the two sets of numbers are on different scales and are not compared '
        'numerically. A13 also compares other models (A7 B with G and A@B, A7 training; X2) than DC5 here (B with A, GB '
        'with G, subject-disjoint folds).' % a['excess_def'],
        '- A13 value beside DC5_Mz (quoted, FAILURE_ANALYSIS.md section 4, attribution shares, joints pooled): Mz share in '
        'stance, early third: stair ascent %s, stair descent %s. **Scale:** A13\'s attribution share is %s with the '
        'joints pooled; DC5_Mz here is the single-component share R_ij per joint (section 10 quantity 3); the two are '
        'different quantities and are not compared numerically.' % (
            a['mz']['stair ascent'], a['mz']['stair descent'], a['share_def']),
    ]


def odd_run_text(aux, short=False):
    """wrench-1 disclosure text (counts computed by load_aux.odd_run_rows; descriptive)."""
    od = (aux or {}).get('odd')
    head = ('Phase builder and implementation note 12: for an odd-length air_l run, scripts/w0_phases.py (frozen at code '
            'freeze 1) assigns the middle row to SS1 (run positions i < L_run / 2), while implementation note 12 says '
            '"For an odd-length `air_l` run the middle row is SS2."')
    if not isinstance(od, dict):
        return head + ' Count of the affected rows: %s.' % od
    bc = od['by_condition']
    cnt = '; '.join('%s %d of %d test rows (%s %%; %s %% of its SS1 + SS2 rows)' % (
        c, d['rows'], d['test_rows'], f(100.0 * d['rows'] / d['test_rows'], 2) if d['test_rows'] else 'n/a',
        f(100.0 * d['rows'] / (d['ss1'] + d['ss2']), 2) if d['ss1'] + d['ss2'] else 'n/a') for c, d in bc.items())
    if short:
        return ('SS1/SS2: the phase builder puts the middle row of an odd-length air_l run in SS1, against implementation '
                'note 12 (SS2); %d evaluated stair test rows are affected (%d over all conditions; counts per condition in section 10, "Disclosures '
                'added after the independent check"); phases.npz is not regenerated after unblinding.'
                % (sum(d['rows'] for c, d in bc.items() if c.startswith('stair')), sum(d['rows'] for d in bc.values())))
    return (head + ' Evaluated test rows that are such a middle row, and so sit in SS1 instead of SS2 in T7, T7b, F7 and '
            'HW5 (descriptive count, computed by this report generator with the frozen w0_phases functions from '
            'dataset_a7 frames, flags.npz air_l and the base children, and equal to data/phases.npz on every test row: '
            '%d mismatches; phases.npz sha256 %s): %s. Every other phase, the stance/swing aggregates, the contact thirds '
            'and HW2 (which pools SS1 and SS2) are not affected. data/phases.npz is not regenerated after unblinding '
            '(a regeneration would change evaluator inputs, which section 13 step 7 does not allow without a dated '
            'amendment); the SS1 and SS2 values are reported as computed.' % (
                od['mismatch_vs_phases_npz'], od['phases_sha256'][:16], cnt))


def section10_lines(ev, aux=None):
    reg = ev.get('register') or {}
    W = ev.get('wrench') or {}
    L = ['The A13 failure analysis (exp_revision/failure/results/FAILURE_ANALYSIS.md, descriptive, A7 B runs) is the A7 '
         'precedent. Bg is 3 x 6, so a 3-dimensional null-space part of w_hat never affects tau; the decomposition below is '
         'an arithmetic identity, and every explanation is a hypothesis (X11, X12).']
    higher = [c for c in ('S1', 'S2') if (reg.get(c) or {}).get('decision') == 'higher']
    words = {'lower': 'lower', 'higher': 'higher', 'nd': 'no detectable difference'}
    L.append('Stair readings: S1 %s, S2 %s.' % tuple(
        words.get((reg.get(c) or {}).get('decision'), 'not estimable') for c in ('S1', 'S2')))
    if W.get('note'):
        L.append(W['note'] + '.')
    fb = [c for c, v in (W.get('w0_fallback') or {}).items() if v]
    if fb:
        L.append('W0 below 90 %% for %s: stance phases use the five normalised-time bins there.' % ', '.join(fb))
    L.append(odd_run_text(aux, short=True))
    L.append('Excess MSE per row below is dSSE / n with the squared errors summed over hip, knee and ankle (3 times the '
             'pooled-MSE scale, implementation note 2), in (N m/kg)^2 per row.')
    L.append('')
    for k, v in sorted((W.get('hypotheses') or {}).items()):
        L.append('- %s (%s): %s (%s).' % (k, v.get('label', ''), v.get('reading', 'descriptive values'), hyp_values(k, v)))
    L.extend(a13_lines(aux))
    L.append('')
    return L, higher


def _yes(x):
    return 'n/a' if x is None else ('yes' if x else 'no')


def _amendment_lines(cost, meta, aux):
    """disclosures-7: amendments with both recorded UTC times when the two records differ."""
    am = cost.get('amendments') or ((aux or {}).get('unblind') or {}).get('amendments') or []
    hash_t = {}
    for ln in ((meta.get('prespec_record') or {}).get('lines') or []):
        m = re.match(r'#\s*Amendment (M\d+).*UTC (\S+)', ln)
        if m:
            hash_t[m.group(1)] = m.group(2)
    fr = (aux or {}).get('first_read')
    out = []
    for a in am:
        s = '%s (%s): UTC %s in the unblind record' % (a.get('id'), a.get('what'), a.get('utc'))
        h = hash_t.get(a.get('id'))
        if h and h != a.get('utc'):
            s += ('; the pre-spec hash record (prespec_sha256.txt) gives %s, the time the PRE_SPEC.md hash after the '
                  'amendment was recorded (two records of the same amendment)' % h)
        if fr:
            s += '; %s the first test read (%s)' % ('before' if max(a.get('utc') or '', h or '') < fr else 'NOT before', fr)
        out.append(s)
    return out


def disclosure_lines(ev, aux=None):
    """The section 14 bullets X1-X14 quoted in full from PRE_SPEC.md (disclosures-1, -2), with the record of this
    evaluation where X7 and X9 ask for it (K1a duplicate comparison; tier, waves, K events, K3 drops and kills, K4 flags,
    amendments with both UTC records, operational notes, removals before Holm, tied p, the pre-spec hash record), and the
    disclosures added after the independent check.  Every value is read from eval_matched.json or the records of
    load_aux."""
    aux = aux or {}
    meta = ev.get('meta') or {}
    cost = ev.get('costs') or {}
    fams = ev.get('families') or {}
    reg = ev.get('register') or {}
    out = ['Quoted in full from PRE_SPEC.md section 14 (the only change: the long form of the label is written "pre-spec", '
           'the form the report\'s wording rule allows); the record of this evaluation follows X7 and X9.', '']
    for xid, x in aux.get('x') or []:
        x = _despec(x)
        if xid == 'X7':
            k = meta.get('k1a')
            if k:
                g = k.get('gb_duplicate') or {}
                x += (' K1a record (validation only, %s): the two identical GB runs\' pred_val.npy bitwise equal: %s '
                      '(max absolute deviation %s); re-forward check (<= %s N m/kg): %s.' % (
                          os.path.basename(k.get('path') or 'k1a_check.json'), _yes(g.get('bitwise_equal')),
                          compact(g.get('max_abs_dev')), compact(k.get('tolerance')),
                          {True: 'PASS', False: 'FAIL'}.get(k.get('passed'), 'n/a')))
            else:
                x += ' K1a record: not available in this evaluation.'
        out.append('- ' + x)
        if xid == 'X9':
            out.append('  - tier %s; waves %s.' % (cost.get('tier'), compact(cost.get('waves'))))
            ke = {kk: vv for kk, vv in (cost.get('k_events') or {}).items()
                  if kk not in ('K5_max_checks', 'K5b_first_check')}
            out.append('  - K events (unblind record): %s. The K5 and K5b counts of the unblind record (seed-0 selected '
                       'runs) are in section 7 beside the evaluator\'s all-seeds counts, with the reason qualifier 4 is '
                       'or is not added.' % (compact(ke) if ke else 'none recorded'))
            k3 = {a: v for a, v in (meta.get('k3_failed_folds') or {}).items() if v}
            out.append('  - K3: failed folds %s; killed %s; K1b GB kill: %s.' % (
                compact(k3) if k3 else 'none', ', '.join(meta.get('killed') or []) or 'none',
                _yes(meta.get('k1b_gb_killed'))))
            k4 = cost.get('k4_flags')
            out.append('  - K4 flagged folds (reported as flagged, not rerun): %s.' % (compact(k4) if k4 else 'none'))
            am = _amendment_lines(cost, meta, aux)
            out.append('  - Amendments with UTC times: %s.' % ('; '.join(am) if am else
                                                             'none listed in the unblind record; the dated amendments of '
                                                             'the hash record below'))
            ops = ((aux.get('unblind') or {}).get('operational_notes')) or []
            out.append('  - Operational notes (unblind record, verbatim): %s.' % ('; '.join(ops) if ops else 'none'))
            split = []
            for w in cost.get('waves') or []:
                st = w.get('stages') or []
                if st in (['asp'], ['div']):
                    for fo in w.get('folds') or []:
                        split.append((fo, st[0], w.get('submitted_utc')))
            sf = sorted({fo for fo, _, _ in split if {s_ for g, s_, _ in split if g == fo} == {'asp', 'div'}})
            if sf:
                out.append('  - Wave list and implementation note 9 (one fold\'s ASP and diversity tasks form one wave): '
                           'for fold %s the ASP and diversity tasks appear as two entries (%s); this is the wave split of '
                           'the first operational note, with the K1 projection refused while ASP was queued and re-run '
                           'before the diversity submission (K1_projection above). Every other fold\'s ASP and diversity '
                           'tasks form one wave.' % (', '.join(str(x) for x in sf), '; '.join(
                               '%s %s' % (s_, t) for fo, s_, t in split if fo in sf)))
            rem = ['%s: %s (m = %s of %d, step 1 at %s %%)' % (
                fam, ', '.join(sorted(fm['removed'])), fm.get('m'), len(MC.FAMILIES[fam]),
                lv(fm.get('step1_level')) if fm.get('m') else 'n/a')
                for fam, fm in ((fam, fams.get(fam) or {}) for fam in FAMS) if fm.get('removed')]
            out.append('  - Removed before Holm: %s.' % ('; '.join(rem) if rem else 'none'))
            blocks = ['%s: %s at step %s (%s %%)' % (fam, ', '.join(b['members']), b['step'], lv(b['level']))
                      for fam in FAMS for b in ((fams.get(fam) or {}).get('tie_blocks') or [])]
            out.append('  - Tie blocks (tested at the strictest level of the block, Amendment M2 Q1): %s.'
                       % ('; '.join(blocks) if blocks else 'none'))
            dd = sorted(c for c, e in reg.items() if e.get('direction_disagreement'))
            out.append('  - Point estimate and CI disagree in direction (Amendment M2 Q2): %s.'
                       % (', '.join(dd) if dd else 'none'))
            rec = meta.get('prespec_record')
            if rec:
                parts = []
                for ln in rec.get('lines') or []:
                    if ln.startswith('#'):
                        parts.append(_despec(ln.lstrip('# ')))
                    else:
                        h = ln.split()
                        parts.append('%s %s' % (h[-1], h[0][:16]) if len(h) >= 2 else ln)
                out.append('  - Pre-spec hash record (%s; a local file, independently verifiable only if the user '
                           'forwarded the hash and the message is quoted): %s.' % (
                               os.path.basename(rec.get('path') or ''), '; '.join(parts)))
            else:
                out.append('  - Pre-spec hash record: not available in this evaluation.')
            out.append('  - Blinding record (unblind record UTC and sha256, first test read, code freeze 2 hashes): '
                       'section 11.')
    out.append('')
    out.append('**Disclosures added after the independent check** (%s; report text only, no number, reading or evaluator '
               'output changed):' % CHECK_ID)
    out.append('')
    out.append('- ' + odd_run_text(aux))
    out.append('- Section 10 "Cells" asks for the ramp and stair cells also by incline and step height in the figures. '
               'That breakdown of the section 10 quantities (wrench, decomposition, excess MSE per row by phase) was not '
               'produced: F6 and F7 show condition and phase only, and F1/F2 show pooled RMSE, not section 10 quantities. '
               'It is not added after unblinding.')
    out.append('- T8 and F10: ' + k1a_cost_note(aux, cost))
    out.append('- T2 robustness column: (a), (d) and (g) are at the contrast\'s Holm level, (e) at 95 % (labelled in each '
               'cell and in the T2 note).')
    return out


# --------------------------------------------------------------------------------------------- wording checks
def extra_checks(ev, text, statements, sec10, s_higher):
    hits = []
    for pat in EXTRA_FORBIDDEN:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            hits.append((pat, text[max(0, m.start() - 40):m.end() + 40]))
    inter = (ev.get('exploratory') or {}).get('(GB/G)/(B/A)|test_primary') or {}
    c = inter.get('ci95') or [None, None]
    excl = fin(c[0]) and fin(c[1]) and (c[1] < 1 or c[0] > 1)
    for pat in ONLY_WORDS:
        for m in re.finditer(pat, statements, flags=re.IGNORECASE):
            if not excl or 'exploratory' not in statements:
                hits.append((pat, statements[max(0, m.start() - 40):m.end() + 40]))
    if not s_higher:
        for m in re.finditer(FAIL_WORD, sec10, flags=re.IGNORECASE):
            hits.append((FAIL_WORD, sec10[max(0, m.start() - 40):m.end() + 40]))
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--eval', default=os.path.join(MC.BASE, 'results', 'eval_files', 'eval_matched.json'))
    ap.add_argument('--figures', default=os.path.join(MC.BASE, 'results', 'figures'))
    ap.add_argument('--out', default=os.path.join(MC.BASE, 'results', 'REPORT_matched.md'))
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    with open(a.eval) as fh:
        ev = json.load(fh)
    mode = (ev.get('meta') or {}).get('mode') or 'unknown'
    if mode != 'final' and _inside(a.out, os.path.join(MC.MATCHED, 'results')):
        print('REFUSED: a %s evaluation is never reported into exp_revision/matched/results (got --out %s)'
              % (mode, a.out), file=sys.stderr)
        return 2
    if os.path.exists(a.out) and not a.overwrite:
        print('REFUSED: %s exists (use --overwrite)' % a.out, file=sys.stderr)
        return 2
    fj = os.path.join(a.figures, 'figures.json')
    figs = json.load(open(fj)) if os.path.exists(fj) else None
    try:
        aux = load_aux(a.eval, a.figures)
        T = build_tables(ev, aux)
        lines = report_lines(ev, T, figs, aux)
    except Refuse as e:
        print('REFUSED: %s' % e, file=sys.stderr)
        return 3
    # section 10 block and 9.4 statements for the targeted scans
    sec10, s_higher = section10_lines(ev, aux)
    flat = list(lines)
    q = ev.get('question') or {}
    statements = ' '.join([(q.get('ramp_statement') or {}).get('text', '')] +
                          [s for v in (q.get('qualifiers') or {}).values() for s in v])
    text = '\n'.join(flat)
    tables_text = '\n'.join(T.md(n) + '\n' + T.csv(n) for n in T.t)
    hits = RC.scan(text + '\n' + tables_text)
    hits += extra_checks(ev, text + '\n' + tables_text, statements, '\n'.join(sec10), s_higher)
    if hits:
        print('REFUSED: generated text violates the wording rules (%d hits); nothing was written:\n%s' % (
            len(hits), '\n'.join('  %r: ...%s...' % h for h in hits[:40])), file=sys.stderr)
        return 3
    tdir = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'tables')
    for n in T.t:
        MC.write_text_atomic(os.path.join(tdir, '%s.csv' % n), T.csv(n), overwrite=a.overwrite)
        MC.write_text_atomic(os.path.join(tdir, '%s.md' % n), T.md(n), overwrite=a.overwrite)
    try:
        RC.write_checked(a.out, flat)
    except RC.Refuse as e:
        print('REFUSED: %s' % e, file=sys.stderr)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main())
