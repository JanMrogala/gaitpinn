#!/usr/bin/env python3
"""test_c9_configs.py - gate C9 (a)-(d), the config and assembly audit of the matched experiment (PRE_SPEC.md
section 12 C9 and "Gate order", 16.8, 16.14).

CLI
  test_c9_configs.py [--configs configs_matched] [--stages k1a,stage1] [--parts a,b,c,d] [--children data/folds]
      [--plan plan_final/plan_final.json] [--selection results/eval_files/selection.json] [--no-child-check]
      [--allow-partial-folds] [--skip-selftest | --selftest-only]
  1. Self-test (synthetic): the audit is run on config trees written by make_configs_matched.py into a temporary
     directory (real plan_final.json, synthetic folds.json, empty child dirs, a synthetic selection.json - no run
     output, no number of any run) and must PASS on correct trees (every stage, tiers T2 and T4, a K1b kill, a K3
     skip) and FAIL on each planted defect.
  2. Audit of the real tree for --stages and --parts (default: k1a,stage1 and a,c,d = the first-upload gate; later
     stages: run_gates.sh stage STAGE -> b,c,d).
  Exit 0 only if every check passes.  The audit reads configs only (no run output).

Checks (section 12 C9)
  (a) for every fold and pair (A,B), (A,D), (A,AS), (G,GB), (G,GD), (G,GS): the stage-1 config sets are identical
      except model/extra: the same config_ids (= the grid), and per config_id the same seed, child and every
      hparam resolved by models_matched.resolve_hparams_matched (val_every_rows, patience_checks, max_checks
      included) apart from 'extra'; K1a: the same check over the arms of one family at its first config.
  (b) stage2, asp and div configs use exactly the config_id of selection.json (ASP: AS's) and carry its sha256
      (also equal to the file's, to build.json's and to the write-once record selection.json.sha256); the file is
      results/eval_files/selection.json unless --selection names another (synthetic trees only), and it must be the
      final one (mode 'final', allow_missing false); seeds stage2 {1, 2}, asp {0, 1, 2}, div 1.
  (c) every run name parses with exactly one regex of 16.1 and of the stage's kind; file name, run_name, arm,
      fold, cell, seed, config_id, model, extra, hparams (re-derived here from the 16.1 grids and CADENCE), out
      (results_matched/<stage>/<run>, unique over every stage in the tree), dataset (data/folds/<child>, the
      child exists), experiment block (name, stage, write_wrench, plan_final_sha256, tier, created_utc).
  (d) run counts = the independently counted plan (352 / 176 / 33 / 264 + 9 K1a at T0 over 11 folds; the tier's,
      K1b's and K3's counts otherwise; a fold subset is FAIL unless --allow-partial-folds); every cfg in exactly
      one chunk, every chunk in exactly one submit.txt line, NPAR and -t of each line equal to its chunks' plan.csv
      values; -t re-derived from plan.csv sched_s by list scheduling x 1.10 rounded up to the minute; sched_s >=
      ceiling_s x 3/packing for NPAR 3; -t <= 72 h; chunks ordered by decreasing sched_s; one fold per chunk;
      NPAR 3 only for stage-1 MLP and diversity A/B tasks; MANIFEST.sha256 equal to the cfg files.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)   # python -I drops the script dir; the module under test lives one level up

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import matched_common as MC  # noqa: E402
import make_configs_matched as MK  # noqa: E402

MC.add_import_paths()
try:
    import models_matched as MM  # noqa: E402
    RESOLVE = MM.resolve_hparams_matched
    RESOLVE_SRC = 'models_matched.resolve_hparams_matched'
except Exception as _e:  # noqa: BLE001  (module of another implementer not yet available: minimal stand-in)
    _MLP_DEF = {'wd': 1e-5, 'batch': 4096, 'patience': 10, 'max_epochs': 60}
    _TCN_DEF = {'kernel': 5, 'window': 201, 'wd': 1e-5, 'batch': 1024, 'patience': 10, 'max_epochs': 60,
                'tile_len': 64}

    def RESOLVE(name, hp):  # noqa: N802
        out = dict(_TCN_DEF if name in ('G', 'GB') else _MLP_DEF)
        out.update(hp)
        return out
    RESOLVE_SRC = 'stand-in (models_matched not importable: %s)' % type(_e).__name__

PAIRS = (('A', 'B'), ('A', 'D'), ('A', 'AS'), ('G', 'GB'), ('G', 'GD'), ('G', 'GS'))
STAGE_KIND = {'k1a': 'k1a', 'stage1': 'main', 'stage2': 'main', 'asp': 'main', 'div': 'div'}
SEEDS = {'k1a': {0}, 'stage1': {0}, 'stage2': {1, 2}, 'asp': {0, 1, 2}, 'div': {1}}
FULL_T0 = {'k1a': 9, 'stage1': 352, 'stage2': 176, 'asp': 33, 'div': 264}
SUBMIT_RE = re.compile(r'^sbatch -t (?P<t>\S+) --array=(?P<arr>[0-9,\-]+) --export=ALL,CFGROOT=configs_matched/'
                       r'(?P<stage>[a-z0-9]+),NPAR=(?P<npar>\d+) scripts_matched/lumi/stage_matched\.sbatch'
                       r'(?:\s+#.*)?$')
ISO_RE = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')
DEFAULT_SELECTION = os.path.join(MC.BASE, 'results', 'eval_files', 'selection.json')


def _write_sel(path, sel):
    """A synthetic selection file and its sha256 record (as select_matched.py writes them)."""
    with open(path, 'w') as f:
        json.dump(sel, f)
    with open(path + '.sha256', 'w') as f:
        f.write('%s  %s\n# synthetic record\n' % (MC.sha256_file(path), os.path.basename(path)))


# ---------------------------------------------------------------- independent helpers
def hms_to_s(t):
    d = 0
    if '-' in t:
        a, t = t.split('-', 1)
        d = int(a)
    h, m, s = (int(x) for x in t.split(':'))
    return d * 86400 + h * 3600 + m * 60 + s


def expand(arr):
    out = []
    for tok in arr.split(','):
        if '-' in tok:
            a, b = tok.split('-')
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def makespan(times, slots):
    h = [0.0] * slots
    for t in sorted(times, reverse=True):
        heapq.heappush(h, heapq.heappop(h) + t)
    return max(h)


def expected_hparams(arm, cid, stage):
    a = 'GB' if arm == 'GBdup' else arm
    grid = MC.MLP_GRID if MC.ARM_KIND[a] == 'MLP' else MC.TCN_GRID
    hp = dict(dict(grid)[cid])
    hp.update(MC.CADENCE_K1A if stage == 'k1a' else MC.CADENCE)
    if MC.ARM_TRAINER[a][1] != 'none' and a != 'D':
        hp['extra'] = MC.ARM_TRAINER[a][1]
    return hp


def selection_usable(sel, fold, arm):
    e = (sel.get('folds', {}).get('%02d' % fold) or {}).get('AS' if arm == 'ASP' else arm) or {}
    return e.get('config_id') if e.get('status') == 'usable' else None


def expected_count(stage, folds, tier, k1b, sel):
    """Independent run count of a stage (not using make_configs_matched)."""
    ti = ('T0', 'T1', 'T2', 'T3', 'T4').index(tier)
    if stage == 'k1a':
        return 9
    n = 0
    for f in folds:
        if stage == 'stage1':
            n += 4 * 8 - (4 if (k1b and f != 0) else 0)
        elif stage == 'stage2':
            for arm in MC.ARMS_TUNED:
                if (arm == 'GB' and k1b) or (arm == 'GS' and ti >= 4):
                    continue
                if selection_usable(sel, f, arm):
                    n += 2
        elif stage == 'asp':
            if ti == 0 and selection_usable(sel, f, 'AS'):
                n += 3
        elif stage == 'div':
            for arm in ('A', 'B', 'G', 'GB'):
                if not selection_usable(sel, f, arm):
                    continue
                if arm in ('G', 'GB'):
                    n += 0 if (k1b or ti >= 3) else (2 if ti == 2 else 6)
                else:
                    n += 6
    return n


# ---------------------------------------------------------------- tree loading
def load_stage(root, stage):
    d = os.path.join(root, stage)
    with open(os.path.join(d, 'build.json')) as f:
        build = json.load(f)
    cfgs = {}
    for fn in sorted(os.listdir(os.path.join(d, 'cfg'))):
        with open(os.path.join(d, 'cfg', fn)) as f:
            cfgs[fn] = json.load(f)
    chunks = {}
    for fn in sorted(os.listdir(os.path.join(d, 'chunks'))):
        m = re.match(r'^chunk_(\d{3})\.txt$', fn)
        if not m:
            chunks[fn] = None
            continue
        with open(os.path.join(d, 'chunks', fn)) as f:
            chunks[int(m.group(1))] = [ln.strip() for ln in f if ln.strip()]
    with open(os.path.join(d, 'plan.csv')) as f:
        plan_rows = list(csv.DictReader(f))
    with open(os.path.join(d, 'submit.txt')) as f:
        submit = [ln.rstrip('\n') for ln in f]
    with open(os.path.join(d, 'MANIFEST.sha256')) as f:
        manifest = [ln.rstrip('\n') for ln in f if ln.strip()]
    return dict(dir=d, build=build, cfgs=cfgs, chunks=chunks, plan=plan_rows, submit=submit, manifest=manifest)


class Report(object):
    def __init__(self):
        self.lines = []
        self.ok = True

    def add(self, ok, what):
        self.lines.append('%s %s' % ('PASS' if ok else 'FAIL', what))
        self.ok = self.ok and bool(ok)

    def errs(self, part, stage, errors, limit=8):
        if errors:
            self.add(False, 'C9(%s) %s: %d problem(s): %s' % (part, stage, len(errors), '; '.join(errors[:limit])))
        else:
            self.add(True, 'C9(%s) %s' % (part, stage))


# ---------------------------------------------------------------- the four parts
def part_a(T, stage):
    errs = []
    by = {}
    for fn, c in T['cfgs'].items():
        by.setdefault((c['experiment']['fold'], c['arm']), {})[c['config_id']] = c
    k1b = T['build'].get('k1b_kill')
    if stage == 'k1a':
        for fam in (('A', 'B', 'D', 'AS'), ('G', 'GB', 'GBdup', 'GD', 'GS')):
            ref = None
            for arm in fam:
                cs = by.get((0, arm), {})
                if len(cs) != 1:
                    errs.append('k1a arm %s has %d configs' % (arm, len(cs)))
                    continue
                c = list(cs.values())[0]
                r = RESOLVE(c['model'], c['hparams'])
                r.pop('extra', None)
                key = (c['config_id'], c['seed'], c['dataset'], json.dumps(r, sort_keys=True))
                if ref is None:
                    ref = (arm, key)
                elif key != ref[1]:
                    errs.append('k1a %s differs from %s beyond model/extra' % (arm, ref[0]))
        return errs
    if stage != 'stage1':
        return ['part (a) applies to k1a and stage1 only']
    grid_ids = {'MLP': {c for c, _ in MC.MLP_GRID}, 'TCN': {c for c, _ in MC.TCN_GRID}}
    for f in T['build']['folds']:
        for x, y in PAIRS:
            if k1b and f != 0 and 'GB' in (x, y):
                if by.get((f, 'GB')):
                    errs.append('fold %d: GB configs present after a K1b kill' % f)
                continue
            cx, cy = by.get((f, x), {}), by.get((f, y), {})
            want = grid_ids[MC.ARM_KIND[x]]
            if set(cx) != want or set(cy) != want:
                errs.append('fold %d pair (%s,%s): config sets %s / %s, grid %s'
                            % (f, x, y, sorted(cx), sorted(cy), sorted(want)))
                continue
            for cid in sorted(want):
                a, b = cx[cid], cy[cid]
                ra, rb = RESOLVE(a['model'], a['hparams']), RESOLVE(b['model'], b['hparams'])
                ra.pop('extra', None)
                rb.pop('extra', None)
                if ra != rb:
                    diff = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
                    errs.append('fold %d %s/%s %s: resolved hparams differ in %s' % (f, x, y, cid, diff))
                for k in ('val_every_rows', 'patience_checks', 'max_checks'):
                    if ra.get(k) != MC.CADENCE[k]:
                        errs.append('fold %d %s %s: %s %r' % (f, x, cid, k, ra.get(k)))
                if a['seed'] != b['seed'] or a['dataset'] != b['dataset'] or a['config_id'] != b['config_id']:
                    errs.append('fold %d %s/%s %s: seed/dataset/config_id differ' % (f, x, y, cid))
    return errs


def part_b(T, stage, sel_path):
    errs = []
    if stage not in ('stage2', 'asp', 'div'):
        return ['part (b) applies to stage2, asp and div only']
    if not sel_path or not os.path.exists(sel_path):
        return ['selection file %r missing' % sel_path]
    sha = MC.sha256_file(sel_path)
    with open(sel_path) as f:
        sel = json.load(f)
    rec = sel_path + '.sha256'
    rec_sha = None
    if os.path.exists(rec):
        with open(rec) as f:
            rec_sha = next((ln.split()[0] for ln in f if ln.strip() and not ln.startswith('#')), None)
    if rec_sha is None:
        errs.append('no sha256 record %s (select_matched.py writes it once with selection.json)' % rec)
    elif rec_sha != sha:
        errs.append('selection file sha256 differs from its record %s' % rec)
    if sel.get('mode') != 'final' or sel.get('allow_missing'):
        errs.append('selection mode %r, allow_missing %r (the final write-once selection.json is required)'
                    % (sel.get('mode'), sel.get('allow_missing')))
    if T['build'].get('selection_sha256') != sha:
        errs.append('build.json selection_sha256 differs from the file')
    for fn, c in sorted(T['cfgs'].items()):
        e = c['experiment']
        if e.get('selection_sha256') != sha:
            errs.append('%s: selection_sha256 differs' % fn)
        want = selection_usable(sel, e['fold'], c['arm'])
        if want is None or c['config_id'] != want:
            errs.append('%s: config_id %s, selection %s' % (fn, c['config_id'], want))
        if c['seed'] not in SEEDS[stage]:
            errs.append('%s: seed %s' % (fn, c['seed']))
    return errs


def part_c(T, stage, children, plan_sha, all_outs):
    errs = []
    kind = STAGE_KIND[stage]
    build = T['build']
    for fn, c in sorted(T['cfgs'].items()):
        name = fn[:-5] if fn.endswith('.json') else fn
        try:
            p = MC.parse_run_name(name)
        except ValueError as ex:
            errs.append(str(ex))
            continue
        if p['kind'] != kind:
            errs.append('%s: kind %s in stage %s' % (fn, p['kind'], stage))
        e = c.get('experiment') or {}
        arm = p['arm']
        a = 'GB' if arm == 'GBdup' else arm
        checks = [
            (c.get('run_name') == name, 'run_name'), (c.get('arm') == arm, 'arm'), (e.get('arm') == arm, 'exp.arm'),
            (c.get('config_id') == p['cfg'], 'config_id'), (c.get('seed') == p['seed'] == e.get('seed'), 'seed'),
            (e.get('fold') == p['fold'], 'fold'), (e.get('cell') == p['cell'], 'cell'),
            (e.get('stage') == stage, 'stage'), (e.get('name') == 'matched-1', 'experiment name'),
            (c.get('model') == MC.ARM_TRAINER[a][0], 'model'),
            (c.get('hparams') == expected_hparams(arm, p['cfg'], stage), 'hparams'),
            (c.get('out') == 'results_matched/%s/%s' % (stage, name), 'out'),
            (c.get('dataset') == 'data/folds/%s' % p['child'], 'dataset'),
            (e.get('write_wrench') == (stage in ('stage1', 'stage2') and a in ('B', 'GB')), 'write_wrench'),
            (e.get('plan_final_sha256') == plan_sha, 'plan_final_sha256'),
            (e.get('tier') == build.get('tier'), 'tier'), (bool(e.get('k1b_kill')) == bool(build.get('k1b_kill')),
                                                           'k1b_kill'),
            (bool(ISO_RE.match(str(e.get('created_utc')))) and e.get('created_utc') == build.get('created_utc'),
             'created_utc'),
            (c.get('seed') in SEEDS[stage], 'seed set'),
        ]
        bad = [w for ok, w in checks if not ok]
        if bad:
            errs.append('%s: %s' % (fn, ', '.join(bad)))
        out = c.get('out')
        if out in all_outs and all_outs[out] != (stage, fn):
            errs.append('%s: out %s also used by %s' % (fn, out, all_outs[out]))
        all_outs.setdefault(out, (stage, fn))
        if children is not None and not os.path.isdir(os.path.join(children, p['child'])):
            errs.append('%s: child %s does not exist' % (fn, p['child']))
    return errs


def part_d(T, stage, plan, sel, allow_partial):
    errs = []
    build = T['build']
    folds = build['folds']
    packing = float(plan['measured']['mlp_packing_npar3'])
    n_exp = expected_count(stage, folds, build['tier'], build.get('k1b_kill'), sel or {})
    if len(T['cfgs']) != n_exp:
        errs.append('%d configs, expected %d' % (len(T['cfgs']), n_exp))
    full = stage == 'k1a' or sorted(folds) == list(range(MC.N_FOLDS))
    if not full and not allow_partial:
        errs.append('only folds %s generated (the gate needs all 11)' % folds)
    if full and build['tier'] == 'T0' and not build.get('k1b_kill') and stage in ('k1a', 'stage1'):
        if len(T['cfgs']) != FULL_T0[stage]:
            errs.append('%d configs, plan total %d' % (len(T['cfgs']), FULL_T0[stage]))
    if any(k is None for k in T['chunks']):
        errs.append('unexpected file in chunks/')
    # cfgs in exactly one chunk
    seen = {}
    for ch, paths in T['chunks'].items():
        if ch is None:
            continue
        if not paths:
            errs.append('chunk %d is empty' % ch)
        for pth in paths:
            m = re.match(r'^configs_matched/%s/cfg/([^/]+\.json)$' % stage, pth)
            if not m or m.group(1) not in T['cfgs']:
                errs.append('chunk %d: bad path %s' % (ch, pth))
                continue
            seen.setdefault(m.group(1), []).append(ch)
    for fn in T['cfgs']:
        if len(seen.get(fn, [])) != 1:
            errs.append('%s in %d chunks' % (fn, len(seen.get(fn, []))))
    # plan.csv agrees with chunks
    rows = {r['run_name']: r for r in T['plan']}
    if set(rows) != {fn[:-5] for fn in T['cfgs']}:
        errs.append('plan.csv run set differs from cfg/')
    chunk_meta = {}
    for ch, paths in T['chunks'].items():
        if ch is None:
            continue
        rs = [rows.get(os.path.basename(p)[:-5]) for p in paths]
        if any(r is None for r in rs):
            continue
        if any(int(r['chunk']) != ch for r in rs):
            errs.append('chunk %d: plan.csv chunk column differs' % ch)
        npars = {int(r['npar']) for r in rs}
        tls = {int(r['timelimit_s']) for r in rs}
        fl = {int(r['fold']) for r in rs}
        tasks = {r['task'] for r in rs}
        if len(npars) != 1 or len(tls) != 1 or len(fl) != 1 or len(tasks) != 1:
            errs.append('chunk %d mixes npar/-t/fold/task' % ch)
            continue
        npar, tl, task = npars.pop(), tls.pop(), tasks.pop()
        allowed3 = (stage == 'stage1' and task == 'MLP') or (stage == 'div' and task in ('A', 'B'))
        if (npar == 3) != allowed3 or npar not in (1, 3):
            errs.append('chunk %d (%s): NPAR %d' % (ch, task, npar))
        sched = [float(r['sched_s']) for r in rs]
        slow = 3.0 / packing if npar == 3 else 1.0
        for r in rs:
            if float(r['sched_s']) + 1e-3 < float(r['ceiling_s']) * slow:
                errs.append('chunk %d %s: sched_s below ceiling x slowdown' % (ch, r['run_name']))
        if any(sched[i] < sched[i + 1] for i in range(len(sched) - 1)):
            errs.append('chunk %d: runs not in decreasing scheduled seconds' % ch)
        t_re = int(math.ceil(round(makespan(sched, npar) * 1.10, 6) / 60.0) * 60)
        if t_re != tl:
            errs.append('chunk %d: -t %d, list scheduling gives %d' % (ch, tl, t_re))
        if tl > 72 * 3600:
            errs.append('chunk %d: -t above 72 h' % ch)
        chunk_meta[ch] = (npar, tl)
    # submit.txt
    in_lines = {}
    for ln in T['submit']:
        if not ln.strip() or ln.lstrip().startswith('#'):
            continue
        m = SUBMIT_RE.match(ln)
        if not m or m.group('stage') != stage:
            errs.append('submit.txt line not in the 16.8 form: %s' % ln[:120])
            continue
        t, npar = hms_to_s(m.group('t')), int(m.group('npar'))
        for ch in expand(m.group('arr')):
            in_lines[ch] = in_lines.get(ch, 0) + 1
            if ch not in chunk_meta:
                errs.append('submit.txt names chunk %d without a chunk file' % ch)
                continue
            if chunk_meta[ch] != (npar, t):
                errs.append('chunk %d: line NPAR/-t %s, chunk %s' % (ch, (npar, t), chunk_meta[ch]))
    for ch in chunk_meta:
        if in_lines.get(ch, 0) != 1:
            errs.append('chunk %d in %d submit.txt lines' % (ch, in_lines.get(ch, 0)))
    # manifest
    man = {}
    for ln in T['manifest']:
        h, p = ln.split('  ', 1)
        man[p] = h
    want = {'cfg/%s' % fn: MC.sha256_file(os.path.join(T['dir'], 'cfg', fn)) for fn in T['cfgs']}
    if man != want:
        errs.append('MANIFEST.sha256 differs from the cfg files (%d entries, %d files)' % (len(man), len(want)))
    return errs


def audit(root, stages, parts, children, plan_path, sel_path=None, allow_partial=False):
    """Report of C9 on a config tree.  children None skips the child-existence check."""
    rep = Report()
    with open(plan_path) as f:
        plan = json.load(f)
    plan_sha = MC.sha256_file(plan_path)
    all_outs = {}
    present = [s for s in MK.STAGES if os.path.isdir(os.path.join(root, s))]
    trees = {}
    for s in present:
        try:
            trees[s] = load_stage(root, s)
        except (OSError, ValueError) as ex:
            if s in stages:
                rep.add(False, 'C9 %s: tree unreadable: %s' % (s, ex))
    # out uniqueness over every stage in the tree (c)
    if 'c' in parts:
        for s in present:
            if s in trees and s not in stages:
                part_c(trees[s], s, None, plan_sha, all_outs)
    for s in stages:
        if s not in trees:
            rep.add(False, 'C9 %s: no stage directory %s' % (s, os.path.join(root, s)))
            continue
        T = trees[s]
        # C9(b) is tied to the one write-once results/eval_files/selection.json (review OPS-2), never to whichever file
        # build.json names
        sp = sel_path or DEFAULT_SELECTION
        sel = None
        if sp and os.path.exists(sp):
            with open(sp) as f:
                sel = json.load(f)
        if 'a' in parts and s in ('k1a', 'stage1'):
            rep.errs('a', s, part_a(T, s))
        if 'b' in parts and s in ('stage2', 'asp', 'div'):
            rep.errs('b', s, part_b(T, s, sp))
        if 'c' in parts:
            rep.errs('c', s, part_c(T, s, children, plan_sha, all_outs))
        if 'd' in parts:
            if s in ('stage2', 'asp', 'div') and sel is None:
                rep.add(False, 'C9(d) %s: no selection file to count against' % s)
            else:
                rep.errs('d', s, part_d(T, s, plan, sel, allow_partial))
    return rep


# ---------------------------------------------------------------- self-test on synthetic trees
def _gen(root, stage, plan_path, folds_path, folds=None, sel=None, tier='T0', k1b=False, created='2026-11-06T21:00:00Z'):
    argv = ['--stage', stage, '--folds', folds_path, '--plan', plan_path, '--out', root, '--tier', tier,
            '--created', created, '--overwrite']
    if folds is not None:
        argv += ['--fold-list', ','.join(str(f) for f in folds)]
    if sel:
        argv += ['--selection', sel]
    if k1b:
        argv += ['--k1b-kill']
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        MK.main(argv)


def _rewrite_manifest(stage_dir):
    shas = {'cfg/%s' % fn: MC.sha256_file(os.path.join(stage_dir, 'cfg', fn))
            for fn in os.listdir(os.path.join(stage_dir, 'cfg'))}
    with open(os.path.join(stage_dir, 'MANIFEST.sha256'), 'w') as f:
        f.write(MK.render_manifest(shas))


def selftest(plan_path):
    out = []

    def ok(cond, what):
        out.append(('PASS ' if cond else 'FAIL ') + what)
        return cond

    td = tempfile.mkdtemp(prefix='c9selftest_')
    try:
        folds_path = os.path.join(td, 'folds.json')
        with open(folds_path, 'w') as f:
            json.dump({'version': 'matched-1', 'folds': [{'fold': i} for i in range(MC.N_FOLDS)]}, f)
        children = os.path.join(td, 'children')
        for fo in range(MC.N_FOLDS):
            os.makedirs(os.path.join(children, MC.child_name(fo)))
            for c in MC.DIV_CELLS:
                os.makedirs(os.path.join(children, MC.child_name(fo, c)))
        sel = {'version': 'synthetic', 'mode': 'final', 'allow_missing': False, 'k1b_kill': False, 'folds': {}}
        for fo in range(MC.N_FOLDS):
            sel['folds']['%02d' % fo] = {a: {'config_id': MC.grid_of(a)[(fo + i) % 4][0], 'status': 'usable'}
                                         for i, a in enumerate(MC.ARMS_TUNED)}
        sel_path = os.path.join(td, 'selection.json')
        _write_sel(sel_path, sel)
        sel_kb = copy.deepcopy(sel)
        sel_kb['k1b_kill'] = True
        for fo in range(1, MC.N_FOLDS):
            sel_kb['folds']['%02d' % fo]['GB'] = {'config_id': None, 'status': 'not_run'}
        sel_kb_path = os.path.join(td, 'selection_k1b.json')
        _write_sel(sel_kb_path, sel_kb)
        root = os.path.join(td, 'cfg')
        for st in MK.STAGES:
            _gen(root, st, plan_path, folds_path, sel=sel_path if st in ('stage2', 'asp', 'div') else None)
        rep = audit(root, list(MK.STAGES), 'abcd', children, plan_path, sel_path)
        ok(rep.ok, 'clean T0 tree, all stages and parts (%s)' % '; '.join(x for x in rep.lines if x.startswith('FAIL')))
        counts = {st: len(os.listdir(os.path.join(root, st, 'cfg'))) for st in MK.STAGES}
        ok(counts == FULL_T0, 'T0 totals 9 / 352 / 176 / 33 / 264: %s' % counts)

        # tiers, K1b and a K3 skip
        r2 = os.path.join(td, 'cfg_t')
        _gen(r2, 'div', plan_path, folds_path, sel=sel_path, tier='T2')
        _gen(r2, 'stage2', plan_path, folds_path, sel=sel_path, tier='T4')
        rep = audit(r2, ['div', 'stage2'], 'bcd', children, plan_path, sel_path)
        n = {st: len(os.listdir(os.path.join(r2, st, 'cfg'))) for st in ('div', 'stage2')}
        ok(rep.ok and n == {'div': 176, 'stage2': 154}, 'tier T2 div 176, T4 stage2 154 (%s)' % n)
        r3 = os.path.join(td, 'cfg_k')
        _gen(r3, 'stage1', plan_path, folds_path, k1b=True)
        _gen(r3, 'stage2', plan_path, folds_path, sel=sel_kb_path, k1b=True)
        _gen(r3, 'div', plan_path, folds_path, sel=sel_kb_path, k1b=True)
        rep = audit(r3, ['stage1', 'stage2', 'div'], 'abcd', children, plan_path, sel_kb_path)
        n = {st: len(os.listdir(os.path.join(r3, st, 'cfg'))) for st in ('stage1', 'stage2', 'div')}
        ok(rep.ok and n == {'stage1': 312, 'stage2': 154, 'div': 132}, 'K1b kill stage1 312, stage2 154, div 132 (%s)' % n)
        sel_k3 = copy.deepcopy(sel)
        sel_k3['folds']['04']['GD'] = {'config_id': None, 'status': 'failed'}
        sk = os.path.join(td, 'selection_k3.json')
        _write_sel(sk, sel_k3)
        r4 = os.path.join(td, 'cfg_k3')
        _gen(r4, 'stage2', plan_path, folds_path, sel=sk)
        rep = audit(r4, ['stage2'], 'bcd', children, plan_path, sk)
        ok(rep.ok and len(os.listdir(os.path.join(r4, 'stage2', 'cfg'))) == 174, 'K3 skip: stage2 174 runs')
        # pilot subset and byte-identical regeneration
        r5 = os.path.join(td, 'cfg_p')
        _gen(r5, 'stage1', plan_path, folds_path, folds=[0])
        rep = audit(r5, ['stage1'], 'acd', children, plan_path)
        ok(not rep.ok, 'fold subset FAILs (d) without --allow-partial-folds')
        rep = audit(r5, ['stage1'], 'acd', children, plan_path, allow_partial=True)
        ok(rep.ok and len(os.listdir(os.path.join(r5, 'stage1', 'cfg'))) == 32, 'pilot fold 0: 32 runs pass')
        same = all(open(os.path.join(r5, 'stage1', 'cfg', fn), 'rb').read()
                   == open(os.path.join(root, 'stage1', 'cfg', fn), 'rb').read()
                   for fn in os.listdir(os.path.join(r5, 'stage1', 'cfg')))
        ch0 = open(os.path.join(r5, 'stage1', 'chunks', 'chunk_000.txt')).read() == \
            open(os.path.join(root, 'stage1', 'chunks', 'chunk_000.txt')).read()
        ok(same and ch0, 'pilot cfg and chunk files byte-identical to the full stage-1 generation')

        # planted defects: each must FAIL the named part
        def mutate(name, stages, parts, fn, sp=sel_path, chk=children):
            r = os.path.join(td, 'm_' + name)
            shutil.copytree(root, r)
            fn(r)
            rep_ = audit(r, stages, parts, chk, plan_path, sp)
            bad = [x for x in rep_.lines if x.startswith('FAIL')]
            ok(bool(bad) and all(any('C9(%s)' % p in x for x in bad) for p in parts),
               'planted defect %s detected by %s' % (name, parts))

        def edit_cfg(r, stage, fn, f_):
            p = os.path.join(r, stage, 'cfg', fn)
            c = json.load(open(p))
            f_(c)
            with open(p, 'w') as fh:
                json.dump(c, fh, sort_keys=True, indent=1)
            _rewrite_manifest(os.path.join(r, stage))

        mutate('lr_B', ['stage1'], 'a', lambda r: edit_cfg(r, 'stage1', 'f03_B_h256_d4_lr1e-3_s0.json',
                                                           lambda c: c['hparams'].update(lr=3e-4)))
        mutate('cadence_GS', ['stage1'], 'a', lambda r: edit_cfg(r, 'stage1', 'f05_GS_c128_L4_lr3e-4_s0.json',
                                                                lambda c: c['hparams'].update(patience_checks=30)))

        def drop_gd(r):
            os.remove(os.path.join(r, 'stage1', 'cfg', 'f02_GD_c64_L4_lr3e-4_s0.json'))
            p = os.path.join(r, 'stage1', 'chunks', 'chunk_013.txt')
            lines = [x for x in open(p) if 'f02_GD_c64_L4_lr3e-4_s0' not in x]
            open(p, 'w').write(''.join(lines))
            _rewrite_manifest(os.path.join(r, 'stage1'))
        mutate('missing_partner', ['stage1'], 'ad', drop_gd)

        def dup_line(r):
            p = os.path.join(r, 'stage1', 'submit.txt')
            ls = open(p).read().splitlines()
            ls.append([x for x in ls if x.startswith('sbatch')][0])
            open(p, 'w').write('\n'.join(ls) + '\n')
        mutate('chunk_in_two_lines', ['stage1'], 'd', dup_line)

        def wrong_t(r):
            p = os.path.join(r, 'stage1', 'submit.txt')
            s = open(p).read().replace('sbatch -t 02:17:00 --array=6 ', 'sbatch -t 02:00:00 --array=6 ', 1)
            open(p, 'w').write(s)
        mutate('wrong_t', ['stage1'], 'd', wrong_t)

        def bad_name(r):
            d = os.path.join(r, 'stage1', 'cfg')
            os.rename(os.path.join(d, 'f01_A_h256_d3_lr1e-3_s0.json'), os.path.join(d, 'f01_A_h256_d3_lr3e-4_s0.json'))
        mutate('bad_run_name', ['stage1'], 'c', bad_name)

        chk2 = os.path.join(td, 'children_missing')
        shutil.copytree(children, chk2)
        os.rmdir(os.path.join(chk2, 'f07'))
        mutate('missing_child', ['stage1'], 'c', lambda r: None, chk=chk2)
        mutate('config_not_selected', ['stage2'], 'b', lambda r: edit_cfg(
            r, 'stage2', 'f06_B_%s_s1.json' % sel['folds']['06']['B']['config_id'],
            lambda c: c.update(config_id='h512_d4_lr1e-3' if c['config_id'] != 'h512_d4_lr1e-3' else 'h256_d3_lr1e-3')))
        sel_alt = os.path.join(td, 'selection_alt.json')
        _write_sel(sel_alt, dict(sel, version='other'))
        mutate('selection_sha', ['div'], 'b', lambda r: None, sp=sel_alt)
        # the selection must be the write-once final selection.json with its sha256 record (review OPS-2)
        sel_norec = os.path.join(td, 'selection_norec.json')
        shutil.copy(sel_path, sel_norec)
        mutate('selection_without_record', ['stage2'], 'b', lambda r: None, sp=sel_norec)
        sel_badrec = os.path.join(td, 'selection_badrec.json')
        shutil.copy(sel_path, sel_badrec)
        with open(sel_badrec + '.sha256', 'w') as f:
            f.write('%s  selection_badrec.json\n' % ('0' * 64))
        mutate('selection_record_differs', ['asp'], 'b', lambda r: None, sp=sel_badrec)
        refused = []
        for label, edit in (('pilot mode', lambda d: d.update(mode='pilot')),
                            ('a missing fold', lambda d: d['folds'].pop('05')),
                            ('allow_missing', lambda d: d.update(allow_missing=True)),
                            ('a missing arm status', lambda d: d['folds']['03']['GD'].update(status='missing')),
                            ('k1b_kill without --k1b-kill', lambda d: d.update(k1b_kill=True))):
            bad = copy.deepcopy(sel)
            edit(bad)
            bp = os.path.join(td, 'selection_bad.json')
            _write_sel(bp, bad)
            try:
                _gen(os.path.join(td, 'cfg_bad'), 'stage2', plan_path, folds_path, sel=bp)
                refused.append((label, False))
            except SystemExit:
                refused.append((label, True))
        ok(all(x for _, x in refused), 'make_configs_matched refuses a selection with %s'
           % ', '.join(lbl for lbl, x in refused if x) + ('' if all(x for _, x in refused)
                                                         else ' (NOT refused: %s)' % [lbl for lbl, x in refused if not x]))
        try:
            _gen(os.path.join(td, 'cfg_bad'), 'stage2', plan_path, folds_path, sel=sel_norec)
            ok(False, 'make_configs_matched refuses a selection without its sha256 record')
        except SystemExit:
            ok(True, 'make_configs_matched refuses a selection without its sha256 record')

        def cfg_byte(r):
            p = os.path.join(r, 'k1a', 'cfg', 'k1a_A_h256_d3_lr1e-3_s0.json')
            open(p, 'a').write(' ')
        mutate('manifest', ['k1a'], 'd', cfg_byte)

        def reorder(r):
            p = os.path.join(r, 'stage1', 'chunks', 'chunk_000.txt')
            ls = open(p).read().splitlines()
            open(p, 'w').write('\n'.join(ls[::-1]) + '\n')
        mutate('chunk_order', ['stage1'], 'd', reorder)
        mutate('wrong_extra', ['stage1'], 'c', lambda r: edit_cfg(r, 'stage1', 'f00_AS_h256_d3_lr1e-3_s0.json',
                                                                 lambda c: c['hparams'].update(extra='segperm')))
        mutate('shared_out', ['asp'], 'c', lambda r: edit_cfg(
            r, 'asp', 'f00_ASP_%s_s0.json' % sel['folds']['00']['AS']['config_id'],
            lambda c: c.update(out='results_matched/stage1/f00_A_h256_d3_lr1e-3_s0')))
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='Gate C9 (a)-(d) (PRE_SPEC.md 12): self-test, then the real config tree.')
    ap.add_argument('--configs', default=os.path.join(MC.BASE, 'configs_matched'))
    ap.add_argument('--stages', default='k1a,stage1')
    ap.add_argument('--parts', default='a,c,d')
    ap.add_argument('--children', default=os.path.join(MC.BASE, 'data', 'folds'))
    ap.add_argument('--plan', default=os.path.join(MC.BASE, 'plan_final', 'plan_final.json'))
    ap.add_argument('--selection', default=None)
    ap.add_argument('--no-child-check', action='store_true')
    ap.add_argument('--allow-partial-folds', action='store_true')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--skip-selftest', action='store_true')
    g.add_argument('--selftest-only', action='store_true')
    a = ap.parse_args(argv)
    print('resolver: %s' % RESOLVE_SRC)
    allok = True
    if not a.skip_selftest:
        lines = selftest(MK.resolve(a.plan))
        print('\n'.join('selftest ' + x for x in lines))
        allok = all(x.startswith('PASS') for x in lines)
    if not a.selftest_only:
        stages = [s for s in a.stages.split(',') if s]
        bad = [s for s in stages if s not in MK.STAGES]
        if bad:
            raise SystemExit('unknown stages %s' % bad)
        parts = ''.join(p for p in a.parts.replace(',', '') if p in 'abcd')
        sel = MK.resolve(a.selection) if a.selection else None
        rep = audit(MK.resolve(a.configs), stages, parts, None if a.no_child_check else MK.resolve(a.children),
                    MK.resolve(a.plan), sel, a.allow_partial_folds)
        print('\n'.join(rep.lines))
        if a.no_child_check:
            print('NOTE child-existence check skipped (--no-child-check)')
        allok = allok and rep.ok
    print('C9 overall %s' % ('PASS' if allok else 'FAIL'))
    return 0 if allok else 1


if __name__ == '__main__':
    sys.exit(main())
