#!/usr/bin/env python3
"""check_c7_c9ef.py - post-fetch gates C7, C9(e) and C9(f) (PRE_SPEC.md sections 10 and 12), run after the fetch and
before evaluate_matched.py --final.

C7  wrench consistency: for every B / GB run with wrench_<split>.npy (val, test_primary, test_secondary, test_level),
    max |tau0n + Bg w_hat - pred| <= 1e-4 N m/kg over the rows, and max |Y - (tau0n + Bg w_bw)| <= 1e-4 over the same rows
    (the identity; the only use of Y).  Only the maximum absolute deviations, PASS/FAIL and counts are printed or written;
    no error against Y and no RMSE is computed.
C9(e) for every run: idx_<split>.npy equals the child's indices(split) (usable rows: valid and finite Y, with the child's
    frames.npz split code) for val, test_primary, test_secondary and test_level, and config.json child_digest equals the
    child's meta.json child_digest.
C9(f) the out-of-fold union of the selected runs covers every usable row of the A7 codes 2 / 3 / {0, 1} exactly once per
    arm and seed (stage-1 seed 0 and stage-2 seeds of the selected config; ASP at AS's config; diversity cells per arm and
    cell, seed 1).  Folds listed in selection.json k3 for an arm are excluded and named.  On the real dataset the totals must
    be 912,211 / 472,312 / 5,725,988.

  python3 -I -B scripts/tests/check_c7_c9ef.py --runs runs --children data/folds --dataset data/dataset_a7 \
      --folds data/folds.json --selection results/eval_files/selection.json [--out results/eval_files/c7_c9ef.txt]
  python3 -I -B scripts/tests/check_c7_c9ef.py --selftest      (synthetic tree, PASS and planted FAIL cases)

Fetched files are untrusted: json.load, np.load(allow_pickle=False).  Exit 0 if every gate passes, 1 otherwise.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import evaluate_matched as E  # noqa: E402

TOL = 1e-4
CODE = {'val': 1, 'test_primary': 2, 'test_secondary': 3, 'test_level': 4}
A7_CODES = {'test_primary': (2,), 'test_secondary': (3,), 'test_level': (0, 1)}
REAL_TOTALS = {'test_primary': 912_211, 'test_secondary': 472_312, 'test_level': 5_725_988}


class Checker:
    def __init__(self, runs, children, dataset, folds, selection):
        self.runs = E.find_runs(runs)
        self.children = os.path.abspath(children)
        self.dataset = os.path.abspath(dataset)
        self.design = E.Design(folds)
        self.selection = json.load(open(selection)) if selection and os.path.exists(selection) else {}
        with np.load(os.path.join(self.dataset, 'frames.npz'), allow_pickle=False) as z:
            self.valid = z['valid'].astype(bool)
            self.subj = z['subj'].astype(np.int64)
            self.a7 = z['split'].astype(np.int64)
        self.Y = np.load(os.path.join(self.dataset, 'Y.npy'), mmap_mode='r')
        n = self.Y.shape[0]
        fin = np.zeros(n, bool)
        for a in range(0, n, 1 << 21):
            fin[a:a + (1 << 21)] = np.isfinite(self.Y[a:a + (1 << 21)]).all(axis=1)
        self.usable = self.valid & fin
        meta = json.load(open(os.path.join(self.dataset, 'meta.json')))
        self.real = meta.get('created') == '2026-10-22T17:41:00Z' and n == 14_444_440
        self.lines = []
        self.ok = {'C7': True, 'C9(e)': True, 'C9(f)': True}
        self._child = (None, None)

    def say(self, gate, ok, text):
        self.lines.append('%s %s %s' % ('PASS' if ok else 'FAIL', gate, text))
        if not ok:
            self.ok[gate] = False

    def child(self, name):
        if self._child[0] != name:
            d = os.path.join(self.children, name)
            with np.load(os.path.join(d, 'frames.npz'), allow_pickle=False) as z:
                split = z['split'].astype(np.int64)
            meta = json.load(open(os.path.join(d, 'meta.json')))
            self._child = (name, dict(split=split, digest=meta.get('child_digest'), idx={}))
        return self._child[1]

    def child_indices(self, name, sp):
        c = self.child(name)
        if sp not in c['idx']:
            c['idx'][sp] = np.flatnonzero(self.usable & (c['split'] == CODE[sp])).astype(np.int64)
        return c['idx'][sp]

    # ------------------------------------------------------------------ C9(e)
    def c9e(self):
        n_ok = n_bad = 0
        for name in sorted(self.runs, key=lambda r: (self.runs[r].p['child'], r)):
            r = self.runs[name]
            if r.p['kind'] == 'k1a' or r.pseudo:
                continue
            cname = r.p['child']
            if not os.path.exists(os.path.join(self.children, cname, 'frames.npz')):
                self.say('C9(e)', False, '%s: child %s not found' % (name, cname))
                n_bad += 1
                continue
            c = self.child(cname)
            bad = []
            if r.config.get('child_digest') != c['digest']:
                bad.append('child_digest differs')
            for sp in CODE:
                p = os.path.join(r.path, 'idx_%s.npy' % sp)
                if not os.path.exists(p):
                    bad.append('idx_%s.npy missing' % sp)
                    continue
                idx = np.load(p, allow_pickle=False).astype(np.int64)
                if not np.array_equal(idx, self.child_indices(cname, sp)):
                    bad.append('idx_%s.npy differs from indices(%s)' % (sp, sp))
            if bad:
                self.say('C9(e)', False, '%s: %s' % (name, '; '.join(bad)))
                n_bad += 1
            else:
                n_ok += 1
        self.say('C9(e)', n_bad == 0, 'runs checked %d, failing %d' % (n_ok + n_bad, n_bad))

    # ------------------------------------------------------------------ C9(f)
    def sel_cfg(self, fold, arm):
        f = (self.selection.get('folds') or {}).get('%02d' % fold, {})
        s = f.get(arm) or {}
        return s.get('config_id') if s.get('status', 'usable') == 'usable' else None

    def c9f(self):
        k3 = {a: sorted({int(x) for x in v}) for a, v in (self.selection.get('k3') or {}).items()}
        expected = {sp: np.flatnonzero(self.usable & np.isin(self.a7, codes)) for sp, codes in A7_CODES.items()}
        if self.real:
            for sp, n in REAL_TOTALS.items():
                self.say('C9(f)', expected[sp].size == n, 'usable %s rows %d (spec %d)' % (sp, expected[sp].size, n))
        groups = {}
        for arm in MC.ARMS_TUNED + MC.ARMS_EXPL:
            base = 'AS' if arm == 'ASP' else arm
            for seed in MC.SEEDS:
                names = {}
                for f in range(MC.N_FOLDS):
                    cfg = self.sel_cfg(f, base)
                    names[f] = MC.run_name_main(f, arm, cfg, seed) if cfg else None
                groups['%s s%d' % (arm, seed)] = (base, names)
        for arm in MC.DIV_ARMS:
            for cell in MC.DIV_CELLS:
                names = {f: (MC.run_name_div(f, arm, self.sel_cfg(f, arm), cell) if self.sel_cfg(f, arm) else None)
                         for f in range(MC.N_FOLDS)}
                groups['%s %s s1' % (arm, cell)] = (arm, names)
        n_groups = 0
        for g, (base, names) in groups.items():
            if not any(n in self.runs for n in names.values() if n):
                continue          # not run (tier cut or K1b); reported by the evaluator
            n_groups += 1
            excl = k3.get(base, [])
            for sp, exp in expected.items():
                cnt = np.zeros(self.usable.size, np.int16)
                missing = []
                for f, n in names.items():
                    if f in excl:
                        continue
                    if not n or n not in self.runs:
                        missing.append(f)
                        continue
                    p = os.path.join(self.runs[n].path, 'idx_%s.npy' % sp)
                    if not os.path.exists(p):
                        missing.append(f)
                        continue
                    np.add.at(cnt, np.load(p, allow_pickle=False).astype(np.int64), 1)
                keep_rows = exp[~np.isin(self.design.lut[self.subj[exp]],
                                         [s for f in excl for s in self.design.test[f]])]
                ok = (not missing and np.all(cnt[keep_rows] == 1) and int(cnt.sum()) == keep_rows.size)
                self.say('C9(f)', ok, '%s %s: %d rows covered once of %d%s%s' % (
                    g, sp, int((cnt[keep_rows] == 1).sum()), keep_rows.size,
                    ('; folds without a run: %s' % missing) if missing else '',
                    ('; K3 folds excluded: %s' % excl) if excl else ''))
        self.say('C9(f)', True if n_groups else False, '%d arm-seed / arm-cell groups checked' % n_groups)

    # ------------------------------------------------------------------ C7
    def c7(self, chunk=500_000):
        n_runs = 0
        for name in sorted(self.runs):
            r = self.runs[name]
            if r.p['arm'] not in ('B', 'GB', 'GBdup'):
                continue
            for sp in CODE:
                pw = os.path.join(r.path, 'wrench_%s.npy' % sp)
                if not os.path.exists(pw):
                    continue
                idx = np.load(os.path.join(r.path, 'idx_%s.npy' % sp), allow_pickle=False).astype(np.int64)
                wh = np.load(pw, allow_pickle=False)
                pred = np.load(os.path.join(r.path, 'pred_%s.npy' % sp), allow_pickle=False)
                if wh.shape != (idx.size, 6) or pred.shape != (idx.size, 3):
                    self.say('C7', False, '%s %s: shapes %s %s vs %d rows' % (name, sp, wh.shape, pred.shape, idx.size))
                    continue
                dev_p = dev_i = 0.0
                for a in range(0, idx.size, chunk):
                    rows = idx[a:a + chunk]
                    B = _gather(self.dataset, 'Bg', rows)
                    t0 = _gather(self.dataset, 'tau0n', rows)
                    wb = _gather(self.dataset, 'w_bw', rows)
                    y = np.asarray(self.Y[rows], dtype=np.float64)
                    rec = t0 + np.einsum('nij,nj->ni', B, wh[a:a + chunk].astype(np.float64))
                    dev_p = max(dev_p, float(np.max(np.abs(rec - pred[a:a + chunk]))) if rows.size else 0.0)
                    ident = t0 + np.einsum('nij,nj->ni', B, wb)
                    dev_i = max(dev_i, float(np.max(np.abs(y - ident))) if rows.size else 0.0)
                ok = dev_p <= TOL and dev_i <= TOL
                self.say('C7', ok, '%s %s: rows %d, max |tau0n + Bg w_hat - pred| %.3e, max |Y - (tau0n + Bg w_bw)| %.3e'
                         % (name, sp, idx.size, dev_p, dev_i))
                n_runs += 1
        self.say('C7', n_runs > 0, '%d run-splits with wrench files checked' % n_runs)

    def run_all(self):
        self.c7()
        self.c9e()
        self.c9f()
        for g in ('C7', 'C9(e)', 'C9(f)'):
            self.lines.append('%s gate %s' % ('PASS' if self.ok[g] else 'FAIL', g))
        return all(self.ok.values())


_MM = {}


def _gather(ds, name, rows):
    key = (ds, name)
    if key not in _MM:
        _MM[key] = np.load(os.path.join(ds, name + '.npy'), mmap_mode='r')
    return np.asarray(_MM[key][rows], dtype=np.float64)


def selftest():
    """Synthetic tree (test_c6_evaluator builders): all gates pass; planted faults are caught."""
    import test_c6_evaluator as T
    work = tempfile.mkdtemp(prefix='c7c9_')
    out = []
    try:
        P = T.build_synthetic(work, pseudo=False)

        def run():
            c = Checker(P['runs'], P['children'], P['dataset'], P['folds'], P['selection'])
            ok = c.run_all()
            return ok, c
        ok, c = run()
        out.append(('all gates pass on a consistent synthetic tree', ok and all(c.ok.values())))
        rd = os.path.join(P['runs'], 'stage', MC.run_name_main(2, 'GB', 'c64_L4_lr1e-3', 1))
        w = np.load(os.path.join(rd, 'wrench_test_secondary.npy'))
        w2 = w.copy()
        w2[5, 1] += 0.01
        np.save(os.path.join(rd, 'wrench_test_secondary.npy'), w2)
        ok, c = run()
        out.append(('C7 catches a perturbed wrench row', not c.ok['C7'] and c.ok['C9(e)']))
        np.save(os.path.join(rd, 'wrench_test_secondary.npy'), w)
        cfgp = os.path.join(rd, 'config.json')
        cfg = json.load(open(cfgp))
        MC.write_json_atomic(cfgp, dict(cfg, child_digest='other'), overwrite=True)
        ok, c = run()
        out.append(('C9(e) catches a child_digest mismatch', not c.ok['C9(e)'] and c.ok['C7']))
        MC.write_json_atomic(cfgp, cfg, overwrite=True)
        idp = os.path.join(rd, 'idx_test_level.npy')
        idx = np.load(idp)
        np.save(idp, idx[1:])
        ok, c = run()
        out.append(('C9(e) and C9(f) catch an idx file with a row missing', not c.ok['C9(e)'] and not c.ok['C9(f)']))
        np.save(idp, idx)
        shutil.move(rd, rd + '_moved_away')
        ok, c = run()
        out.append(('C9(f) catches a missing run', not c.ok['C9(f)']))
        shutil.move(rd + '_moved_away', rd)
        ok, c = run()
        out.append(('all gates pass again after the faults are removed', ok))
        no_print = all('rmse' not in ln.lower() for ln in c.lines)
        out.append(('C7 lines carry deviations and counts only (no RMSE)', no_print))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for what, ok in out:
        print('%s %s' % ('PASS' if ok else 'FAIL', what))
    allok = all(ok for _, ok in out)
    print('check_c7_c9ef selftest %s (%d checks)' % ('PASS' if allok else 'FAIL', len(out)))
    return 0 if allok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--runs', default=os.path.join(MC.BASE, 'runs'))
    ap.add_argument('--children', default=os.path.join(MC.BASE, 'data', 'folds'))
    ap.add_argument('--dataset', default=os.path.join(MC.BASE, 'data', 'dataset_a7'))
    ap.add_argument('--folds', default=os.path.join(MC.BASE, 'data', 'folds.json'))
    ap.add_argument('--selection', default=os.path.join(MC.BASE, 'results', 'eval_files', 'selection.json'))
    ap.add_argument('--out', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    c = Checker(a.runs, a.children, a.dataset, a.folds, a.selection)
    ok = c.run_all()
    text = '\n'.join(c.lines) + '\n'
    print(text, end='')
    if a.out:
        MC.write_text_atomic(a.out, text, overwrite=a.overwrite)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
