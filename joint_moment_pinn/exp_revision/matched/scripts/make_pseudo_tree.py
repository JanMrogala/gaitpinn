#!/usr/bin/env python3
"""make_pseudo_tree.py - pseudo fold tree from the stored (unblinded) A7 runs for gate C6 (PRE_SPEC.md sections 12 C6 and
16.12).

For every fold f of folds.json and every seed s in 0-2, run directories named by RUN_RE_MAIN

  f{ff}_B_h512_d3_lr1e-3_s{s}   <- A7 B_h512_d3_lr1e-3_s{s}     (A7 selected B)
  f{ff}_G_c128_L4_lr1e-3_s{s}   <- A7 G_c128_L4_lr1e-3_s{s}     (A7 selected G)
  f{ff}_A_h512_d3_lr1e-3_s{s}   <- A7 A_h512_d3_lr1e-3_s{s}     (A at B's config = A@B of K4)

hold only idx_/pred_ test_primary and test_secondary: the A7 rows and predictions of fold f's two test subjects (rows kept
in A7 order, so they equal the matched child's indices(split)).  Every run gets a config.json with "pseudo": true and its
source, a minimal metrics.json (no number), done.txt; the tree root gets PSEUDO_TREE.json (the --pseudo marker of
evaluate_matched.py) and selection_pseudo.json (section 16.9 format: B and A at h512_d3_lr1e-3, G at c128_L4_lr1e-3 in
every fold).  No validation file, no A7 metrics.json and no test_metrics.json is copied.

The A7 test sets are unblinded (Steps 20-21), so reading them here is allowed (spec C6); the files are read with
np.load(allow_pickle=False).

  python3 -I -B scripts/make_pseudo_tree.py --a7-runs ../../camargo_data/lumi_results_a7 --folds data/folds.json \
      --out runs_pseudo_a7 [--dataset ../../camargo_data/dataset_a7] [--overwrite]
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

SOURCES = {'B': 'B_h512_d3_lr1e-3', 'G': 'G_c128_L4_lr1e-3', 'A': 'A_h512_d3_lr1e-3'}
CFG = {'B': 'h512_d3_lr1e-3', 'G': 'c128_L4_lr1e-3', 'A': 'h512_d3_lr1e-3'}
SPLITS = ('test_primary', 'test_secondary')


def _save_npy(path, arr):
    tmp = path + '.tmp.npy'
    np.save(tmp, arr)
    os.replace(tmp, path)


def build(a7_runs, folds_path, out, dataset, overwrite=False):
    """Write the pseudo tree; returns a summary dict (counts only)."""
    folds = json.load(open(folds_path))
    subjects = list(folds['subjects'])
    with np.load(os.path.join(dataset, 'frames.npz'), allow_pickle=False) as z:
        subj = z['subj'].astype(np.int64)
    meta = json.load(open(os.path.join(dataset, 'meta.json')))
    if os.path.exists(out):
        if not overwrite:
            raise FileExistsError('%s exists (use --overwrite)' % out)
        if not os.path.exists(os.path.join(out, 'PSEUDO_TREE.json')):
            raise RuntimeError('%s exists and is not a pseudo tree; refusing to remove it' % out)
        shutil.rmtree(out)
    os.makedirs(out)
    nums = {s: int(s[2:]) for s in subjects}
    n_runs, rows = 0, {sp: 0 for sp in SPLITS}
    for arm, src in SOURCES.items():
        for seed in MC.SEEDS:
            sdir = os.path.join(a7_runs, '%s_s%d' % (src, seed))
            cache = {}
            for sp in SPLITS:
                idx = np.load(os.path.join(sdir, 'idx_%s.npy' % sp), allow_pickle=False)
                pred = np.load(os.path.join(sdir, 'pred_%s.npy' % sp), allow_pickle=False)
                if idx.ndim != 1 or pred.shape != (idx.size, 3):
                    raise ValueError('%s: bad %s shapes' % (sdir, sp))
                cache[sp] = (idx, pred, subj[idx.astype(np.int64)])
            for f in folds['folds']:
                fold = int(f['fold'])
                name = MC.run_name_main(fold, arm, CFG[arm], seed)
                rdir = os.path.join(out, 'pseudo', name)
                os.makedirs(rdir)
                test_nums = [nums[s] for s in f['test']]
                for sp in SPLITS:
                    idx, pred, si = cache[sp]
                    m = np.isin(si, test_nums)
                    _save_npy(os.path.join(rdir, 'idx_%s.npy' % sp), idx[m].astype(np.int32))
                    _save_npy(os.path.join(rdir, 'pred_%s.npy' % sp), pred[m])
                    rows[sp] += int(m.sum())
                MC.write_json_atomic(os.path.join(rdir, 'config.json'), dict(
                    run_name=name, arm=arm, model=arm, seed=seed, config_id=CFG[arm], pseudo=True,
                    pseudo_source=dict(a7_run='%s_s%d' % (src, seed), fold=fold, test=f['test'],
                                       dataset_created=meta.get('created')),
                    experiment=dict(name='matched-1-pseudo', stage='pseudo', arm=arm, fold=fold, cell=None, seed=seed)))
                MC.write_json_atomic(os.path.join(rdir, 'metrics.json'), dict(run_name=name, pseudo=True,
                                                                              stop_reason='pseudo'))
                MC.write_text_atomic(os.path.join(rdir, 'done.txt'), 'pseudo\n')
                n_runs += 1
    sel = dict(version='matched-1-pseudo', created_utc=None, constant_predictor_val_rmse={}, k3={}, k4_flags=[],
               folds={'%02d' % int(f['fold']): {arm: dict(config_id=CFG[arm], status='usable', selection_metric=None,
                                                          flags=[], grid=[])
                                                for arm in SOURCES} for f in folds['folds']},
               note='pseudo selection for C6: A at B\'s config stands in for A@B')
    MC.write_json_atomic(os.path.join(out, 'selection_pseudo.json'), sel)
    summary = dict(kind='pseudo_a7', a7_runs=os.path.abspath(a7_runs), folds=os.path.abspath(folds_path),
                   folds_sha256=MC.sha256_file(folds_path), dataset_created=meta.get('created'), n_runs=n_runs,
                   rows_written=rows, sources={k: v for k, v in SOURCES.items()}, seeds=list(MC.SEEDS),
                   splits=list(SPLITS))
    MC.write_json_atomic(os.path.join(out, 'PSEUDO_TREE.json'), summary)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--a7-runs', default=os.path.join(MC.PROJECT, 'camargo_data', 'lumi_results_a7'))
    ap.add_argument('--folds', default=os.path.join(MC.BASE, 'data', 'folds.json'))
    ap.add_argument('--dataset', default=os.path.join(MC.PROJECT, 'camargo_data', 'dataset_a7'))
    ap.add_argument('--out', default=os.path.join(MC.BASE, 'runs_pseudo_a7'))
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    s = build(a.a7_runs, a.folds, a.out, a.dataset, a.overwrite)
    print('wrote pseudo tree %s: %d runs, rows per split %s (counts only)' % (a.out, s['n_runs'], s['rows_written']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
