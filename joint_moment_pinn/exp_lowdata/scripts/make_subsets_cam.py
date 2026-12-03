#!/usr/bin/env python3
"""make_subsets_cam.py - learning-curve datasets and configs for exp_lowdata on Camargo (A11 item 2,
exp_lowdata/PRE_SPEC.md).  Adapted from dimitrov/scripts/s4_subsets_dim.py (Step 24, S4).

Child dataset  <out-data>/n<k>_d<j>/  (k of the 18 training subjects of dataset_a7, draw j = 0, 1, 2)
  X.npy, Y.npy, tau0n.npy, Bg.npy, w_bw.npy  relative symlinks ../../<parent basename>/<name> (the
               parent's own entries, which may themselves be links: dataset_a7/Y.npy -> ../dataset_v1/Y.npy)
  frames.npz   the parent's arrays, except split: training frames of the subjects NOT drawn -> -1
               (excluded); val, test_primary and test_secondary frames unchanged
  trials.csv   the parent's table, trial_split 'excluded' for the dropped training trials
  meta.json    the parent's meta with: created (new), norm UNCHANGED (the parent's normalisation),
               counts recomputed, s4 {parent, size, draw, train_subjects, rng}.
  Draw: numpy default_rng([k, j]).choice over the sorted training-subject names, without replacement,
  sorted (the Dimitrov S4 rule).  data_loading recomputes the model-D extra-input statistics over
  the child's training rows.  The child must sit two levels below the directory holding the parent
  (<data>/dataset_a7 and <data>/s4/n1_d0), locally and on LUMI.

Configs  <out-configs>/<run_name>.json, run_name s4_n<k>_d<j>_<model>_<config_id>_s<j> (seed = draw),
  dataset <lumi-data>/n<k>_d<j>, out <lumi-results>/<run_name>; the hparams come from the stage-1
  config files of the selected configs (selection.json) plus --extra-arm MODEL=CONFIG_ID entries
  (A=h512_d3_lr1e-3 gives the A@B arm).  Chunks <out-configs>/chunks/chunk_%03d.txt with lines
  <lumi-configs>/<run_name>.json for exp_common/lumi/stage.sbatch (CFGROOT=<lumi-configs>):
  G runs 3 per chunk (NPAR 1), the others 9 per chunk (NPAR 3).  Also plan.csv and submit.txt.

Usage
  python3 -I -B make_subsets_cam.py --parent camargo_data/dataset_a7
      --selection camargo_data/eval_a7/stage1/selection.json --configs-src camargo_data/configs_a7/stage1
      --out-data camargo_data/s4 --out-configs camargo_data/configs_lowdata --created 2026-11-02T00:00:00Z
      [--sizes 1,2,4,9] [--draws 3] [--models A,B,D,E,G] [--extra-arm A=h512_d3_lr1e-3] [--configs-only]
      [--overwrite]
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

import make_configs as MC  # noqa: E402
import splits_a7 as SA  # noqa: E402

ARRAYS = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy')
ARMS = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H')
PER_CHUNK = {'G': 3, 'other': 9}
NPAR = {'G': 1, 'other': 3}
RUN_RE = re.compile(r'^s4_n(\d+)_d(\d+)_([A-Z])_(.+)_s(\d+)$')
SPLIT_NAMES = {0: 'train', 1: 'val', 2: 'test_primary', 3: 'test_secondary', -1: 'excluded'}


def parse_run_name(name):
    m = RUN_RE.match(name)
    if not m:
        return None
    return {'size': int(m.group(1)), 'draw': int(m.group(2)), 'model': m.group(3), 'config_id': m.group(4),
            'seed': int(m.group(5))}


def draw_subjects(train_subjects, k, j):
    rng = np.random.default_rng([k, j])
    pick = rng.choice(len(train_subjects), size=k, replace=False)
    return [str(train_subjects[i]) for i in sorted(int(i) for i in pick)]


def load_parent(parent):
    with open(os.path.join(parent, 'meta.json')) as f:
        meta = json.load(f)
    sd = meta.get('split_definition') or {}
    if str(sd.get('version')) != SA.SPLIT_DEFINITION_VERSION:
        raise SystemExit('parent split_definition version %r != %r' % (sd.get('version'), SA.SPLIT_DEFINITION_VERSION))
    if sd.get('val_subjects') != SA.val_subject_names():
        raise SystemExit('parent val_subjects %r != %r' % (sd.get('val_subjects'), SA.val_subject_names()))
    with np.load(os.path.join(parent, 'frames.npz'), allow_pickle=False) as z:
        frames = {k: np.array(z[k]) for k in z.files}
    with open(os.path.join(parent, 'trials.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    for c in ('trial_id', 'subject', 'mode', 'start_row', 'n_frames', 'trial_split'):
        if c not in fields:
            raise SystemExit('parent trials.csv lacks column %r' % c)
    tid = np.array([int(r['trial_id']) for r in rows])
    if not np.array_equal(tid, np.arange(len(rows))):
        raise SystemExit('parent trials.csv trial_id must be 0..T-1')
    if frames['trial_id'].max() >= len(rows):
        raise SystemExit('frames.npz trial_id beyond trials.csv')
    Y = np.load(os.path.join(parent, 'Y.npy'), mmap_mode='r', allow_pickle=False)
    n = Y.shape[0]
    finite = np.zeros(n, dtype=bool)
    step = 1 << 21
    for a in range(0, n, step):
        finite[a:a + step] = np.isfinite(Y[a:a + step]).all(axis=1)
    usable = frames['valid'].astype(bool) & finite
    return meta, frames, rows, fields, usable


STALE_COUNT_KEYS = ('usable_by_split_mode', 'valid_by_split', 'valid_by_split_mode', 'valid_by_subject')


def write_child(parent, child, meta, frames, rows, fields, usable, chosen, k, j, created, overwrite):
    if os.path.exists(child):
        if not overwrite:
            raise SystemExit('%s exists (use --overwrite)' % child)
        shutil.rmtree(child)
    tmp = child + '.partial'
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    trial_subject = np.array([r['subject'] for r in rows])
    frame_subject = trial_subject[frames['trial_id']]
    split = frames['split'].astype(np.int8).copy()
    drop = (split == SA.SPLIT_TRAIN) & ~np.isin(frame_subject, chosen)
    split[drop] = SA.SPLIT_EXCLUDED
    keep_train = (split == SA.SPLIT_TRAIN)
    if not np.array_equal(np.unique(frame_subject[keep_train]), np.array(sorted(chosen))):
        raise SystemExit('n%d_d%d: training subjects after the subset %s != drawn %s'
                         % (k, j, sorted(set(frame_subject[keep_train])), sorted(chosen)))
    for code in (SA.SPLIT_VAL, SA.SPLIT_TEST_PRIMARY, SA.SPLIT_TEST_SECONDARY):
        if not np.array_equal(split == code, frames['split'] == code):
            raise SystemExit('n%d_d%d: split %d changed' % (k, j, code))
    new_frames = dict(frames)
    new_frames['split'] = split
    np.savez(os.path.join(tmp, 'frames.npz'), **new_frames)
    out_rows = []
    n_dropped_trials = 0
    for r in rows:
        r = dict(r)
        a, n = int(r['start_row']), int(r['n_frames'])
        if n > 0 and drop[a:a + n].any():
            if not drop[a:a + n].all() and ((frames['split'][a:a + n] == SA.SPLIT_TRAIN) & ~drop[a:a + n]).any():
                raise SystemExit('trial %s partly dropped' % r['trial_id'])
            r['trial_split'] = 'excluded'
            n_dropped_trials += 1
        out_rows.append(r)
    with open(os.path.join(tmp, 'trials.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    # array links: to the parent's own entries (not their targets), relative; same layout on LUMI
    pbase = os.path.basename(os.path.normpath(parent))
    for name in ARRAYS:
        src = os.path.join(parent, name)
        if not os.path.isfile(src):
            raise SystemExit('parent lacks %s' % src)
        rel = os.path.relpath(os.path.join(os.path.abspath(parent), name), os.path.abspath(child))
        if rel != os.path.join('..', '..', pbase, name):
            raise SystemExit('unexpected relative path %r from %s to %s: the child must sit two levels '
                             'below the parent\'s directory (see the docstring)' % (rel, child, src))
        os.symlink(rel, os.path.join(tmp, name))
    m = json.loads(json.dumps(meta))
    m['created'] = created
    counts = m.get('counts') or {}
    subj_names = sorted(set(trial_subject))
    counts['n_usable'] = int(usable.sum())
    counts['usable_by_split'] = {SPLIT_NAMES[c]: int((usable & (split == c)).sum()) for c in (0, 1, 2, 3, -1)}
    counts['usable_by_subject'] = {s: {SPLIT_NAMES[c]: int((usable & (split == c) & (frame_subject == s)).sum())
                                       for c in (0, 1, 2, 3, -1)} for s in subj_names}
    counts['n_dropped_training_trials'] = n_dropped_trials
    counts['n_dropped_training_frames'] = int(drop.sum())
    for key in STALE_COUNT_KEYS:          # parent-wide per-split/per-subject counts that are not recomputed
        counts.pop(key, None)
    counts['note'] = ('exp_lowdata subset of %s: recomputed n_usable, usable_by_split, usable_by_subject, '
                      'n_dropped_training_trials, n_dropped_training_frames; removed the parent\'s %s; the other '
                      'counts (n_frames, n_valid, n_finite_Y, n_trials, trials_by_mode, usable_by_condition, '
                      'val_subjects_levelground_walk_usable), n_norm_frames and norm are the parent\'s (parent '
                      'normalisation kept)' % (pbase, ', '.join(STALE_COUNT_KEYS)))
    m['counts'] = counts
    m['s4'] = {'parent': pbase, 'parent_created': meta.get('created'), 'size': k, 'draw': j,
               'train_subjects': list(chosen),
               'parent_train_subjects': sorted(set(str(s) for s in frame_subject[frames['split'] == 0])),
               'rng': 'numpy default_rng([size, draw]).choice(n_parent_train, size, replace=False), sorted',
               'arrays': 'relative symlinks to the parent\'s array entries',
               'note': ('meta.norm is the parent\'s (training statistics of all 18 training subjects); '
                        'data_loading recomputes the model-D extra-input statistics over the child\'s training rows'),
               'source': 'exp_lowdata/PRE_SPEC.md; camargo/PRE_SPEC.md Amendment A11 item 2'}
    m['split_definition'] = dict(m.get('split_definition') or {})
    m['split_definition']['s4_subset'] = {'size': k, 'draw': j, 'train_subjects': list(chosen)}
    with open(os.path.join(tmp, 'meta.json'), 'w') as f:
        json.dump(m, f, indent=1)
    os.rename(tmp, child)
    return counts


def child_digest(child):
    """sha256 of the content of a child (frames.npz arrays, trials.csv, meta.json without 'created' and 'source'), for
    comparing a child built here with one built on LUMI (np.savez stores timestamps, so file hashes differ)."""
    h = hashlib.sha256()
    with np.load(os.path.join(child, 'frames.npz'), allow_pickle=False) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    with open(os.path.join(child, 'trials.csv'), 'rb') as f:
        h.update(f.read())
    with open(os.path.join(child, 'meta.json')) as f:
        m = json.load(f)
    for key in ('created', 'source'):      # 'source' holds machine-specific absolute paths (review 2026-11-01)
        m.pop(key, None)
    h.update(json.dumps(m, sort_keys=True).encode())
    links = {name: os.readlink(os.path.join(child, name)) for name in ARRAYS}
    h.update(json.dumps(links, sort_keys=True).encode())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--parent', help='parent dataset directory (build modes)')
    ap.add_argument('--selection', help='selection.json (config mode)')
    ap.add_argument('--configs-src', help='directory of the <arm>_<config>_s0.json files (config mode)')
    ap.add_argument('--out-data', required=True)
    ap.add_argument('--out-configs', help='config output directory (config mode)')
    ap.add_argument('--created', help='created stamp written into the child meta (build modes)')
    ap.add_argument('--sizes', default='1,2,4,9')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--models', default='A,B,D,E,G')
    ap.add_argument('--extra-arm', action='append', default=[], help='MODEL=CONFIG_ID, e.g. A=h512_d3_lr1e-3 (A@B)')
    ap.add_argument('--lumi-data', default='data/s4')
    ap.add_argument('--lumi-results', default='results_lowdata')
    ap.add_argument('--lumi-configs', default='configs_lowdata')
    ap.add_argument('--configs-only', action='store_true', help='do not (re)build the child datasets')
    ap.add_argument('--data-only', action='store_true', help='build the child datasets only, touch no configs '
                    '(the LUMI build; needs --parent, --out-data, --created)')
    ap.add_argument('--digest', action='store_true', help='print the content digest of every child and exit')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)

    sizes = [int(s) for s in args.sizes.split(',') if s]
    if args.digest:
        for k in sizes:
            for j in range(args.draws):
                child = os.path.join(args.out_data, 'n%d_d%d' % (k, j))
                print('n%d_d%d %s' % (k, j, child_digest(child)))
        return 0
    if args.configs_only and args.data_only:
        raise SystemExit('--configs-only and --data-only exclude each other')
    need = ['--parent', '--created'] if args.data_only else ['--parent', '--created', '--selection', '--configs-src', '--out-configs']
    missing_args = [n for n in need if getattr(args, n[2:].replace('-', '_')) is None]
    if missing_args:
        raise SystemExit('missing %s' % ', '.join(missing_args))
    parent = os.path.abspath(args.parent)
    models = [m for m in args.models.split(',') if m]
    for m in models:
        if m not in ARMS:
            raise SystemExit('model %r is not an arm (%s)' % (m, ','.join(ARMS)))
    meta, frames, rows, fields, usable = load_parent(parent)
    trial_subject = np.array([r['subject'] for r in rows])
    train_subjects = sorted(set(str(s) for s in trial_subject[frames['trial_id'][frames['split'] == SA.SPLIT_TRAIN]]))
    val_subjects = SA.val_subject_names()
    if set(train_subjects) & set(val_subjects):
        raise SystemExit('training subjects overlap the validation subjects')
    print('parent %s (created %s): %d training subjects %s; val %s' % (parent, meta.get('created'), len(train_subjects),
                                                                       train_subjects, val_subjects))
    for k in sizes:
        if not 1 <= k < len(train_subjects):
            raise SystemExit('size %d must be between 1 and %d' % (k, len(train_subjects) - 1))
    if args.data_only:
        os.makedirs(args.out_data, exist_ok=True)
        for k in sizes:
            for j in range(args.draws):
                chosen = draw_subjects(train_subjects, k, j)
                child = os.path.join(args.out_data, 'n%d_d%d' % (k, j))
                counts = write_child(parent, child, meta, frames, rows, fields, usable, chosen, k, j, args.created,
                                     args.overwrite)
                print('n%d_d%d: train subjects %s, usable train frames %d (val %d, test_primary %d, test_secondary %d), '
                      'dropped %d trials' % (k, j, chosen, counts['usable_by_split']['train'], counts['usable_by_split']['val'],
                                             counts['usable_by_split']['test_primary'],
                                             counts['usable_by_split']['test_secondary'], counts['n_dropped_training_trials']))
        print('data only: no config written')
        return 0
    sel = MC.load_selection(args.selection)
    arms = [(m, sel[m]) for m in models if m in sel]
    missing = [m for m in models if m not in sel]
    if missing:
        print('WARNING: no selection for %s: skipped' % ','.join(missing))
    for e in args.extra_arm:
        m, cid = e.split('=', 1)
        if m not in ARMS:
            raise SystemExit('extra arm model %r' % m)
        if (m, cid) in arms:
            raise SystemExit('extra arm %s duplicates the selected arm' % e)
        arms.append((m, cid))
    hparams = {}
    for m, cid in arms:
        src = os.path.join(args.configs_src, '%s_%s_s0.json' % (m, cid))
        with open(src) as f:
            cfg = json.load(f)
        if cfg.get('model') != m or cfg.get('config_id') != cid:
            raise SystemExit('%s: model/config_id mismatch' % src)
        hparams[(m, cid)] = cfg['hparams']
        print('arm %s %s: hparams %s' % (m, cid, json.dumps(cfg['hparams'])))

    os.makedirs(args.out_data, exist_ok=True)
    cfg_dir = args.out_configs
    chunk_dir = os.path.join(cfg_dir, 'chunks')
    if os.path.exists(cfg_dir):
        if not args.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % cfg_dir)
        shutil.rmtree(cfg_dir)
    os.makedirs(chunk_dir)
    runs, plan = [], []
    for k in sizes:
        for j in range(args.draws):
            chosen = draw_subjects(train_subjects, k, j)
            child = os.path.join(args.out_data, 'n%d_d%d' % (k, j))
            if args.configs_only:
                with open(os.path.join(child, 'meta.json')) as f:
                    cm = json.load(f)
                if cm['s4']['train_subjects'] != chosen or cm['s4']['size'] != k or cm['s4']['draw'] != j:
                    raise SystemExit('%s does not match the draw %s' % (child, chosen))
                counts = cm['counts']
            else:
                counts = write_child(parent, child, meta, frames, rows, fields, usable, chosen, k, j, args.created,
                                     args.overwrite)
            n_train = counts['usable_by_split']['train']
            print('n%d_d%d: train subjects %s, usable train frames %d (val %d, test_primary %d, test_secondary %d), '
                  'dropped %d trials' % (k, j, chosen, n_train, counts['usable_by_split']['val'],
                                         counts['usable_by_split']['test_primary'],
                                         counts['usable_by_split']['test_secondary'], counts['n_dropped_training_trials']))
            for m, cid in arms:
                run_name = 's4_n%d_d%d_%s_%s_s%d' % (k, j, m, cid, j)
                cfg = MC.make_config(m, cid, hparams[(m, cid)], j, '%s/n%d_d%d' % (args.lumi_data.rstrip('/'), k, j),
                                     args.lumi_results)
                cfg['run_name'] = run_name
                cfg['out'] = '%s/%s' % (args.lumi_results.rstrip('/'), run_name)
                cfg['s4'] = {'size': k, 'draw': j, 'train_subjects': chosen, 'parent_dataset_created': meta.get('created'),
                             'arm': 'A@B' if (m, cid) not in [(mm, sel.get(mm)) for mm in sel] else m}
                path = os.path.join(cfg_dir, run_name + '.json')
                with open(path, 'w') as f:
                    json.dump(cfg, f, indent=1)
                runs.append((m, run_name, path))
                plan.append({'run_name': run_name, 'model': m, 'arm': cfg['s4']['arm'], 'config_id': cid, 'size': k,
                             'draw': j, 'seed': j, 'train_subjects': ' '.join(chosen), 'n_train_frames': n_train})
    g_runs = [r for r in runs if r[0] == 'G']
    other = [r for r in runs if r[0] != 'G']
    chunks = []
    for group, lst in (('other', other), ('G', g_runs)):
        per = PER_CHUNK[group]
        for a in range(0, len(lst), per):
            chunks.append((group, lst[a:a + per]))
    for i, (group, lst) in enumerate(chunks):
        with open(os.path.join(chunk_dir, 'chunk_%03d.txt' % i), 'w') as f:
            for m, run_name, path in lst:
                f.write('%s/%s.json\n' % (args.lumi_configs.rstrip('/'), run_name))
    ranges = {}
    for i, (group, lst) in enumerate(chunks):
        ranges.setdefault(group, []).append(i)
    lines = []
    for group, idx in ranges.items():
        lines.append('sbatch --array=%d-%d --export=ALL,CFGROOT=%s,NPAR=%d scripts/lumi/stage.sbatch   # %s chunks, %d runs'
                     % (idx[0], idx[-1], args.lumi_configs.rstrip('/'), NPAR[group], group,
                        sum(len(chunks[i][1]) for i in idx)))
    with open(os.path.join(cfg_dir, 'plan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(plan[0].keys()))
        w.writeheader()
        w.writerows(plan)
    with open(os.path.join(cfg_dir, 'submit.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    by_arm = {}
    for p in plan:
        by_arm[p['arm']] = by_arm.get(p['arm'], 0) + 1
    print('%d configs in %s (%s); %d chunks' % (len(runs), cfg_dir, ', '.join('%s %d' % kv for kv in sorted(by_arm.items())),
                                               len(chunks)))
    for l in lines:
        print(l)
    return 0


if __name__ == '__main__':
    sys.exit(main())
