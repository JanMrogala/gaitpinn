#!/usr/bin/env python3
"""s4_subsets_dim.py - learning-curve (PLAN S4) datasets and configs for the Dimitrov experiment.

PRE_SPEC (Secondary outcomes, S4): retrain the selected configs on 1, 2, 4 and 8 training subjects
(3 seeded draws, the parent dataset's normalisation kept, test unchanged).  The 8-subject point is the
parent experiment itself (seeds 0, 1, 2 of the selected configs), so this script builds the 1-, 2- and
4-subject points.

Child dataset  <out-data>/n<k>_d<j>/  (k training subjects, draw j = 0, 1, 2)
  X.npy, Y.npy, tau0n.npy, Bg.npy, w_bw.npy  relative symlinks to the parent's arrays (unchanged data)
  frames.npz   the parent's arrays, except split: frames of the training subjects NOT drawn -> -1 (excluded);
               val, test_primary and test_secondary frames unchanged
  trials.csv   the parent's table, trial_split 'excluded' for the dropped training trials
  meta.json    the parent's meta with: created (new), norm UNCHANGED (parent normalisation kept, the point
               of S4), counts recomputed, s4 {parent, size, draw, train_subjects, rng}.
  The draw: numpy default_rng([k, j]).choice over the parent's training subjects (sorted names), without
  replacement, sorted.  data_loading recomputes model D's 21 extra-input statistics over the child's
  training rows (no parent override exists in the trainers); recorded in meta.s4.note.
  Layout requirement: the child directory must sit two levels below the directory that holds the parent
  (<data>/dataset_final and <data>/s4/n1_d0), locally and on LUMI, so that the relative links resolve
  on both machines (upload.sh 's4' copies the links as links).

Configs  <out-configs>/stage4/<run_name>.json, run_name s4_n<k>_d<j>_<model>_<config_id>_s<j>
  For every selected config (selection.json of evaluate_dim.py --select-stage1, the stage-1 config
  files for the hparams): dataset data/s4/n<k>_d<j>, out results_s4/<run_name>, seed j.  Chunks for
  stage.sbatch (STAGE=4): G runs 3 per chunk (NPAR 1), the others 9 per chunk (NPAR 3).  The oracle is
  not an arm and is not rerun.

Usage
  python3 -I -B s4_subsets_dim.py --parent dimitrov_data/dataset_final --selection <blind>/selection.json
      --configs-src dimitrov_data/configs/stage1 --out-data dimitrov_data/s4 --out-configs dimitrov_data/configs
      --created 2026-11-02T00:00:00Z [--sizes 1,2,4] [--draws 3] [--models A,B,C,D,E,F,G,H] [--overwrite]
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402

import make_configs as MC  # noqa: E402
import splits_dim as SD  # noqa: E402

ARRAYS = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy')
ARMS = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H')
PER_CHUNK = {'G': 3, 'other': 9}
NPAR = {'G': 1, 'other': 3}
RUN_RE = re.compile(r'^s4_n(\d+)_d(\d+)_([A-Z])_(.+)_s(\d+)$')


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
    if str(sd.get('version')) != SD.VERSION:
        raise SystemExit('parent split_definition version %r != %r' % (sd.get('version'), SD.VERSION))
    if sd.get('val_subjects') != SD.val_subject_names():
        raise SystemExit('parent val_subjects %r != %r' % (sd.get('val_subjects'), SD.val_subject_names()))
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
    usable = frames['valid'].astype(bool) & np.isfinite(np.asarray(Y)).all(axis=1)
    return meta, frames, rows, fields, usable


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
    drop = (split == SD.SPLIT_TRAIN) & ~np.isin(frame_subject, chosen)
    split[drop] = SD.SPLIT_EXCLUDED
    keep_train = (split == SD.SPLIT_TRAIN)
    if not np.array_equal(np.unique(frame_subject[keep_train]), np.array(sorted(chosen))):
        raise SystemExit('n%d_d%d: training subjects after the subset %s != drawn %s'
                         % (k, j, sorted(set(frame_subject[keep_train])), sorted(chosen)))
    for code in (SD.SPLIT_VAL, SD.SPLIT_TEST_PRIMARY, SD.SPLIT_TEST_SECONDARY):
        if not np.array_equal(split == code, frames['split'] == code):
            raise SystemExit('n%d_d%d: split %d changed' % (k, j, code))
    new_frames = dict(frames)
    new_frames['split'] = split
    np.savez(os.path.join(tmp, 'frames.npz'), **new_frames)
    # trials.csv
    out_rows = []
    n_dropped_trials = 0
    for r in rows:
        r = dict(r)
        a, n = int(r['start_row']), int(r['n_frames'])
        if n > 0 and drop[a:a + n].any():
            if not drop[a:a + n].all() and ((frames['split'][a:a + n] == SD.SPLIT_TRAIN) & ~drop[a:a + n]).any():
                raise SystemExit('trial %s partly dropped' % r['trial_id'])
            r['trial_split'] = 'excluded'
            n_dropped_trials += 1
        out_rows.append(r)
    with open(os.path.join(tmp, 'trials.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    # array links (relative; identical layout required on LUMI)
    for name in ARRAYS:
        src = os.path.join(parent, name)
        if not os.path.isfile(src):
            raise SystemExit('parent lacks %s' % src)
        rel = os.path.relpath(os.path.realpath(src), os.path.realpath(tmp.replace('.partial', '')))
        if os.path.isabs(rel) or rel.count('..') != 2:
            raise SystemExit('unexpected relative path %r from %s to %s: the child must sit two levels '
                             'below the parent\'s directory (see the docstring)' % (rel, child, src))
        os.symlink(rel, os.path.join(tmp, name))
    # meta
    m = json.loads(json.dumps(meta))
    m['created'] = created
    counts = m.get('counts') or {}
    subj_names = sorted(set(trial_subject))
    counts['n_usable'] = int(usable.sum())
    counts['usable_by_split'] = {SD.SPLIT_NAMES[c]: int((usable & (split == c)).sum()) for c in (0, 1, 2, 3, -1)}
    counts['usable_by_subject'] = {s: {SD.SPLIT_NAMES[c]: int((usable & (split == c) & (frame_subject == s)).sum())
                                       for c in (0, 1, 2, 3, -1)} for s in subj_names}
    counts['n_dropped_training_trials'] = n_dropped_trials
    counts['n_dropped_training_frames'] = int(drop.sum())
    counts['note'] = ('S4 subset of %s: usable counts recomputed; n_norm_frames and norm are the parent\'s '
                      '(parent normalisation kept)' % os.path.basename(parent))
    m['counts'] = counts
    m['s4'] = {'parent': os.path.abspath(parent), 'parent_created': meta.get('created'), 'size': k, 'draw': j,
               'train_subjects': list(chosen), 'parent_train_subjects': sorted(set(str(s) for s in frame_subject[frames['split'] == 0])),
               'rng': 'numpy default_rng([size, draw]).choice(n_parent_train, size, replace=False), sorted',
               'arrays': 'relative symlinks to the parent arrays',
               'note': ('meta.norm is the parent\'s (training statistics of all 8 training subjects); data_loading '
                        'recomputes model D\'s extra-input statistics over the child\'s training rows'),
               'source': 'dimitrov/PRE_SPEC.md Secondary outcomes S4; PLAN_multi_dataset.md S4'}
    m['split_definition'] = dict(m.get('split_definition') or {})
    m['split_definition']['s4_subset'] = {'size': k, 'draw': j, 'train_subjects': list(chosen)}
    with open(os.path.join(tmp, 'meta.json'), 'w') as f:
        json.dump(m, f, indent=1)
    os.rename(tmp, child)
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--parent', required=True)
    ap.add_argument('--selection', required=True, help='selection.json of evaluate_dim.py --select-stage1')
    ap.add_argument('--configs-src', required=True, help='stage-1 config directory (hparams of the selected configs)')
    ap.add_argument('--out-data', required=True, help='directory that receives n<k>_d<j>/ (sibling of the parent\'s parent)')
    ap.add_argument('--out-configs', required=True, help='config root; writes <out-configs>/stage4/')
    ap.add_argument('--created', required=True)
    ap.add_argument('--sizes', default='1,2,4')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--models', default=','.join(ARMS))
    ap.add_argument('--lumi-data', default='data/s4', help='child dataset root as seen from the LUMI work dir')
    ap.add_argument('--lumi-results', default='results_s4')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)

    parent = os.path.abspath(args.parent)
    sizes = [int(s) for s in args.sizes.split(',') if s]
    models = [m for m in args.models.split(',') if m]
    for m in models:
        if m not in ARMS:
            raise SystemExit('model %r is not an arm (%s)' % (m, ','.join(ARMS)))
    meta, frames, rows, fields, usable = load_parent(parent)
    trial_subject = np.array([r['subject'] for r in rows])
    train_subjects = sorted(set(str(s) for s in trial_subject[frames['trial_id'][frames['split'] == SD.SPLIT_TRAIN]]))
    val_subjects = SD.val_subject_names()
    if set(train_subjects) & set(val_subjects):
        raise SystemExit('training subjects overlap the validation subjects')
    print('parent %s (created %s): %d training subjects %s; val %s' % (parent, meta.get('created'), len(train_subjects),
                                                                       train_subjects, val_subjects))
    for k in sizes:
        if not 1 <= k < len(train_subjects):
            raise SystemExit('size %d must be between 1 and %d (the %d-subject point is the parent experiment)'
                             % (k, len(train_subjects) - 1, len(train_subjects)))
    sel = MC.load_selection(args.selection)
    missing = [m for m in models if m not in sel]
    if missing:
        print('WARNING: no selection for %s: skipped' % ','.join(missing))
        models = [m for m in models if m in sel]
    hparams = {}
    for m in models:
        src = os.path.join(args.configs_src, '%s_%s_s0.json' % (m, sel[m]))
        with open(src) as f:
            cfg = json.load(f)
        if cfg.get('model') != m or cfg.get('config_id') != sel[m]:
            raise SystemExit('%s: model/config_id mismatch' % src)
        hparams[m] = cfg['hparams']

    os.makedirs(args.out_data, exist_ok=True)
    cfg_dir = os.path.join(args.out_configs, 'stage4')
    chunk_dir = os.path.join(cfg_dir, 'chunks')
    if os.path.exists(cfg_dir):
        if not args.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % cfg_dir)
        shutil.rmtree(cfg_dir)
    os.makedirs(chunk_dir)
    runs = []
    plan = []
    for k in sizes:
        for j in range(args.draws):
            chosen = draw_subjects(train_subjects, k, j)
            child = os.path.join(args.out_data, 'n%d_d%d' % (k, j))
            counts = write_child(parent, child, meta, frames, rows, fields, usable, chosen, k, j, args.created, args.overwrite)
            n_train = counts['usable_by_split']['train']
            print('n%d_d%d: train subjects %s, usable train frames %d (val %d, test_primary %d, test_secondary %d), '
                  'dropped %d trials' % (k, j, chosen, n_train, counts['usable_by_split']['val'],
                                         counts['usable_by_split']['test_primary'], counts['usable_by_split']['test_secondary'],
                                         counts['n_dropped_training_trials']))
            for m in models:
                run_name = 's4_n%d_d%d_%s_%s_s%d' % (k, j, m, sel[m], j)
                cfg = MC.make_config(m, sel[m], hparams[m], j, '%s/n%d_d%d' % (args.lumi_data.rstrip('/'), k, j), args.lumi_results)
                cfg['run_name'] = run_name
                cfg['out'] = '%s/%s' % (args.lumi_results.rstrip('/'), run_name)
                cfg['s4'] = {'size': k, 'draw': j, 'train_subjects': chosen, 'parent_dataset_created': meta.get('created')}
                path = os.path.join(cfg_dir, run_name + '.json')
                with open(path, 'w') as f:
                    json.dump(cfg, f, indent=1)
                runs.append((m, run_name, path))
                plan.append({'run_name': run_name, 'model': m, 'config_id': sel[m], 'size': k, 'draw': j, 'seed': j,
                             'train_subjects': ' '.join(chosen), 'n_train_frames': n_train})
    # chunks
    g_runs = [r for r in runs if r[0] == 'G']
    other = [r for r in runs if r[0] != 'G']
    chunks = []
    for group, lst in (('other', other), ('G', g_runs)):
        per = PER_CHUNK[group]
        for a in range(0, len(lst), per):
            chunks.append((group, lst[a:a + per]))
    rel_cfg = os.path.relpath(cfg_dir, args.out_configs)
    lines = []
    for i, (group, lst) in enumerate(chunks):
        with open(os.path.join(chunk_dir, 'chunk_%03d.txt' % i), 'w') as f:
            for m, run_name, path in lst:
                f.write('configs/%s/%s.json\n' % (rel_cfg, run_name))
    ranges = {}
    for i, (group, lst) in enumerate(chunks):
        ranges.setdefault(group, []).append(i)
    for group, idx in ranges.items():
        lines.append('sbatch --array=%d-%d --export=ALL,STAGE=4,NPAR=%d scripts/lumi/stage.sbatch   # %s chunks, %d runs'
                     % (idx[0], idx[-1], NPAR[group], group, sum(len(chunks[i][1]) for i in idx)))
    with open(os.path.join(cfg_dir, 'plan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(plan[0].keys()))
        w.writeheader()
        w.writerows(plan)
    with open(os.path.join(cfg_dir, 'submit.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    by_model = {}
    for m, _, _ in runs:
        by_model[m] = by_model.get(m, 0) + 1
    print('%d configs in %s (%s); %d chunks' % (len(runs), cfg_dir, ', '.join('%s %d' % kv for kv in sorted(by_model.items())), len(chunks)))
    for l in lines:
        print(l)
    return 0


if __name__ == '__main__':
    sys.exit(main())
