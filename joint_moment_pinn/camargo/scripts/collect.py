#!/usr/bin/env python3
"""collect.py - one CSV row per run directory and a printed list of unfinished runs.

Usage
  python3 -I collect.py --results RESULTS --out runs.csv [--configs CONFIG_DIR ...] [--quiet]
      [--include-test]

- Run directory = an immediate subdirectory of RESULTS holding config.json, metrics.json,
  log.txt or done.txt (model, config_id and seed come from config.json, else from the directory
  name <model>_<config_id>_s<seed>, else from the --configs file of that run).
  Status: done (done.txt exists), incomplete (directory without done.txt: running, failed or
  killed), not_started (only with --configs: a config whose out directory does not exist under
  RESULTS).
- Columns: run_name, model, config_id, seed, status, done (1/0), has_metrics, the main metrics
  (selection_metric, best_epoch, train_seconds, n_params, device, n_train_frames), hp.<name> for
  every hyper-parameter, override.<name> for the overrides recorded in config.json, then every
  other metrics.json entry flattened with '.' (e.g. val.all.pooled,
  val.stance.knee_angle_r; lists are written as JSON), plus curve_rows (data rows of curve.csv)
  and, for runs that are not done, last_log_line.  Blinding: the test_primary.* and
  test_secondary.* entries are left out unless --include-test (stage 1 is monitored and selected
  on validation numbers only; evaluate.py recomputes everything from the prediction files).
- Prints counts per model and status, the unfinished runs with the last line of their log.txt,
  and (unless --quiet) a short table of the finished runs (val pooled RMSE, train_seconds,
  best_epoch, n_train_frames, device).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import glob
import json
import re

RUN_FILES = ('config.json', 'metrics.json', 'log.txt', 'done.txt')
FIRST = ['run_name', 'model', 'config_id', 'seed', 'status', 'done', 'has_metrics',
         'selection_metric', 'best_epoch', 'train_seconds', 'n_params', 'device',
         'n_train_frames']
MODEL_ORDER = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'oracle')
RUN_RE = re.compile(r'^(A|B|C|D|E|F|G|H|oracle)_(.+)_s(\d+)$')
TEST_PREFIXES = ('test_primary.', 'test_secondary.', 'metrics.test_primary.',
                 'metrics.test_secondary.')


def flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = prefix + str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key + '.'))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def last_log_line(path):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8000))
            lines = [ln.strip() for ln in f.read().decode('utf-8', 'replace').splitlines()]
    except OSError:
        return ''
    lines = [ln for ln in lines if ln]
    return lines[-1][:200] if lines else ''


def curve_rows(path):
    try:
        with open(path) as f:
            return max(0, sum(1 for ln in f if ln.strip()) - 1)
    except OSError:
        return ''


def row_from_config(cfg, row):
    for k in ('run_name', 'model', 'config_id', 'seed', 'dataset', 'out'):
        if k in cfg:
            row[k] = cfg[k]
    for k, v in (cfg.get('hparams') or {}).items():
        row['hp.' + k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    for k, v in (cfg.get('overrides') or {}).items():
        row['override.' + k] = json.dumps(v) if isinstance(v, (list, dict)) else v


def collect(results, config_dirs, include_test=False):
    rows = {}
    if os.path.isdir(results):
        for name in sorted(os.listdir(results)):
            d = os.path.join(results, name)
            if not os.path.isdir(d) or not any(os.path.exists(os.path.join(d, f))
                                               for f in RUN_FILES):
                continue
            row = {'run_name': name}
            mt = RUN_RE.match(name)
            if mt:  # fallback when config.json is missing (crash before the child wrote it)
                row.update(model=mt.group(1), config_id=mt.group(2), seed=int(mt.group(3)))
            cfg = read_json(os.path.join(d, 'config.json'))
            if isinstance(cfg, dict):
                row_from_config(cfg, row)
                row['has_config'] = 1
            row['run_name'] = name
            done = os.path.exists(os.path.join(d, 'done.txt'))
            met = read_json(os.path.join(d, 'metrics.json'))
            row['done'] = int(done)
            row['status'] = 'done' if done else 'incomplete'
            row['has_metrics'] = int(isinstance(met, dict))
            if isinstance(met, dict):
                for k, v in flatten(met).items():
                    if not include_test and k.startswith(TEST_PREFIXES):
                        continue
                    if k in row:
                        if row[k] != v:
                            row['metrics.' + k] = v
                    else:
                        row[k] = v
            row['curve_rows'] = curve_rows(os.path.join(d, 'curve.csv'))
            if not done:
                row['last_log_line'] = last_log_line(os.path.join(d, 'log.txt'))
            rows[name] = row
    for cdir in config_dirs or []:
        for p in sorted(glob.glob(os.path.join(cdir, '*.json'))):
            cfg = read_json(p)
            if not isinstance(cfg, dict) or 'run_name' not in cfg:
                continue
            name = os.path.basename(str(cfg.get('out', cfg['run_name'])).rstrip('/')) \
                or cfg['run_name']
            if name in rows:
                if not rows[name].get('has_config'):
                    filled = {}
                    row_from_config(cfg, filled)
                    for k, v in filled.items():
                        rows[name].setdefault(k, v)
                continue
            row = {}
            row_from_config(cfg, row)
            row.update({'run_name': name, 'done': 0, 'status': 'not_started',
                        'has_metrics': 0})
            rows[name] = row
    return [rows[k] for k in sorted(rows, key=lambda n: (model_rank(rows[n].get('model')), n))]


def model_rank(m):
    return MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER)


def column_order(rows):
    keys = set()
    for r in rows:
        keys.update(r)
    keys.discard('has_config')
    first = [k for k in FIRST if k in keys]
    rest = keys - set(first)
    hp = sorted(k for k in rest if k.startswith('hp.'))
    ov = sorted(k for k in rest if k.startswith('override.'))
    sets = []
    for s in ('val.', 'test_primary.', 'test_secondary.'):
        sets += sorted(k for k in rest if k.startswith(s))
    other = sorted(rest - set(hp) - set(ov) - set(sets))
    return first + hp + ov + sets + other


def fmt(v, spec):
    if v is None or v == '':
        return '-'
    try:
        return spec % v
    except TypeError:
        return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Collect run directories into one CSV.')
    ap.add_argument('--results', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--configs', nargs='*', default=None,
                    help='config dirs (e.g. configs/stage1): list runs not started yet')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--include-test', action='store_true',
                    help='also write the test_primary/test_secondary metrics (unblinded)')
    args = ap.parse_args(argv)
    rows = collect(os.path.abspath(args.results), args.configs, args.include_test)
    cols = column_order(rows)
    od = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(od, exist_ok=True)
    tmp = os.path.abspath(args.out) + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, restval='', extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if v is None else v) for k, v in r.items() if k != 'has_config'})
    os.replace(tmp, os.path.abspath(args.out))

    n_done = sum(r['done'] for r in rows)
    print('%d runs in %s: %d done, %d unfinished -> %s'
          % (len(rows), args.results, n_done, len(rows) - n_done, args.out))
    per = {}
    for r in rows:
        m = r.get('model', '?')
        per.setdefault(m, [0, 0])
        per[m][0] += r['done']
        per[m][1] += 1
    print('  done/total per model: ' + ', '.join(
        '%s %d/%d' % (m, per[m][0], per[m][1]) for m in sorted(per, key=model_rank)))
    unfinished = [r for r in rows if not r['done']]
    if unfinished:
        print('unfinished runs:')
        for r in unfinished:
            print('  %-40s %-11s %s' % (r['run_name'], r['status'], r.get('last_log_line', '')))
    if not args.quiet:
        fin = [r for r in rows if r['done']]
        if fin:
            print('%-40s %9s %9s %6s %10s %s' % ('finished run', 'val_rmse', 'train_s', 'epoch',
                                               'n_train', 'device'))
            for r in fin:
                print('%-40s %9s %9s %6s %10s %s' % (
                    r['run_name'], fmt(r.get('selection_metric'), '%.4f'),
                    fmt(r.get('train_seconds'), '%.1f'), fmt(r.get('best_epoch'), '%d'),
                    fmt(r.get('n_train_frames'), '%d'), r.get('device', '-')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
