#!/usr/bin/env python3
"""Regression test for the `extra` hparam (camargo/PRE_SPEC.md A11 items 3-4, dimitrov D5 item 4).

Trains tiny runs of A, B, D and G twice on the local Dimitrov dataset (CPU, 2 epochs, 20 000
training rows) with the OLD scripts snapshot and with the NEW camargo/scripts, and asserts that
idx_*.npy and pred_*.npy are bitwise identical and that the metrics agree exactly (apart from
timing, resources and the fingerprint, which includes the code hash).  Also checks that the new
code with the explicit default (`extra: all` for D, `extra: none` for A) reproduces the implicit
default bitwise, and that B/G with `extra: all` and D with `extra: tau0` run and have the
expected input widths.

Usage: python3 -I -B test_extra_regression.py --old OLD_SCRIPTS --new NEW_SCRIPTS --dataset DIR
                                               --work WORKDIR --report REPORT.txt
"""
import argparse, csv, datetime, json, os, subprocess, sys
import numpy as np

MODELS = {
    'A': {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 512, 'patience': 30, 'max_epochs': 2},
    'B': {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 512, 'patience': 30, 'max_epochs': 2},
    'D': {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 512, 'patience': 30, 'max_epochs': 2},
    'G': {'channels': 8, 'levels': 2, 'lr': 1e-3, 'batch': 256, 'patience': 30, 'max_epochs': 2,
          'tile_len': 64},
}
SPLITS = ('val', 'test_primary', 'test_secondary')
SKIP_METRIC_KEYS = {'train_seconds', 'total_seconds', 'resources', 'fingerprint', 'device_name',
                    'extra_inputs', 'n_extra_cols', 'run_name', 'config_id'}
LINES = []


def say(s=''):
    print(s, flush=True)
    LINES.append(s)


def run_train(scripts, cfg_path, dataset, out, max_frames):
    env = dict(os.environ, CAMARGO_TCN_CONV='gemm', PYTHONHASHSEED='0')
    cmd = [sys.executable, '-I', '-B', '-u', os.path.join(scripts, 'train.py'), '--config', cfg_path,
           '--dataset', dataset, '--out', out, '--device', 'cpu', '--max-frames', str(max_frames)]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=scripts)
    with open(os.path.join(out, 'stdout.txt'), 'w') as fh:
        fh.write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    if r.returncode != 0:
        say(f'  FAILED ({r.returncode}): {cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    return r.returncode == 0


def load(path):
    return np.load(path, allow_pickle=False)


def strip(d):
    """metrics.json without timing / code-dependent fields (recursively keeps numbers and labels)."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k not in SKIP_METRIC_KEYS}
    return d


def deep_equal(a, b, path='', diffs=None):
    if diffs is None:
        diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            diffs.append(f'{path}: keys {sorted(set(a) ^ set(b))}')
        for k in sorted(set(a) & set(b)):
            deep_equal(a[k], b[k], f'{path}.{k}', diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f'{path}: lengths {len(a)} {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            deep_equal(x, y, f'{path}[{i}]', diffs)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            diffs.append(f'{path}: {a!r} != {b!r}')
    elif a != b:
        diffs.append(f'{path}: {a!r} != {b!r}')
    return diffs


def curve_rows(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return [{k: v for k, v in r.items() if k != 'seconds'} for r in rows]


def compare(out_a, out_b, label):
    ok = True
    for s in SPLITS:
        for kind in ('idx', 'pred'):
            a, b = load(os.path.join(out_a, f'{kind}_{s}.npy')), load(os.path.join(out_b, f'{kind}_{s}.npy'))
            same = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)
            bitwise = same and a.tobytes() == b.tobytes()
            say(f'  {label} {kind}_{s}: shape {tuple(a.shape)} {a.dtype} bitwise identical: {bitwise}')
            ok &= bitwise
    with open(os.path.join(out_a, 'metrics.json')) as fh:
        ma = json.load(fh)
    with open(os.path.join(out_b, 'metrics.json')) as fh:
        mb = json.load(fh)
    diffs = deep_equal(strip(ma), strip(mb))
    say(f'  {label} metrics.json (without timing/resources/fingerprint): {"identical" if not diffs else "DIFFERS"}')
    for d in diffs[:20]:
        say('    ' + d)
    ok &= not diffs
    ca, cb = curve_rows(os.path.join(out_a, 'curve.csv')), curve_rows(os.path.join(out_b, 'curve.csv'))
    say(f'  {label} curve.csv (without seconds): {"identical" if ca == cb else "DIFFERS"} ({len(ca)} epochs)')
    ok &= ca == cb
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--new', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--max-frames', type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    say(f'extra-hparam regression test, {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}')
    say(f'old scripts: {a.old}\nnew scripts: {a.new}\ndataset: {a.dataset}\n'
        f'device cpu, max_frames {a.max_frames}, CAMARGO_TCN_CONV=gemm, 2 epochs')
    import hashlib
    for nm in ('data_loading.py', 'models.py', 'train.py'):
        for tag, d in (('old', a.old), ('new', a.new)):
            with open(os.path.join(d, nm), 'rb') as fh:
                say(f'  sha256 {tag} {nm}: {hashlib.sha256(fh.read()).hexdigest()[:16]}')
    all_ok = True

    def cfg_file(name, hp, cid):
        cfg = {'run_name': f'{name}_{cid}_s0', 'model': name, 'seed': 0, 'config_id': cid, 'hparams': hp,
               'dataset': a.dataset, 'out': os.path.join(a.work, 'unused')}
        p = os.path.join(a.work, f'{name}_{cid}.json')
        with open(p, 'w') as fh:
            json.dump(cfg, fh, indent=1)
        return p

    # 1. old vs new, implicit extra (the Step-24 / A7 code path)
    say('\n[1] old snapshot vs new code, no `extra` key (must be bitwise identical)')
    for name, hp in MODELS.items():
        p = cfg_file(name, hp, 'reg')
        outs = {}
        for tag, d in (('old', a.old), ('new', a.new)):
            outs[tag] = os.path.join(a.work, f'{name}_reg_{tag}')
            os.makedirs(outs[tag], exist_ok=True)
            if not run_train(d, p, a.dataset, outs[tag], a.max_frames):
                all_ok = False
        if all(os.path.exists(os.path.join(o, 'done.txt')) for o in outs.values()):
            all_ok &= compare(outs['old'], outs['new'], f'{name}')
        else:
            say(f'  {name}: a run did not finish')
            all_ok = False

    # 2. new code, explicit default == implicit default
    say('\n[2] new code: explicit `extra` default vs implicit (must be bitwise identical)')
    for name, xs in (('D', 'all'), ('A', 'none'), ('G', 'none'), ('B', 'none')):
        hp = dict(MODELS[name], extra=xs)
        p = cfg_file(name, hp, f'x{xs}')
        out = os.path.join(a.work, f'{name}_x{xs}_new')
        os.makedirs(out, exist_ok=True)
        if run_train(a.new, p, a.dataset, out, a.max_frames):
            all_ok &= compare(os.path.join(a.work, f'{name}_reg_new'), out, f'{name} extra={xs}')
        else:
            all_ok = False

    # 3. new variants run and have the expected widths
    say('\n[3] new code: the physinputs variants train and report the expected input widths')
    expect = {'tau0': 51, 'Bg': 66, 'all': 69}
    for name, xs in (('D', 'tau0'), ('D', 'Bg'), ('G', 'all'), ('G', 'tau0'), ('B', 'all')):
        hp = dict(MODELS[name], extra=xs)
        p = cfg_file(name, hp, f'x{xs}')
        out = os.path.join(a.work, f'{name}_x{xs}_new')
        os.makedirs(out, exist_ok=True)
        if not run_train(a.new, p, a.dataset, out, a.max_frames):
            all_ok = False
            continue
        with open(os.path.join(out, 'metrics.json')) as fh:
            m = json.load(fh)
        with open(os.path.join(out, 'stdout.txt')) as fh:
            txt = fh.read()
        width = None
        for line in txt.splitlines():
            if 'MLP ' in line and '->' in line:
                width = int(line.split('MLP ')[1].split(' ->')[0])
            if 'TCN in ' in line:
                width = int(line.split('TCN in ')[1].split(' ch')[0])
        ok = (m.get('extra_inputs') == xs and m.get('n_extra_cols') == expect[xs] - 48 and width == expect[xs]
              and all(np.isfinite(load(os.path.join(out, f'pred_{s}.npy'))).all() for s in SPLITS))
        say(f'  {name} extra={xs}: input width {width} (expected {expect[xs]}), metrics extra_inputs '
            f'{m.get("extra_inputs")}, n_extra_cols {m.get("n_extra_cols")}, finite predictions: {ok}')
        all_ok &= ok
        # the variant must differ from the base run (it sees different inputs)
        base = os.path.join(a.work, f'{name}_reg_new', 'pred_val.npy')
        if os.path.exists(base):
            same = np.array_equal(load(base), load(os.path.join(out, 'pred_val.npy')))
            say(f'    pred_val identical to the base {name} run: {same} (expected False)')
            all_ok &= not same

    say(f'\nRESULT: {"PASS" if all_ok else "FAIL"}')
    os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
    with open(a.report, 'w') as fh:
        fh.write('\n'.join(LINES) + '\n')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
