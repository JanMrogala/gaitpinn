#!/usr/bin/env python3
"""End-to-end test of model G (tile-based shared sequence computation) in train.py, on the CPU.

    python -I -B tests/test_g_training.py [--work DIR]

Builds a synthetic dataset_v1 (synth_npz.py + build_dataset.py, 4 subjects) in WORK (default: the
gseq scratch directory of this project), then
  1. trains G c64_L4 for 2 epochs in-process (train.main) while recording every optimiser step's
     tiles (train.tile_step wrapped): per epoch every tile with >= 1 training row is used exactly
     once, every training row lies in exactly one used tile, the per-step training-row counts equal
     the device mask counts, and curve.csv train_loss = sum(step loss x rows) / rows;
  2. the predictions written by train.py (pred_<split>.npy, idx_<split>.npy) equal the per-row
     window computation TCN.forward() (201-frame edge-replicated windows, gather_windows) of
     model.pt within 1e-4, and idx_<split>.npy are the dataset's selected rows; metrics.json has
     the window keys and tile_len, tiles_per_step, halo, n_tiles_train, n_tiles_eval;
  3. --max-frames M (G): whole tiles in the [seed, 1] permutation until >= M training rows; the
     training rows are exactly the selected rows of those tiles and the prefix is minimal;
  4. resume: CAMARGO_TRAIN_STOP_AFTER_EPOCH=1 (exit 75), then a rerun, gives predictions identical
     (<= 1e-6) to the uninterrupted 2-epoch run (subprocesses, same thread count);
  5. a run with CAMARGO_TCN_CONV=gemm (convolutions as matrix products) writes predictions equal to
     the per-row window forward() of its model.pt within 1e-4;
  6. evaluate.py runs on a results directory holding the trained G run plus synthetic results of
     the other models (pred = Y + noise, written here in the run output format) and counts the G
     run as usable.
Exit code 0 when every check passes; one PASS/FAIL line per check.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402

DEFAULT_WORK = ('/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/'
                'bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/gseq/test_g_training')
PY = sys.executable
THREADS = '4'
FAILS = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def build_dataset(work):
    npz, ds = os.path.join(work, 'synth_npz'), os.path.join(work, 'ds_synth')
    for d in (npz, ds):
        shutil.rmtree(d, ignore_errors=True)
    subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'synth_npz.py'), '--out', npz, '--subjects',
                    '4'], check=True, capture_output=True, cwd=work)
    subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'build_dataset.py'), '--npz-root', npz,
                    '--out', ds, '--created', '2026-10-20T00:00:00Z', '--workers', '2'],
                   check=True, capture_output=True, cwd=work)
    return ds


def write_config(work, ds, name, out, hp):
    cfg = {'run_name': name, 'model': 'G', 'seed': 0, 'config_id': name[2:-3], 'hparams': hp,
           'dataset': ds, 'out': out}
    path = os.path.join(work, name + '.json')
    with open(path, 'w') as f:
        json.dump(cfg, f)
    return path


def run_recorded(argv):
    """train.main(argv) in-process; returns the list of (first rows, n_sel, mask count) per step."""
    steps = []
    orig = T.tile_step

    def rec(model, opt, dd, first_t, tile_len, train_mask, n_sel):
        _, rows, in_trial = dd.gather_tiles(first_t, tile_len, model.net.halo)
        steps.append([first_t.cpu().numpy().copy(), int(n_sel),
                      int((train_mask[rows] & in_trial).sum())])
        loss = orig(model, opt, dd, first_t, tile_len, train_mask, n_sel)
        steps[-1].append(float(loss.detach()))
        return loss
    T.tile_step = rec
    try:
        rc = T.main(argv)
    finally:
        T.tile_step = orig
    return rc, steps


def windowed_predictions(ds, out_dir, hp):
    """Per-row window computation (TCN.forward on gather_windows) of model.pt for every split."""
    dd = ds.to_device('cpu', fields=('X', 'Y'), windows=True)
    model = M.build_model('G', hp, in_dim=int(dd.X.shape[1]))
    model.load_state_dict(torch.load(os.path.join(out_dir, 'model.pt'), weights_only=True))
    model.eval()
    lo, hi = model.window_offsets
    out = {}
    with torch.no_grad():
        for s in DL.EVAL_SPLITS:
            rows = ds.indices(s)
            p = np.empty((rows.size, 3), dtype=np.float32)
            for a in range(0, rows.size, 2048):
                r = dd.rows(rows[a:a + 2048])
                x, _ = dd.gather_windows(r, lo, hi)
                p[a:a + r.shape[0]] = model.predict(x).numpy()
            out[s] = (rows, p)
    return out


def fake_run(res, ds, model, cid, sigma, seed=0):
    """A synthetic finished run in the run output format: pred = Y + sigma * noise."""
    name = f'{model}_{cid}_s{seed}'
    d = os.path.join(res, name)
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(abs(hash(name)) % (2 ** 32))
    met = {'run_name': name, 'model': model, 'config_id': cid, 'seed': seed, 'units': 'N m/kg',
           'target_names': ds.target_names}
    for s in DL.EVAL_SPLITS:
        rows = ds.indices(s)
        y = np.asarray(ds.Y[rows], dtype=np.float32)
        pred = y if model == 'oracle' else (y + sigma * rng.standard_normal(y.shape)).astype(np.float32)
        np.save(os.path.join(d, f'idx_{s}.npy'), rows.astype(np.int32))
        np.save(os.path.join(d, f'pred_{s}.npy'), pred.astype(np.float32))
        met[s] = T.compute_metrics(pred, y, ds.stance(rows), ds.target_names)
    met.update(selection_metric=met['val']['all']['pooled'], best_epoch=1, train_seconds=1.0,
               n_params=10, device='cpu', n_train_frames=int(ds.indices('train').size))
    with open(os.path.join(d, 'metrics.json'), 'w') as f:
        json.dump(T.clean_json(met), f)
    with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump({'run_name': name, 'model': model, 'seed': seed, 'config_id': cid, 'hparams': {},
                   'dataset': 'data/dataset_v1', 'out': f'results/{name}'}, f)
    with open(os.path.join(d, 'curve.csv'), 'w') as f:
        f.write(T.CURVE_HEADER + '\n')
    with open(os.path.join(d, 'done.txt'), 'w') as f:
        f.write(name + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default=DEFAULT_WORK)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    ds_dir = build_dataset(work)
    ds = DL.load_dataset(ds_dir)
    train_rows = ds.indices('train')
    hp = {'channels': 64, 'levels': 4, 'lr': 1e-3}
    hp_full = M.resolve_hparams('G', hp)
    T_len = hp_full['tile_len']
    S = hp_full['batch'] // T_len

    # ---------------------------------------------------------------- 1. full 2-epoch run
    out_full = os.path.join(work, 'res', 'G_c64_L4_lr1e-3_s0')
    shutil.rmtree(out_full, ignore_errors=True)
    cfg = write_config(work, ds_dir, 'G_c64_L4_lr1e-3_s0', out_full, hp)
    # sequence_loss: masked MSE; NaN targets outside the mask reach neither loss nor gradient
    g = torch.Generator().manual_seed(0)
    pred = torch.randn(3, 8, 3, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randn(3, 8, 3, generator=g, dtype=torch.float64)
    mask = torch.rand(3, 8, generator=g) < 0.5
    y[~mask] = float('nan')
    loss = T.sequence_loss(pred, y, mask, int(mask.sum()))
    loss.backward()
    ref = torch.mean((pred.detach()[mask] - y[mask]) ** 2)
    check(abs(float(loss) - float(ref)) < 1e-12 and bool(torch.isfinite(pred.grad).all())
          and float(pred.grad[~mask].abs().max()) == 0.0,
          f'sequence_loss = MSE over the masked rows ({float(loss):.6f} = {float(ref):.6f}); '
          'gradient finite, zero outside the mask')

    rc, steps = run_recorded(['--config', cfg, '--max-epochs', '2', '--device', 'cpu',
                              '--threads', THREADS, '--no-resume'])
    check(rc == 0 and os.path.exists(os.path.join(out_full, 'done.txt')), 'train.py G 2 epochs finished')
    tl = ds.tiles(train_rows, T_len)
    curve = list(csv.DictReader(open(os.path.join(out_full, 'curve.csv'))))
    n_steps = -(-tl.n_tiles // S)
    check(len(steps) == 2 * n_steps, f'{len(steps)} steps recorded = 2 epochs x {n_steps} steps '
                                     f'({tl.n_tiles} tiles, {S} per step)')
    for ep in range(2):
        st = steps[ep * n_steps:(ep + 1) * n_steps]
        firsts = np.concatenate([x[0] for x in st])
        ok_tiles = np.array_equal(np.sort(firsts), tl.first)
        cover = np.zeros(ds.n_frames, dtype=np.int64)
        tile_end = dict(zip(tl.first.tolist(), tl.end.tolist()))
        for f in firsts.tolist():
            cover[f:tile_end[f]] += 1
        ok_rows = bool((cover[train_rows] == 1).all())
        ok_counts = all(x[1] == x[2] for x in st) and sum(x[1] for x in st) == train_rows.size
        ok_size = all(x[0].size == S for x in st[:-1]) and 1 <= st[-1][0].size <= S
        ep_loss = sum(x[3] * x[1] for x in st) / sum(x[1] for x in st)
        c_loss = float(curve[ep]['train_loss']) if len(curve) > ep else float('nan')
        check(ok_tiles, f'epoch {ep + 1}: each of the {tl.n_tiles} training tiles used exactly once')
        check(ok_rows, f'epoch {ep + 1}: every one of the {train_rows.size} training rows lies in '
                       'exactly one used tile')
        check(ok_counts, f'epoch {ep + 1}: per-step training-row counts (host) = device mask counts, '
                         f'sum = {train_rows.size}')
        check(ok_size, f'epoch {ep + 1}: steps of {S} tiles, last step {st[-1][0].size}')
        check(abs(ep_loss - c_loss) <= 1e-6 * max(1.0, abs(c_loss)),
              f'epoch {ep + 1}: curve.csv train_loss {c_loss:.8g} = row-weighted mean of the step '
              f'losses {ep_loss:.8g}')
    if len(steps) >= 2 * n_steps:
        same = all(np.array_equal(steps[i][0], steps[n_steps + i][0]) for i in range(n_steps))
        check(not same, 'the two epochs use different tile permutations')
    check(len(curve) == 2 and all(float(r['train_loss']) > 0 for r in curve),
          f'curve.csv has 2 epochs, train_loss {[r["train_loss"] for r in curve]}')

    met = json.load(open(os.path.join(out_full, 'metrics.json')))
    keys = ('receptive_field', 'input_offsets', 'window', 'window_padding', 'window_clipped',
            'tile_len', 'tiles_per_step', 'halo', 'n_tiles_train', 'n_tiles_eval', 'eval_batch',
            'selection_metric', 'best_epoch', 'n_train_frames')
    check(all(k in met for k in keys) and met['tile_len'] == T_len and met['tiles_per_step'] == S
          and met['halo'] == 60 and met['n_tiles_train'] == tl.n_tiles
          and met['n_train_frames'] == train_rows.size and met['receptive_field'] == 121
          and met['input_offsets'] == [-60, 60]
          and met['n_tiles_eval'] == {s: ds.tiles(ds.indices(s), T_len).n_tiles for s in DL.EVAL_SPLITS},
          'metrics.json keys: ' + ', '.join(f'{k}={met.get(k)}' for k in keys[5:10]))

    # ---------------------------------------------------------------- 2. predictions = windows
    win = windowed_predictions(ds, out_full, hp)
    for s in DL.EVAL_SPLITS:
        rows, p_win = win[s]
        idx = np.load(os.path.join(out_full, f'idx_{s}.npy'), allow_pickle=False)
        pred = np.load(os.path.join(out_full, f'pred_{s}.npy'), allow_pickle=False)
        d = float(np.abs(pred.astype(np.float64) - p_win).max())
        check(np.array_equal(idx, rows) and pred.dtype == np.float32 and d <= 1e-4,
              f'{s}: {rows.size} rows, train.py tile predictions vs per-row window forward(): '
              f'max abs diff {d:.3g} <= 1e-4')
    # metrics.json val RMSE agrees with the windowed predictions
    rows, p_win = win['val']
    e = p_win.astype(np.float64) - np.asarray(ds.Y[rows], dtype=np.float64)
    rm = float(np.sqrt((e * e).mean()))
    check(abs(rm - met['val']['all']['pooled']) <= 1e-5,
          f'val pooled RMSE windowed {rm:.6f} = metrics.json {met["val"]["all"]["pooled"]:.6f}')

    # ---------------------------------------------------------------- 3. --max-frames
    M_frames = 5000
    out_mf = os.path.join(work, 'mf', 'G_c64_L4_lr1e-3_s0')
    shutil.rmtree(out_mf, ignore_errors=True)
    cfg_mf = write_config(work, ds_dir, 'G_c64_L4_lr1e-3_s0', out_mf, hp)
    rc, st = run_recorded(['--config', cfg_mf, '--max-epochs', '1', '--max-frames', str(M_frames),
                           '--device', 'cpu', '--threads', THREADS, '--no-resume'])
    met_mf = json.load(open(os.path.join(out_mf, 'metrics.json')))
    order = np.random.default_rng([0, 1]).permutation(tl.n_tiles)
    cum = np.cumsum(tl.n_sel[order])
    k = int(np.searchsorted(cum, M_frames)) + 1
    used = np.concatenate([x[0] for x in st])
    exp_tiles = np.sort(tl.first[order[:k]])
    used_rows = np.concatenate([np.arange(f, tl.end[np.searchsorted(tl.first, f)]) for f in used])
    sel_rows = np.intersect1d(used_rows, train_rows)
    check(rc == 0 and met_mf['n_train_frames'] >= M_frames
          and met_mf['n_train_frames'] == int(cum[k - 1]) and cum[k - 2] < M_frames,
          f'--max-frames {M_frames}: {met_mf["n_train_frames"]} training rows (>= {M_frames}; '
          f'minimal tile prefix, {k} of {tl.n_tiles} tiles)')
    check(np.array_equal(np.sort(used), exp_tiles) and sel_rows.size == met_mf['n_train_frames']
          and sum(x[1] for x in st) == sel_rows.size and all(x[1] == x[2] for x in st),
          '--max-frames: the epoch used exactly the chosen tiles; loss rows = their training rows')

    # ---------------------------------------------------------------- 4. resume
    def sub_run(out, extra_env=None):
        env = dict(os.environ)
        env.pop(T.STOP_ENV, None)
        env.update(extra_env or {})
        cfg_s = write_config(work, ds_dir, 'G_c64_L4_lr1e-3_s0', out, hp)
        return subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'train.py'), '--config', cfg_s,
                               '--max-epochs', '2', '--device', 'cpu', '--threads', THREADS],
                              capture_output=True, text=True, env=env, cwd=work)
    out_u = os.path.join(work, 'resume', 'uninterrupted')
    out_r = os.path.join(work, 'resume', 'resumed')
    for d in (out_u, out_r):
        shutil.rmtree(d, ignore_errors=True)
    r_u = sub_run(out_u)
    r1 = sub_run(out_r, {T.STOP_ENV: '1'})
    has_ck = os.path.exists(os.path.join(out_r, 'ckpt.pt'))
    r2 = sub_run(out_r)
    check(r_u.returncode == 0 and r1.returncode == T.STOP_EXIT_CODE and has_ck and r2.returncode == 0
          and 'resumed from ckpt.pt after epoch 1' in r2.stdout,
          f'resume: uninterrupted rc {r_u.returncode}, stop after epoch 1 rc {r1.returncode} '
          f'(ckpt.pt {has_ck}), rerun rc {r2.returncode} resumed')
    dmax = 0.0
    for s in DL.EVAL_SPLITS:
        pu = np.load(os.path.join(out_u, f'pred_{s}.npy'))
        pr = np.load(os.path.join(out_r, f'pred_{s}.npy'))
        dmax = max(dmax, float(np.abs(pu.astype(np.float64) - pr).max()))
    cu = open(os.path.join(out_u, 'curve.csv')).read().splitlines()
    cr = open(os.path.join(out_r, 'curve.csv')).read().splitlines()
    same_curve = [l.rsplit(',', 1)[0] for l in cu] == [l.rsplit(',', 1)[0] for l in cr]
    check(dmax <= 1e-6 and same_curve, f'resumed vs uninterrupted: max pred diff {dmax:.3g} <= 1e-6, '
                                       f'curve.csv losses identical {same_curve}')
    # the in-process run (same thread count) gives the same predictions as the subprocess run
    dmax2 = max(float(np.abs(np.load(os.path.join(out_u, f'pred_{s}.npy')).astype(np.float64)
                             - np.load(os.path.join(out_full, f'pred_{s}.npy'))).max())
                for s in DL.EVAL_SPLITS)
    check(dmax2 <= 1e-6, f'repeat run (subprocess) vs in-process run: max pred diff {dmax2:.3g}')

    # ---------------------------------------------------------------- 5. gemm convolutions
    out_g = os.path.join(work, 'gemm', 'G_c64_L4_lr1e-3_s0')
    shutil.rmtree(out_g, ignore_errors=True)
    r_g = sub_run(out_g, {T.TCN_CONV_ENV: 'gemm'})
    ok = r_g.returncode == 0 and json.load(open(os.path.join(out_g, 'metrics.json'))).get('tcn_conv_impl') == 'gemm'
    dg = float('inf')
    if ok:
        win_g = windowed_predictions(ds, out_g, hp)
        dg = max(float(np.abs(np.load(os.path.join(out_g, f'pred_{s}.npy')).astype(np.float64)
                              - win_g[s][1]).max()) for s in DL.EVAL_SPLITS)
    check(ok and dg <= 1e-4, f'{T.TCN_CONV_ENV}=gemm run: rc {r_g.returncode}, predictions vs window '
                             f'forward() of its model.pt: max diff {dg:.3g} <= 1e-4')

    # ---------------------------------------------------------------- 6. evaluate.py
    res = os.path.join(work, 'res')
    for nm in os.listdir(res):
        if not nm.startswith('G_'):
            shutil.rmtree(os.path.join(res, nm))
    fakes = [('A', 'h256_d3_lr1e-3', 0.8), ('B', 'h256_d3_lr1e-3', 0.7), ('C', 'h256_d3_lr1e-3_lam1', 0.75),
             ('D', 'h256_d3_lr1e-3', 0.78), ('E', 'a1e-2_g0.5', 0.9), ('F', 'it300_lr0.05_l31', 0.85),
             ('H', 'a1e-2_g0.5', 0.88), ('oracle', 'oracle', 0.0)]
    for m, cid, sg in fakes:
        fake_run(res, ds, m, cid, sg)
        if m == 'B':
            fake_run(res, ds, m, cid, sg, seed=1)
    for mode, extra in (('select', ['--select-stage1', '--allow-partial']), ('final', [])):
        out_ev = os.path.join(work, 'eval_' + mode)
        shutil.rmtree(out_ev, ignore_errors=True)
        r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'evaluate.py'), '--results', res,
                            '--dataset', ds_dir, '--out', out_ev, '--n-boot', '200', '--tcn-impl', 'any'] + extra,
                           capture_output=True, text=True, cwd=work)
        rows = list(csv.DictReader(open(os.path.join(out_ev, 'runs.csv')))) if r.returncode == 0 else []
        g = [x for x in rows if x.get('run_name') == 'G_c64_L4_lr1e-3_s0']
        ok_g = bool(g) and g[0].get('status') == 'ok'
        summ = open(os.path.join(out_ev, 'summary.md')).read() if r.returncode == 0 else ''
        check(r.returncode == 0 and ok_g and 'c64_L4_lr1e-3' in summ,
              f'evaluate.py ({mode}) rc {r.returncode}; G run in runs.csv usable: {ok_g}'
              + ('' if r.returncode == 0 else '\n' + r.stdout[-2000:] + r.stderr[-2000:]))
        if g:
            print('      runs.csv G row: ' + ', '.join(f'{k}={v}' for k, v in list(g[0].items())[:12]))
    # ------------------------------------------- 7. evaluate.py enforces tcn_conv_impl == 'gemm' for G
    # (PRE_SPEC.md A6 item 5): without --tcn-impl any, a G run recorded with 'conv' is unusable.
    g_dir = os.path.join(res, 'G_c64_L4_lr1e-3_s0')
    with open(os.path.join(g_dir, 'metrics.json')) as fh:
        impl = json.load(fh).get('tcn_conv_impl')
    out_ev = os.path.join(work, 'eval_impl')
    shutil.rmtree(out_ev, ignore_errors=True)
    r = subprocess.run([PY, '-I', '-B', os.path.join(SCRIPTS, 'evaluate.py'), '--results', res,
                        '--dataset', ds_dir, '--out', out_ev, '--n-boot', '200', '--select-stage1',
                        '--allow-partial'], capture_output=True, text=True, cwd=work)
    csv_path = os.path.join(out_ev, 'runs.csv')
    rows = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    g = [x for x in rows if x.get('run_name') == 'G_c64_L4_lr1e-3_s0']
    want = 'ok' if impl == 'gemm' else 'wrong_impl'
    got = g[0].get('status') if g else None
    check(bool(g) and got == want,
          f'evaluate.py default --tcn-impl gemm: G run (tcn_conv_impl {impl!r}) status {got!r}, expected {want!r} '
          f'(rc {r.returncode})' + ('' if r.returncode == 0 else '\n' + r.stdout[-1500:] + r.stderr[-1500:]))
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
