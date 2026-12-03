#!/usr/bin/env python3
"""test_c2_gb.py - gate C2, correctness of the GB physics layer in the tile path (PRE_SPEC.md sections 5.1, 12 C2).

Checks (each on the CPU, and on CUDA as well where a GPU is present and --devices includes cuda):
  1. tile = window (float64, synthetic child): the GB tile output (train_matched.predict_tiles_gb, the prediction path)
     at every output position of every row of 24 trials (all rows of those trials, including invalid and edge rows)
     equals tau0n[row] + Bg[row] @ w(row), w = the TCN window forward (models.TCN.forward on the row's centred window
     of its own trial, edge-replicated), to <= 1e-9.  Also the training-step loss of the tile path
     (train_matched.gb_tile_step's computation) equals the mean squared error of the window path over the training
     rows inside the step's tiles, to <= 1e-9.
  2. w_hat replaced by the measured w_bw: through the GB tile path (gather at the tile output rows, mask, einsum) on
     100,000 real rows of dataset_a7 (usable ID rows of fold 0's 16 training subjects, a seeded draw; no test row of
     any fold model is involved, and only the maximum deviation is printed) returns Y to <= 1e-4 N m/kg.
  3. float64 finite-difference gradient checks (torch.autograd.gradcheck): of the head apply_physics(tau0n, Bg, w,
     mask) in all three inputs, and of the tile-path training loss in the TCN's last-layer weights.
  4. a NaN planted in tau0n and Bg at a masked output row of a training tile (a non-training row inside the tile) and
     at a context (halo) row leaves the step loss and every parameter gradient bitwise unchanged; without the mask
     guard the same NaN would reach the loss (sensitivity of the test).
  5. n_params(GB) = n_params(G) + 3 (c + 1) for c in {64, 128} at 48 inputs and for the test configuration.
  6. conv and gemm convolutions give GB tile outputs within 1e-4 (float32, synthetic child).

Usage: python3 -I -B scripts/tests/test_c2_gb.py --work DIR [--devices cpu,cuda] [--skip-real] [--report FILE]
Prints PASS/FAIL lines and 'C2 PASS' / 'C2 FAIL' last; exit code 0 on PASS.
"""
import sys, os  # noqa: E401
TESTS = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
sys.path.insert(0, SCRIPTS)

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train as T  # noqa: E402  (camargo)
import data_loading_matched as DLM  # noqa: E402
import models_matched as MM  # noqa: E402
import train_matched as TM  # noqa: E402
import test_c1_regression as C1  # noqa: E402

HP = {'channels': 8, 'levels': 4, 'lr': 1e-3, 'batch': 256, 'tile_len': 64}


def say(lines, s):
    print(s, flush=True)
    lines.append(s)


def to_double(dd):
    for k in ('X', 'Y', 'tau0n', 'Bg', 'w_bw'):
        v = getattr(dd, k, None)
        if v is not None:
            setattr(dd, k, v.double())
    return dd


def build_gb(in_dim, device, seed=0, hp=HP, double=False):
    torch.manual_seed(seed)
    m = MM.build_model_matched('GB', hp, in_dim).to(device)
    m.conv_impl = 'gemm'
    return m.double() if double else m


def window_reference(model, dd, rows_t, chunk=2048):
    """tau via the window path: w = TCN.forward(centred window), tau = tau0n + Bg @ w (torch.matmul)."""
    outs = []
    with torch.no_grad():
        for a in range(0, rows_t.shape[0], chunk):
            r = rows_t[a:a + chunk]
            xw, _ = dd.gather_windows(r, *model.window_offsets)
            w = model.net(xw)
            outs.append(dd.tau0n[r] + torch.matmul(dd.Bg[r], w.unsqueeze(-1)).squeeze(-1))
    return torch.cat(outs)


def check_tile_vs_window(ds, device, lines):
    dd = to_double(ds.to_device(device, fields=('X', 'Y', 'tau0n', 'Bg'), extra='none', windows=True))
    model = build_gb(int(dd.X.shape[1]), device, double=True)
    model.eval()
    rng = np.random.default_rng(0)
    trials = np.sort(rng.choice(ds.n_trials, size=24, replace=False))
    rows = np.concatenate([np.arange(ds.trial_start[t], ds.trial_start[t] + ds.trial_n[t]) for t in trials])
    rows_t = dd.rows(rows)
    plan = T.TilePlan(dd, rows, model.tile_len, 7)       # 7 tiles per pass: batches cut through trials
    tile = TM.predict_tiles_gb(model, dd, plan, 'tau')
    ref = window_reference(model, dd, rows_t)
    err = float((tile - ref).abs().max())
    ok1 = tile.dtype == torch.float64 and err <= 1e-9
    say(lines, '%s C2.1 [%s] GB tile output = tau0n + Bg @ TCN window forward at all %d rows of 24 trials '
               '(float64): max abs diff %.3g (<= 1e-9)' % ('PASS' if ok1 else 'FAIL', device, rows.size, err))
    # training-step loss: tile path vs window path over the training rows inside the step's tiles
    tr = ds.indices('train')
    tiles = ds.tiles(tr, model.tile_len)
    train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool, device=device)
    train_mask[dd.rows(tr)] = True
    pick = np.sort(rng.choice(tiles.n_tiles, size=4, replace=False))
    first_t = dd.rows(tiles.first[pick])
    x, trows, in_trial = dd.gather_tiles(first_t, model.tile_len, model.net.halo)
    mask = train_mask[trows] & in_trial
    n_sel = int(tiles.n_sel[pick].sum())
    with torch.no_grad():
        pred = model.predict_sequence(x, dd.tau0n[trows], dd.Bg[trows], mask=mask)
        loss_tile = float(T.sequence_loss(pred, dd.Y[trows], mask, n_sel))
        sel_rows = trows[mask]
        refw = window_reference(model, dd, sel_rows)
        loss_win = float(((refw - dd.Y[sel_rows]) ** 2).mean())
    ok2 = abs(loss_tile - loss_win) <= 1e-9 and int(mask.sum()) == n_sel
    say(lines, '%s C2.1 [%s] tile-path step loss = window-path MSE over the %d training rows of 4 tiles: '
               '|diff| %.3g (<= 1e-9)' % ('PASS' if ok2 else 'FAIL', device, n_sel, abs(loss_tile - loss_win)))
    return ok1 and ok2


def check_wbw_identity(device, lines, n_rows=100000):
    ds = DLM.load_dataset(C1.DATASET_A7)
    with open(os.path.join(C1.DATASET_A7, 'meta.json')) as f:
        subjects = sorted(json.load(f)['subjects'])
    _, _, train = C1._fold_split(subjects)[0]
    nums = [int(s[2:]) for s in train]
    a7 = ds.frames['split']
    usable = ds.frames['valid'].astype(bool) & ds.finite_y
    cand = np.flatnonzero(usable & ((a7 == 0) | (a7 == 1)) & np.isin(ds.frames['subj'], nums))
    rows = np.sort(np.random.default_rng(0).choice(cand, size=n_rows, replace=False))
    dd = ds.to_device(device, fields=('Y', 'tau0n', 'Bg', 'w_bw'), extra='none', windows=True)
    dd.X = torch.arange(ds.n_frames, device=device, dtype=torch.float64).unsqueeze(1)   # X = row number
    model = build_gb(1, device)
    halo, tl = model.net.halo, model.tile_len

    def w_from_rows(x):
        r = x[:, 0, halo:x.shape[-1] - halo].round().long()      # output positions: x holds their row numbers
        return dd.w_bw[r]
    model.wrench_sequence = w_from_rows
    plan = T.TilePlan(dd, rows, tl, 256)
    tau = TM.predict_tiles_gb(model, dd, plan, 'tau')
    y = dd.Y[dd.rows(rows)]
    err = float((tau.double() - y.double()).abs().max())
    ok = err <= 1e-4 and tau.shape == (n_rows, 3)
    say(lines, '%s C2.2 [%s] GB tile path with w_hat := w_bw returns Y on %d real rows (dataset_a7, fold-0 '
               'training subjects): max abs diff %.3g N m/kg (<= 1e-4)' % ('PASS' if ok else 'FAIL', device,
                                                                          n_rows, err))
    return ok


def check_gradients(ds, lines):
    torch.manual_seed(1)
    t0 = torch.randn(4, 5, 3, dtype=torch.float64, requires_grad=True)
    bg = torch.randn(4, 5, 3, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 5, 6, dtype=torch.float64, requires_grad=True)
    mask = torch.rand(4, 5) > 0.3
    ok1 = torch.autograd.gradcheck(lambda a, b, c: MM.apply_physics(a, b, c, mask), (t0, bg, w), eps=1e-6, atol=1e-8)
    ok1 &= torch.autograd.gradcheck(lambda a, b, c: MM.apply_physics(a, b, c), (t0, bg, w), eps=1e-6, atol=1e-8)
    # tile-path loss in the TCN's last-layer weight
    dd = to_double(ds.to_device('cpu', fields=('X', 'Y', 'tau0n', 'Bg'), extra='none', windows=True))
    model = build_gb(int(dd.X.shape[1]), 'cpu', double=True)
    tr = ds.indices('train')
    tiles = ds.tiles(tr, model.tile_len)
    train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool)
    train_mask[dd.rows(tr)] = True
    first_t = dd.rows(tiles.first[:2])
    x, rows, in_trial = dd.gather_tiles(first_t, model.tile_len, model.net.halo)
    mask = train_mask[rows] & in_trial
    n_sel = int(tiles.n_sel[:2].sum())
    W0 = model.net.head.weight.detach().clone()

    def loss_of(Wh):
        with torch.no_grad():
            model.net.head.weight.copy_(W0)
        feats = {}
        h = model.net.head
        hook = h.register_forward_hook(lambda mod, inp, out: feats.setdefault('z', inp[0]))
        model.wrench_sequence(x)
        hook.remove()
        wseq = torch.nn.functional.linear(feats['z'].detach(), Wh, h.bias.detach())
        pred = MM.apply_physics(dd.tau0n[rows], dd.Bg[rows], wseq, mask)
        return T.sequence_loss(pred, dd.Y[rows], mask, n_sel)
    ok2 = torch.autograd.gradcheck(loss_of, (W0.clone().requires_grad_(True),), eps=1e-6, atol=1e-7)
    ok = bool(ok1) and bool(ok2)
    say(lines, '%s C2.3 float64 finite-difference gradient checks: head apply_physics (tau0n, Bg, w; with and '
               'without mask) %s; tile-path loss in the last-layer weights %s' % ('PASS' if ok else 'FAIL', ok1, ok2))
    return ok


def _step_grads(model, dd, first_t, train_mask, n_sel, guard=True):
    model.zero_grad(set_to_none=True)
    x, rows, in_trial = dd.gather_tiles(first_t, model.tile_len, model.net.halo)
    mask = train_mask[rows] & in_trial
    pred = model.predict_sequence(x, dd.tau0n[rows], dd.Bg[rows], mask=mask if guard else None)
    loss = T.sequence_loss(pred, dd.Y[rows], mask, n_sel)
    loss.backward()
    return loss.detach().clone(), {k: p.grad.detach().clone() for k, p in model.named_parameters()}, rows, mask


def check_nan_guard(ds, device, lines):
    dd = ds.to_device(device, fields=('X', 'Y', 'tau0n', 'Bg'), extra='none', windows=True)
    model = build_gb(int(dd.X.shape[1]), device)
    tr = ds.indices('train')
    tiles = ds.tiles(tr, model.tile_len)
    train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool, device=device)
    train_mask[dd.rows(tr)] = True
    is_train = np.zeros(ds.n_frames, dtype=bool)
    is_train[tr] = True
    # a training tile with a non-training row among its output rows, and a context row before it in the same trial
    k = next(i for i in range(tiles.n_tiles)
             if (~is_train[tiles.first[i]:tiles.end[i]]).any()
             and tiles.first[i] - 1 >= ds.trial_start[tiles.trial[i]])
    first, end = int(tiles.first[k]), int(tiles.end[k])
    masked_row = first + int(np.flatnonzero(~is_train[first:end])[0])
    ctx_row = first - 1
    first_t = dd.rows([first])
    n_sel = int(tiles.n_sel[k])
    l0, g0, rows, mask = _step_grads(model, dd, first_t, train_mask, n_sel)
    t_save, b_save = dd.tau0n[[masked_row, ctx_row]].clone(), dd.Bg[[masked_row, ctx_row]].clone()
    dd.tau0n[[masked_row, ctx_row]] = float('nan')
    dd.Bg[[masked_row, ctx_row]] = float('nan')
    l1, g1, _, _ = _step_grads(model, dd, first_t, train_mask, n_sel)
    same = torch.equal(l0, l1) and all(torch.equal(g0[n], g1[n]) for n in g0)
    l2, _, _, _ = _step_grads(model, dd, first_t, train_mask, n_sel, guard=False)
    sensitive = not bool(torch.isfinite(l2))
    dd.tau0n[[masked_row, ctx_row]] = t_save
    dd.Bg[[masked_row, ctx_row]] = b_save
    in_rows = bool((rows == masked_row).any()) and not bool(mask[rows == masked_row].any())
    ok = same and sensitive and in_rows
    say(lines, '%s C2.4 [%s] NaN in tau0n and Bg at a masked output row (row %d, inside the tile, not a training row) '
               'and a context row (row %d): loss and all %d gradients bitwise unchanged %s; without the guard the loss '
               'is non-finite %s' % ('PASS' if ok else 'FAIL', device, masked_row, ctx_row, len(g0), same, sensitive))
    return ok


def check_params(lines):
    ok = True
    parts = []
    for cid, hp in MC.TCN_GRID + [('test', HP)]:
        g = MM.build_model_matched('G', hp, 48)
        gb = MM.build_model_matched('GB', hp, 48)
        d = MM.count_params(gb) - MM.count_params(g)
        good = d == 3 * (hp['channels'] + 1)
        ok &= good
        parts.append('%s %d -> %d (+%d)' % (cid, MM.count_params(g), MM.count_params(gb), d))
    say(lines, '%s C2.5 n_params(GB) = n_params(G) + 3 (c + 1): %s' % ('PASS' if ok else 'FAIL', '; '.join(parts)))
    return ok


def check_gemm_conv(ds, device, lines):
    dd = ds.to_device(device, fields=('X', 'Y', 'tau0n', 'Bg'), extra='none', windows=True)
    model = build_gb(int(dd.X.shape[1]), device, hp=dict(HP, channels=64))
    model.eval()
    rows = np.concatenate([ds.indices(s) for s in ('val', 'train')])
    rows = np.sort(rows)
    plan = T.TilePlan(dd, rows, model.tile_len, 256)
    note = ''
    if device == 'cuda':
        # cuDNN convolutions use TF32 by default on Ampere GPUs (the local RTX 3050), matrix products do not; TF32 is
        # an NVIDIA-only reduced-precision mode (LUMI's MI250X has none), so it is switched off for the comparison and
        # its effect is reported separately (informative)
        tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = True
        model.conv_impl = 'conv'
        a32 = TM.predict_tiles_gb(model, dd, plan, 'tau')
        model.conv_impl = 'gemm'
        b32 = TM.predict_tiles_gb(model, dd, plan, 'tau')
        note = '; with cuDNN TF32 on (the torch default on this GPU) %.3g, informative' % float((a32 - b32).abs().max())
        torch.backends.cudnn.allow_tf32 = False
    model.conv_impl = 'conv'
    a = TM.predict_tiles_gb(model, dd, plan, 'tau')
    model.conv_impl = 'gemm'
    b = TM.predict_tiles_gb(model, dd, plan, 'tau')
    err = float((a - b).abs().max())
    if device == 'cuda':
        torch.backends.cudnn.allow_tf32 = tf32
    ok = err <= 1e-4
    say(lines, '%s C2.6 [%s] GB conv vs gemm (c64_L4, float32%s) on %d train/val rows: max abs diff %.3g (<= 1e-4)%s'
        % ('PASS' if ok else 'FAIL', device, ', TF32 off' if device == 'cuda' else '', rows.size, err, note))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--devices', default='cpu,cuda', help='comma list; cuda is skipped when no GPU is present')
    ap.add_argument('--skip-real', action='store_true', help='skip check 2 (needs dataset_a7 and about 2 GB)')
    ap.add_argument('--report')
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    T.set_conv_determinism()
    work = os.path.abspath(a.work)
    lines = []
    devices = [d for d in a.devices.split(',') if d == 'cpu' or (d == 'cuda' and torch.cuda.is_available())]
    if 'cuda' in a.devices.split(',') and 'cuda' not in devices:
        say(lines, 'note: no CUDA device; GPU checks skipped')
    ds = DLM.load_dataset(C1.synth_child(work))
    ok = check_params(lines)
    ok &= check_gradients(ds, lines)
    for dev in devices:
        ok &= check_tile_vs_window(ds, dev, lines)
        ok &= check_nan_guard(ds, dev, lines)
        ok &= check_gemm_conv(ds, dev, lines)
    if not a.skip_real:
        ok &= check_wbw_identity('cpu', lines)
    say(lines, 'C2 %s' % ('PASS' if ok else 'FAIL'))
    if a.report:
        MC.write_text_atomic(a.report, '\n'.join(lines) + '\n', overwrite=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
