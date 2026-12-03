#!/usr/bin/env python3
"""Equivalence of the shared sequence computation of model G with the window computation.

    python -I -B tests/test_tcn_sequence.py

For TCN levels 3 and 4, channels 64 and 128 (kernel 5, window 201), random weights:
  1. tiles from DeviceData.gather_tiles (trial-anchored, tile_len 64, halo context, edge
     replication) through TCN.forward_sequence == TCN.forward_reference on the full 201-frame
     edge-replicated window (DeviceData.gather_windows) of every row of every tile, for a small
     synthetic dataset of trials of 2000, 333, 150, 64, 40 and 7 frames (so tiles near trial starts
     and ends, short last tiles, a trial of 150 frames and trials shorter than 2 halo + 1 are all
     covered), in float64 (max abs diff <= 1e-9) and in float32 (<= 1e-4); forward() (cropped
     window path) is compared too, and so is forward_sequence(impl='gemm') (convolutions as matrix
     products);
  2. data_loading.list_tiles: the tiles of a random row subset cover every selected row exactly
     once, n_sel matches, row_tile / row_offset locate the rows;
  3. forward_sequence raises ValueError for levels 5 and 6 (receptive field > window).
Exit code 0 when every check passes; one PASS/FAIL line per check.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts dir

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402
import models as M  # noqa: E402

FAILS = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def fake_device_data(lengths, n_feat, dtype, seed=0):
    """DeviceData with random standardised X for trials of the given lengths (CPU)."""
    rng = np.random.default_rng(seed)
    n = int(sum(lengths))
    start = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    end = start + np.asarray(lengths, dtype=np.int64)
    tid = np.repeat(np.arange(len(lengths)), lengths).astype(np.int32)
    dd = DL.DeviceData(torch.device('cpu'))
    dd.X = torch.from_numpy(rng.standard_normal((n, n_feat))).to(dtype)
    dd.trial_id = torch.from_numpy(tid.astype(np.int64))
    dd.trial_start = torch.from_numpy(start)
    dd.trial_end = torch.from_numpy(end)
    dd.host_trial_id, dd.host_trial_start, dd.host_trial_end = tid, start, end
    return dd


def compare(net, dd, rows, tile_len, dtype):
    """max |forward_sequence(tiles) - forward_reference(window)| and |... - forward(window)| over
    the selected rows."""
    tl = dd.tiles(rows, tile_len)
    first = torch.from_numpy(tl.first)
    x, trow, in_trial = dd.gather_tiles(first, tile_len, net.halo)
    # rows / in_trial of gather_tiles must agree with the host tile list
    exp_rows = np.minimum(tl.first[:, None] + np.arange(tile_len)[None, :], tl.end[:, None] - 1)
    exp_in = (tl.first[:, None] + np.arange(tile_len)[None, :]) < tl.end[:, None]
    ok_rows = np.array_equal(trow.numpy(), exp_rows) and np.array_equal(in_trial.numpy(), exp_in)
    with torch.no_grad():
        seq = net.forward_sequence(x)                            # (S, T, 3)
        got = seq[torch.from_numpy(tl.row_tile), torch.from_numpy(tl.row_offset)]
        seq_g = net.forward_sequence(x, impl='gemm')
        got_g = seq_g[torch.from_numpy(tl.row_tile), torch.from_numpy(tl.row_offset)]
        centre = torch.from_numpy(tl.rows)
        win, _ = dd.gather_windows(centre, -DL.HALF_WINDOW, DL.HALF_WINDOW, padding='replicate')
        ref = net.forward_reference(win.to(dtype))
        crop = net.forward(win.to(dtype))
    return (float((got - ref).abs().max()), float((got - crop).abs().max()), ok_rows,
            tuple(x.shape), float((got_g - ref).abs().max()))


def main():
    torch.manual_seed(0)
    lengths = [2000, 333, 150, 64, 40, 7]
    n_feat = 56
    for dtype, tol, label in ((torch.float64, 1e-9, 'float64'), (torch.float32, 1e-4, 'float32')):
        dd = fake_device_data(lengths, n_feat, dtype)
        n = int(sum(lengths))
        all_rows = np.arange(n, dtype=np.int64)
        for levels in (3, 4):
            for channels in (64, 128):
                torch.manual_seed(levels * 1000 + channels)
                net = M.TCN(in_ch=n_feat, channels=channels, levels=levels, kernel=5, window=201)
                net = net.to(dtype).eval()
                # make the weights larger than the default init so differences would show
                with torch.no_grad():
                    for p in net.parameters():
                        p.mul_(1.5)
                d_ref, d_crop, ok_rows, shape, d_gemm = compare(net, dd, all_rows, 64, dtype)
                check(ok_rows, f'{label} L{levels} c{channels}: gather_tiles rows/in_trial match '
                               'the tile list')
                check(d_ref <= tol, f'{label} L{levels} c{channels} halo {net.halo}: every row of '
                                    f'{n} (trials {lengths}), tiles {shape}: max |sequence - '
                                    f'forward_reference| = {d_ref:.3g} <= {tol:g}')
                check(d_crop <= tol, f'{label} L{levels} c{channels}: max |sequence - forward()| = '
                                     f'{d_crop:.3g} <= {tol:g}')
                check(d_gemm <= tol, f'{label} L{levels} c{channels}: max |sequence(gemm) - '
                                     f'forward_reference| = {d_gemm:.3g} <= {tol:g}')
                if dtype == torch.float64 and channels == 64:
                    # other tile lengths (1, 5, 200) give the same outputs
                    for T in (1, 5, 200):
                        d2, _, ok2, _, _ = compare(net, dd, all_rows[::7], T, dtype)
                        check(d2 <= tol and ok2, f'{label} L{levels} c{channels} tile_len {T}: '
                                                 f'max diff {d2:.3g} <= {tol:g}')

    # list_tiles on a random subset
    rng = np.random.default_rng(1)
    dd = fake_device_data(lengths, 4, torch.float32)
    n = int(sum(lengths))
    rows = np.flatnonzero(rng.random(n) < 0.3).astype(np.int64)
    tl = dd.tiles(rows, 64)
    start = dd.host_trial_start[tl.trial]
    ok = (tl.n_sel.sum() == rows.size and (tl.n_sel >= 1).all()
          and np.array_equal(tl.first, start + tl.k * 64)
          and np.array_equal(tl.first[tl.row_tile] + tl.row_offset, rows)
          and (tl.row_offset >= 0).all() and (tl.row_offset < 64).all()
          and np.array_equal(np.bincount(tl.row_tile, minlength=tl.n_tiles), tl.n_sel)
          and (np.diff(tl.first) > 0).all()
          and (tl.end <= dd.host_trial_end[tl.trial]).all())
    # every tile that contains a selected row is listed exactly once
    cover = np.zeros(n, dtype=np.int64)
    for f, e in zip(tl.first, tl.end):
        cover[f:e] += 1
    ok = ok and (cover[rows] == 1).all()
    check(bool(ok), f'list_tiles: {rows.size} rows in {tl.n_tiles} tiles, each row in exactly one '
                    'listed tile, n_sel / row_tile / row_offset consistent')
    sub = tl.subset(np.array([3, 0, 5]))
    ok = (sub.n_tiles == 3 and np.array_equal(sub.first, tl.first[[0, 3, 5]])
          and sub.n_rows == int(tl.n_sel[[0, 3, 5]].sum())
          and np.array_equal(sub.first[sub.row_tile] + sub.row_offset, sub.rows))
    check(bool(ok), 'TileList.subset keeps the chosen tiles and their rows')

    try:
        M.TCN(in_ch=8, channels=8, levels=3).forward_sequence(torch.zeros(1, 8, 120), impl='x')
        check(False, "forward_sequence(impl='x') should raise ValueError")
    except ValueError:
        check(True, "forward_sequence rejects an unknown impl")
    for levels in (5, 6):
        net = M.TCN(in_ch=8, channels=8, levels=levels, kernel=5, window=201)
        try:
            net.forward_sequence(torch.zeros(1, 8, 2 * net.halo + 64))
            check(False, f'levels {levels}: forward_sequence should raise ValueError')
        except ValueError as e:
            check('levels %d' % levels in str(e) and 'window 201' in str(e),
                  f'levels {levels} (halo {net.halo}): ValueError: {e}')
    check(M.tcn_halo(5, 3) == 28 and M.tcn_halo(5, 4) == 60 and M.tcn_halo(5, 5) == 124
          and M.tcn_halo(5, 6) == 252, 'tcn_halo(5, levels 3..6) = 28, 60, 124, 252')
    print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
