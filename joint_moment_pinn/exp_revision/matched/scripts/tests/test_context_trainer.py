#!/usr/bin/env python3
"""test_context_trainer.py - gate C4 context test with the real trainer code (PRE_SPEC.md sections 7 "The TCN still reads
non-selected rows as input context", 12 C4 "context test").

The G (and GB) output for a code-0 row must be identical whether its neighbours are coded 0 (base child f{ff}) or -1
(diversity child f{ff}_{cell}).  test_c4_builder.py checks this with camargo's DeviceData and predict_tiles; this test
uses what train_matched.py itself runs:
  - data_loading_matched.MatchedDataset.to_device(cpu, fields, extra='none', windows=True) of each child (the trainer's
    resident copy, norm from meta.json; the diversity child copies the base fold's norm, section 7);
  - the training path: the diversity child's training tiles (ds.tiles(train rows, 64)) gathered by gather_tiles on
    each child's device copy -> identical input tensors (context rows coded -1 included), identical G sequence outputs
    and identical G and GB training losses over the diversity child's loss mask (T.sequence_loss; GB through
    train_matched's tile computation with tau0n/Bg at the output rows);
  - the prediction path: train_matched.predict_rows_m (G: train.py predict_rows; GB: predict_tiles_gb) with the
    trainer's TilePlan and eval batch (16,384 rows = 256 tiles per pass) on the diversity child's code-0 rows of the
    chosen trials, in each child -> bitwise equal.
Trials are chosen where a diversity code-0 row has, within its 201-frame window, a row that is code 0 in the base child
and -1 in the diversity child (the case that matters); the test fails if no such trial exists.  Only the fixed-V cells
(k2V-k16V) select blocks inside trials; k4all/k8all take whole subjects, so they have no such trial and are not used.
The model is seeded (torch.manual_seed(0)) at the experiment's first TCN config c64_L4 (gemm convolutions), or a
fetched/smoke model.pt given with --model-pt.  Only training-side rows (code 0) and Y of code-0 rows (the loss) are
used; no validation or test number is computed.

Usage:  python3 -I -B scripts/tests/test_context_trainer.py [--pairs f00:f00_k16V,f05:f05_k2V,f08:f08_k8V,f10:f10_k4V]
            [--children data/folds] [--trials 3] [--model-pt G_MODEL.pt]
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
for _p in (SCRIPTS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ['CAMARGO_TCN_CONV'] = 'gemm'      # the experiment's convolution implementation (section 6)

import argparse  # noqa: E402
import gc  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402
MC.add_import_paths()
import torch  # noqa: E402
import data_loading as DL  # noqa: E402
import train as T  # noqa: E402
import data_loading_matched as DLM  # noqa: E402
import models_matched as MM  # noqa: E402
import train_matched as TM  # noqa: E402

RESULTS = []
HP = {'channels': 64, 'levels': 4, 'kernel': 5, 'lr': 1e-3, 'wd': 1e-5, 'batch': 1024, 'tile_len': 64, 'window': 201}


def check(ok, msg):
    RESULTS.append((bool(ok), msg))
    print('%s %s' % ('PASS' if ok else 'FAIL', msg), flush=True)
    return ok


def choose_trials(dsb, dsd, n_max):
    """Trials with a diversity code-0 row whose window holds a row coded 0 in the base and -1 in the diversity child."""
    rb, rd = dsb.indices('train'), dsd.indices('train')
    in_div = np.zeros(dsb.n_frames, bool)
    in_div[rd] = True
    in_base = np.zeros(dsb.n_frames, bool)
    in_base[rb] = True
    differ = in_base & ~in_div
    half = DL.HALF_WINDOW
    out = []
    for t in np.unique(dsd.frames['trial_id'][rd]):
        a, n = int(dsb.trial_start[t]), int(dsb.trial_n[t])
        sel = np.flatnonzero(in_div[a:a + n])
        dif = np.flatnonzero(differ[a:a + n])
        if sel.size and dif.size:
            j = np.searchsorted(dif, sel).clip(0, dif.size - 1)
            near = np.minimum(np.abs(dif[j] - sel), np.abs(dif[(j - 1).clip(0)] - sel)) <= half
            if near.any():
                out.append((int(t), int(near.sum())))
        if len(out) >= n_max:
            break
    return out, rb, rd


def build_models(model_pt):
    torch.manual_seed(0)
    g = MM.build_model_matched('G', HP, in_dim=48)
    torch.manual_seed(0)
    gb = MM.build_model_matched('GB', HP, in_dim=48)
    if model_pt:
        st = torch.load(model_pt, map_location='cpu', weights_only=True)
        g.load_state_dict(st)
    for m in (g, gb):
        m.conv_impl = T.tcn_conv_impl()
        m.eval()
    return g, gb


def outputs(ds, g, gb, first_t_np, pred_rows, train_mask_np):
    """Trainer-path tensors of one child: gathered tile inputs, G sequence outputs, G and GB losses over the diversity
    mask, and predict_rows_m outputs (G, GB) of pred_rows."""
    dd = ds.to_device('cpu', fields=('X', 'Y', 'tau0n', 'Bg'), extra='none', windows=True)
    out = {}
    with torch.no_grad():
        first_t = dd.rows(first_t_np)
        x, rows, in_trial = dd.gather_tiles(first_t, HP['tile_len'], g.net.halo)
        mask = torch.from_numpy(train_mask_np)[rows] & in_trial
        n_sel = int(mask.sum())
        out['x'] = x.clone()
        out['rows'] = rows.clone()
        seq = g.predict_sequence(x)
        out['g_seq'] = seq[mask].clone()
        out['g_loss'] = T.sequence_loss(seq, dd.Y[rows], mask, n_sel).reshape(1).clone()
        gseq = gb.predict_sequence(x, dd.tau0n[rows], dd.Bg[rows], mask=mask)
        out['gb_seq'] = gseq[mask].clone()
        out['gb_loss'] = T.sequence_loss(gseq, dd.Y[rows], mask, n_sel).reshape(1).clone()
        rt = dd.rows(pred_rows)
        eb = TM.DEFAULT_EVAL_BATCH['G']
        out['g_pred'] = TM.predict_rows_m(g, dd, rt, eb).clone()
        out['gb_pred'] = TM.predict_rows_m(gb, dd, rt, eb).clone()
        out['n_sel'] = n_sel
    del dd
    gc.collect()
    return out


def run_pair(children, base, div, n_trials, g, gb):
    tag = '%s vs %s' % (base, div)
    dsb = DLM.load_dataset(os.path.join(children, base))
    dsd = DLM.load_dataset(os.path.join(children, div))
    nb = (np.asarray(dsb.norm_mean), np.asarray(dsb.norm_std))
    nd = (np.asarray(dsd.norm_mean), np.asarray(dsd.norm_std))
    check(np.array_equal(nb[0], nd[0]) and np.array_equal(nb[1], nd[1]), '%s: the diversity child carries the base norm' % tag)
    trials, rb, rd = choose_trials(dsb, dsd, n_trials)
    if not check(len(trials) > 0, '%s: %d trials with base-0 / diversity-(-1) rows inside a code-0 row\'s window (%d such '
                 'code-0 rows)' % (tag, len(trials), sum(n for _, n in trials))):
        return
    tset = np.array([t for t, _ in trials])
    sel = rd[np.isin(dsd.frames['trial_id'][rd], tset)]
    check(np.isin(sel, rb).all(), '%s: the %d diversity code-0 rows of these trials are code 0 in the base child' % (tag, sel.size))
    # the trainer's training tiles of the diversity child (tiles need a device copy with trial arrays: host-side only)
    ddh = dsd.to_device('cpu', fields=('Y',), extra='none', windows=True)
    tiles = ddh.tiles(sel, HP['tile_len'])
    first_np = np.asarray(tiles.first, dtype=np.int64)
    del ddh
    gc.collect()
    mask_d = np.zeros(dsd.n_frames, bool)
    mask_d[dsd.indices('train')] = True
    ob = outputs(dsb, g, gb, first_np, sel, mask_d)
    od = outputs(dsd, g, gb, first_np, sel, mask_d)
    check(ob['n_sel'] == od['n_sel'] == sel.size, '%s: %d tiles, %d loss rows' % (tag, first_np.size, od['n_sel']))
    for k, what in (('x', 'gathered tile inputs (context rows included)'), ('rows', 'tile output rows'),
                    ('g_seq', 'G sequence outputs at the code-0 rows'), ('g_loss', 'G training loss'),
                    ('gb_seq', 'GB tau at the code-0 rows'), ('gb_loss', 'GB training loss'),
                    ('g_pred', 'G predict_rows_m'), ('gb_pred', 'GB predict_rows_m')):
        same = torch.equal(ob[k], od[k])
        check(same, '%s: %s bitwise equal in the base and the diversity child' % (tag, what))
    # the gathered inputs really contain rows whose code differs (non-vacuous): the clamped context rows of the tiles
    halo = g.net.halo
    tid = dsb.frames['trial_id'][first_np].astype(np.int64)
    start = dsb.trial_start[tid][:, None]
    last = (dsb.trial_start[tid] + dsb.trial_n[tid] - 1)[:, None]
    ctx = np.minimum(np.maximum(first_np[:, None] + np.arange(-halo, HP['tile_len'] + halo)[None, :], start), last)
    ctx = np.unique(ctx.ravel())
    base0 = np.zeros(dsb.n_frames, bool)
    base0[rb] = True
    div0 = mask_d
    n_diff = int((base0[ctx] & ~div0[ctx]).sum())
    check(n_diff > 0, '%s: the gathered context holds %d rows coded 0 in the base child and -1 in the diversity child'
          % (tag, n_diff))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--children', default=os.path.join(MC.BASE, 'data', 'folds'))
    ap.add_argument('--pairs', default='f00:f00_k16V,f05:f05_k2V,f08:f08_k8V,f10:f10_k4V')
    ap.add_argument('--trials', type=int, default=3)
    ap.add_argument('--model-pt', default=None, help='state dict of a G model.pt (default: seeded initialisation)')
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    g, gb = build_models(a.model_pt)
    for pr in a.pairs.split(','):
        base, div = pr.split(':')
        run_pair(a.children, base, div, a.trials, g, gb)
    n_fail = sum(1 for ok, _ in RESULTS if not ok)
    print('C4 context (real trainer) %s (%d checks, %d failed)' % ('PASS' if n_fail == 0 else 'FAIL', len(RESULTS), n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
