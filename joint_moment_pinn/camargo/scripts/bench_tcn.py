#!/usr/bin/env python3
"""bench_tcn.py - time training steps and prediction passes of model G (TCN) as train.py runs them
(the tile-based shared sequence computation) for the run-time plan of stage 1 (make_configs.py
--estimates).  Runs in the pilot job (lumi/pilot.sbatch).

    python -I scripts/bench_tcn.py --dataset data/dataset_v1 --out pilot_results/bench_tcn
        [--device auto|cuda|cpu] [--batches 20] [--warmup 5] [--eval-batches 5]
        [--plan-epochs 60] [--max-seconds 480] [--threads N] [--batch-override B]
        [--conv-impl conv,gemm]

For every (channels, levels) of the stage-1 TCN grid (make_configs.TCN_GRID: c64_L3, c128_L3,
c64_L4, c128_L4; the learning rate does not change the cost), most expensive first, it builds the
model as train.py does (models.build_model; dataset resident on the device) and runs --warmup
untimed and --batches timed training steps through train.tile_step (hparams.batch // tile_len = 16
random training tiles of tile_len = 64 frames, each with halo context frames on both sides, gathered
by data_loading.DeviceData.gather_tiles; forward through TCN.forward_sequence, MSE over the training
rows of the tiles, backward, AdamW step), then --eval-batches timed prediction passes of train.py's
size (eval_batch // tile_len = 256 validation tiles).  The numbers of training steps per epoch and of
prediction passes come from the dataset's real tile lists (data_loading.list_tiles of the training,
validation and test rows), so it reports seconds per step, minutes per epoch (training pass plus
the validation pass train.py makes after every epoch) and minutes per run for --plan-epochs epochs
(default 60 = max_epochs, an upper bound; early stopping usually ends sooner) plus the final
prediction of the validation and test rows.  Convolution determinism is set as in train.py
(train.set_conv_determinism(); recorded in bench_tcn.json).  The sustained TFLOP/s (forward +
backward = 3 x the forward FLOPs of the tiles, make_configs.tcn_tile_flops) are reported too; an
architecture skipped because --max-seconds ran out is estimated from its FLOP count at the lowest
throughput measured.

--conv-impl: comma-separated convolution implementations to time (models.CONV_IMPLS: 'conv' =
nn.Conv1d, the train.py default; 'gemm' = matrix products, train.py with CAMARGO_TCN_CONV=gemm);
default both.  Each is measured for every architecture.

Writes OUT/bench_tcn.json (all numbers, per implementation, device, versions) and OUT/est_tcn.json
({"G": {config_id: minutes per run}} for every G config of the stage-1 grid, for the
implementation train.py will use: CAMARGO_TCN_CONV, default 'conv'), the --estimates file of
make_configs.py (one run alone on the GPU, i.e. make_configs.py --npar-tcn 1), and with several
implementations also OUT/est_tcn_<impl>.json for each.  Nothing is written to results/.
--batch-override replaces the rows per training step (tiles per step = B // tile_len; smoke tests
on a CPU only; the estimates then refer to that step size).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import data_loading as DL  # noqa: E402
import make_configs as MC  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402

EVAL_SPLITS = ('val', 'test_primary', 'test_secondary')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Time TCN (model G) training steps and prediction passes.')
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--batches', type=int, default=20, help='timed training steps per architecture')
    ap.add_argument('--warmup', type=int, default=5, help='untimed steps first (kernel selection)')
    ap.add_argument('--eval-batches', type=int, default=5)
    ap.add_argument('--plan-epochs', type=int, default=60)
    ap.add_argument('--max-seconds', type=float, default=480.0,
                    help='stop measuring new architectures after this time')
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads (default 2 on '
                                                             'cuda, 4 on cpu)')
    ap.add_argument('--batch-override', type=int, default=None,
                    help='rows per training step (tiles = B // tile_len); smoke tests only')
    ap.add_argument('--conv-impl', default=','.join(M.CONV_IMPLS),
                    help='comma-separated: conv (nn.Conv1d, train.py default), gemm')
    a = ap.parse_args(argv)
    for k in ('batches', 'eval_batches', 'plan_epochs'):
        if getattr(a, k) < 1:
            ap.error('--%s must be >= 1' % k.replace('_', '-'))
    if a.warmup < 0:
        ap.error('--warmup must be >= 0')
    a.impls = [s.strip() for s in a.conv_impl.split(',') if s.strip()]
    bad = [s for s in a.impls if s not in M.CONV_IMPLS]
    if bad or not a.impls:
        ap.error('--conv-impl: choose from %s' % (M.CONV_IMPLS,))
    return a


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def forward_flops(net, tile_len):
    """Forward FLOPs (2 per MAC) of one tile through TCN.forward_sequence."""
    return MC.tcn_tile_flops(net.channels, net.levels, net.kernel, tile_len, in_ch=net.in_ch,
                             out_dim=net.head.out_features)


def main(argv=None):
    a = parse_args(argv)
    if a.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    elif a.device == 'cuda' and not torch.cuda.is_available():
        print('ERROR: --device cuda requested but torch.cuda.is_available() is False')
        return 2
    else:
        device = torch.device(a.device)
    torch.set_num_threads(a.threads or (2 if device.type == 'cuda' else 4))
    determinism = T.set_conv_determinism()
    train_impl = T.tcn_conv_impl()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    ds = DL.load_dataset(os.path.abspath(a.dataset), mmap=True)
    rows = {s: ds.indices(s) for s in ('train',) + EVAL_SPLITS}
    n_train, n_val = int(rows['train'].size), int(rows['val'].size)
    n_pred = int(sum(rows[s].size for s in EVAL_SPLITS))
    if n_train == 0 or n_val == 0:
        print('ERROR: the dataset has no training or no validation rows')
        return 2
    dd = ds.to_device(device, fields=('X', 'Y'), extra=False, windows=True)
    load_s = time.time() - t0
    dev_name = torch.cuda.get_device_name(device) if device.type == 'cuda' else (platform.processor()
                                                                               or 'cpu')
    train_mask = torch.zeros(dd.X.shape[0], dtype=torch.bool, device=device)
    train_mask[dd.rows(rows['train'])] = True

    archs = {}
    for cid, hp in MC.model_grid('G'):
        archs.setdefault((hp['channels'], hp['levels']), []).append((cid, M.resolve_hparams('G', hp)))
    tile_lens = sorted({v[0][1]['tile_len'] for v in archs.values()})
    tiles = {T_: {s: ds.tiles(rows[s], T_) for s in ('train',) + EVAL_SPLITS} for T_ in tile_lens}
    print('bench_tcn: device %s (%s); rows train %d, val %d, val+test %d; dataset on device in %.1f s; '
          'deterministic convolutions %s (%s); conv implementations %s (train.py uses %s)'
          % (device, dev_name, n_train, n_val, n_pred, load_s, determinism['cudnn_deterministic'],
             determinism['gpu_conv_backend'], ','.join(a.impls), train_impl), flush=True)
    for T_ in tile_lens:
        print('  tiles of %d frames: ' % T_ + ', '.join('%s %d' % (s, tiles[T_][s].n_tiles)
                                                       for s in ('train',) + EVAL_SPLITS), flush=True)
    nets = {k: M.TCN(in_ch=int(dd.X.shape[1]), channels=k[0], levels=k[1],
                     kernel=v[0][1]['kernel'], window=v[0][1]['window']) for k, v in archs.items()}
    order = sorted(archs, key=lambda k: -forward_flops(nets[k], archs[k][0][1]['tile_len']))
    eval_batch = int(T.DEFAULT_EVAL_BATCH.get('G', T.MLP_EVAL_BATCH))
    rng = np.random.default_rng(0)
    res = {impl: {} for impl in a.impls}
    est = {impl: {} for impl in a.impls}
    t_bench = time.time()
    for impl in a.impls:
        for key in order:
            hp = archs[key][0][1]
            name = 'c%d_L%d' % key
            tile_len = int(hp['tile_len'])
            tl = tiles[tile_len]
            fwd = forward_flops(nets[key], tile_len)
            batch = int(a.batch_override or hp['batch'])
            S = max(1, batch // tile_len)
            if time.time() - t_bench > a.max_seconds:
                res[impl][name] = dict(measured=False, forward_mflop_per_tile=fwd / 1e6,
                                       tile_len=tile_len, tiles_per_step=S,
                                       note='not measured: --max-seconds reached')
                continue
            torch.manual_seed(0)
            model = M.build_model('G', hp, in_dim=int(dd.X.shape[1])).to(device)
            model.conv_impl = impl
            opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
            first_tr = dd.rows(tl['train'].first)
            n_sel_tr = tl['train'].n_sel
            model.train()

            def step():
                pick = rng.integers(0, tl['train'].n_tiles, size=S)
                nb = int(n_sel_tr[pick].sum())
                return T.tile_step(model, opt, dd, first_tr[dd.rows(pick)], tile_len, train_mask, nb)

            tw = time.time()
            for _ in range(a.warmup):
                step()
            sync(device)
            warm_s = time.time() - tw
            ts = time.time()
            for _ in range(a.batches):
                loss = step()
            sync(device)
            t_step = (time.time() - ts) / a.batches
            if not math.isfinite(float(loss.detach())):
                print('WARNING: %s %s non-finite training loss in the benchmark' % (impl, name))
            model.eval()
            E = T.eval_tiles_of(model, eval_batch)
            n_val_tiles = tl['val'].n_tiles
            pick = rng.integers(0, n_val_tiles, size=min(E, n_val_tiles))
            first_ev = dd.rows(tl['val'].first[pick])
            with torch.no_grad():
                x, _, _ = dd.gather_tiles(first_ev, tile_len, model.net.halo)
                model.predict_sequence(x)
                sync(device)
                te = time.time()
                for _ in range(a.eval_batches):
                    x, _, _ = dd.gather_tiles(first_ev, tile_len, model.net.halo)
                    model.predict_sequence(x)
                sync(device)
            t_eval = (time.time() - te) / a.eval_batches * (E / max(1, first_ev.shape[0]))
            steps = math.ceil(tl['train'].n_tiles / S)
            val_passes = math.ceil(n_val_tiles / E)
            pred_passes = sum(math.ceil(tl[s].n_tiles / E) for s in EVAL_SPLITS)
            epoch_s = steps * t_step + val_passes * t_eval
            pred_s = pred_passes * t_eval
            run_min = (a.plan_epochs * epoch_s + pred_s) / 60.0
            tflops = 3.0 * fwd * S / t_step / 1e12
            res[impl][name] = dict(
                measured=True, config_ids=[c for c, _ in archs[key]], batch=batch, tile_len=tile_len,
                tiles_per_step=S, halo=int(model.net.halo), eval_batch=eval_batch,
                eval_tiles_per_pass=E, receptive_field=int(model.net.receptive_field),
                input_offsets=list(model.net.offsets), forward_mflop_per_tile=fwd / 1e6,
                n_tiles_train=tl['train'].n_tiles,
                n_tiles_eval={s: tl[s].n_tiles for s in EVAL_SPLITS},
                warmup_seconds=warm_s, seconds_per_step=t_step, seconds_per_eval_batch=t_eval,
                steps_per_epoch=steps, val_passes_per_epoch=val_passes,
                final_prediction_passes=pred_passes, minutes_per_epoch=epoch_s / 60.0,
                minutes_final_prediction=pred_s / 60.0, minutes_per_run=run_min,
                plan_epochs=a.plan_epochs, training_tflops_achieved=tflops,
                eval_tflops_achieved=fwd * E / t_eval / 1e12, n_params=M.count_params(model))
            print('%-5s %-8s %8.4f s/step (%d tiles x %d) %7.4f s/eval pass (%d tiles)  %6.2f min/epoch  '
                  '%7.1f min per %d epochs  %.3f TFLOP/s  (warm-up %.1f s)'
                  % (impl, name, t_step, S, tile_len, t_eval, E, epoch_s / 60.0, run_min,
                     a.plan_epochs, tflops, warm_s), flush=True)
            for cid, _ in archs[key]:
                est[impl][cid] = round(run_min, 1)
            del model, opt
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        measured = [v['training_tflops_achieved'] for v in res[impl].values() if v.get('measured')]
        for key in order:
            name = 'c%d_L%d' % key
            if res[impl][name].get('measured') or not measured:
                continue
            hp = archs[key][0][1]
            tile_len = int(hp['tile_len'])
            tl = tiles[tile_len]
            rate = min(measured) * 1e12
            fwd = forward_flops(nets[key], tile_len)
            epoch_s = (3.0 * fwd * tl['train'].n_tiles + fwd * tl['val'].n_tiles) / rate
            pred_s = fwd * sum(tl[s].n_tiles for s in EVAL_SPLITS) / rate
            run_min = (a.plan_epochs * epoch_s + pred_s) / 60.0
            res[impl][name].update(minutes_per_run=run_min, estimated_from_tflops=min(measured))
            for cid, _ in archs[key]:
                est[impl][cid] = round(run_min, 1)
            print('%-5s %-8s not measured; %.1f min per %d epochs from its FLOP count at %.3f TFLOP/s'
                  % (impl, name, run_min, a.plan_epochs, min(measured)))
    info = dict(device=str(device), device_name=dev_name, dataset=os.path.abspath(a.dataset),
                dataset_created=ds.meta.get('created'), n_train=n_train, n_val=n_val,
                n_val_test=n_pred, load_seconds=load_s, plan_epochs=a.plan_epochs,
                batches=a.batches, warmup=a.warmup, eval_batches=a.eval_batches,
                batch_override=a.batch_override, conv_impls=a.impls, train_conv_impl=train_impl,
                archs=res.get(train_impl, res[a.impls[0]]), archs_by_impl=res,
                determinism=determinism, path='tiles (train.py shared sequence computation)',
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              torch=torch.__version__),
                note='minutes per run of one run alone on the device (make_configs --npar-tcn 1), '
                     'for plan_epochs epochs (upper bound: max_epochs) plus the final prediction; '
                     'archs = the implementation train.py uses (train_conv_impl)')
    T.write_json(os.path.join(out, 'bench_tcn.json'), info)
    main_impl = train_impl if train_impl in est else a.impls[0]
    if main_impl != train_impl:
        print('WARNING: train.py uses %s, not measured; est_tcn.json holds %s' % (train_impl, main_impl))
    T.write_json(os.path.join(out, 'est_tcn.json'), {'G': est[main_impl]})
    if len(a.impls) > 1:
        for impl in a.impls:
            T.write_json(os.path.join(out, 'est_tcn_%s.json' % impl), {'G': est[impl]})
    print('wrote %s/bench_tcn.json and est_tcn.json (%s; make_configs.py --estimates %s/est_tcn.json '
          '--npar-tcn 1)%s' % (out, main_impl, out, '' if len(a.impls) == 1 else
                               ' and est_tcn_<impl>.json for ' + ', '.join(a.impls)))
    return 0 if est[main_impl] else 1


if __name__ == '__main__':
    sys.exit(main())
