#!/usr/bin/env python3
"""predict_transfer.py - cross-lab inference of trained models (exp_transfer/PRE_SPEC.md; camargo A11,
dimitrov D5).  No training, no metric: a source run's model.pt is applied to the usable val /
test_primary / test_secondary rows of the TARGET dataset and the predictions are written like a
training run would (idx_<split>.npy, pred_<split>.npy) plus info.json and done.txt.

Treatments (input standardisation of the target frames)
  T1  source standardisation: target raw features standardised with the SOURCE dataset's meta.norm and,
      for models with physics input columns, the source's extra-column statistics (data_loading
      extra_stats over the source training rows)
  T2  target standardisation (primary): the TARGET's own meta.norm and extra statistics (no labels used)
Model B's wrench head always receives the target's own tau0n and Bg (physical quantities, unscaled).
Nothing is resampled or re-filtered.

Usage (one pass)
  python3 -I -B predict_transfer.py --source-run RUN_DIR --source-dataset DIR --target-dataset DIR
      --treatment T1|T2 --out OUT_DIR [--device auto|cuda|cpu] [--root WORK]
Usage (a list, one pass per line: direction treatment source_run source_dataset target_dataset out)
  python3 -I -B predict_transfer.py --passes passes.txt [--device ...] [--root WORK]
Passes whose out/done.txt exists are skipped.  Relative paths are resolved against --root (default cwd).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse, datetime, json, platform, time, traceback  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import data_loading as DL  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402

SPLITS = ('val', 'test_primary', 'test_secondary')
RATES_HZ = {'dataset_a7': 200.0, 'dataset_v1': 200.0, 'dataset_final': 100.0}   # meta.json carries no rate key
TREATMENTS = ('T1', 'T2')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def log(msg):
    print(f'[predict_transfer {now()}] {msg}', flush=True)


def resolve(p, root):
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(root, p))


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def one_pass(source_run, source_dataset, target_dataset, treatment, out, device, direction=''):
    t_total = time.time()
    if treatment not in TREATMENTS:
        raise ValueError(f'treatment {treatment!r} not in {TREATMENTS}')
    done_path = os.path.join(out, 'done.txt')
    if os.path.exists(done_path):
        log(f'skip {out}: done.txt exists')
        return 'skipped'
    os.makedirs(out, exist_ok=True)
    cfg = read_json(os.path.join(source_run, 'config.json'))
    met = read_json(os.path.join(source_run, 'metrics.json'))
    name = cfg['model']
    if name not in ('A', 'B', 'C', 'D', 'G'):
        raise ValueError(f'source model {name!r} is not a torch arm')
    hp = M.resolve_hparams(name, cfg.get('hparams') or {})
    extra = M.extra_of(name, hp)
    physics = name in ('B', 'C')
    windowed = name == 'G'
    log(f'{direction} {treatment}: source run {source_run} (model {name}, config {cfg.get("config_id")}, seed '
        f'{cfg.get("seed")}, extra {extra}) -> target {target_dataset}')

    tgt = DL.load_dataset(target_dataset, mmap=True)
    src_meta = read_json(os.path.join(source_dataset, 'meta.json'))
    if list(tgt.feature_names) != list(src_meta['feature_names']):
        raise ValueError('feature_names of the target and the source dataset differ')
    if list(tgt.target_names) != list(src_meta['target_names']):
        raise ValueError('target_names of the target and the source dataset differ')
    if cfg.get('dataset_created') not in (None, src_meta.get('created')):
        log(f'note: the source run records dataset_created {cfg.get("dataset_created")!r}; the source dataset here '
            f'was created {src_meta.get("created")!r}')
    norm_info = {'treatment': treatment}
    if treatment == 'T1':
        src = DL.load_dataset(source_dataset, mmap=True)
        tgt.norm_mean = np.asarray(src.norm_mean, dtype=np.float32).copy()
        tgt.norm_std = np.asarray(src.norm_std, dtype=np.float32).copy()
        norm_info['features'] = 'source meta.norm'
        if extra != 'none':
            t0 = time.time()
            tgt._extra_stats = tuple(np.asarray(a, dtype=np.float32).copy() for a in src.extra_stats())
            norm_info['extra'] = f'source extra_stats over {src.indices(0).size} source training rows ({time.time() - t0:.1f} s)'
    else:
        norm_info['features'] = 'target meta.norm'
        if extra != 'none':
            t0 = time.time()
            tgt.extra_stats()
            norm_info['extra'] = f'target extra_stats over {tgt.indices(0).size} target training rows ({time.time() - t0:.1f} s)'
    norm_info['norm_mean'] = [float(v) for v in tgt.norm_mean]
    norm_info['norm_std'] = [float(v) for v in tgt.norm_std]
    if extra != 'none':
        em, es = tgt.extra_stats()
        norm_info['extra_mean'] = [float(v) for v in em]
        norm_info['extra_std'] = [float(v) for v in es]

    dev = T.pick_device(device)
    fields = ('X', 'Y') + (('tau0n', 'Bg') if physics else ())
    t0 = time.time()
    dd = tgt.to_device(dev, fields=fields, extra=extra, windows=windowed)
    log(f'target resident on {dev}: X {tuple(dd.X.shape)} in {time.time() - t0:.1f} s')
    idx = {s: tgt.indices(s) for s in SPLITS}
    used = np.concatenate([idx[s] for s in SPLITS])
    bad = np.intersect1d(dd.x_nonfinite_rows, used)
    if bad.size:
        raise ValueError(f'{bad.size} target evaluation rows have non-finite inputs, e.g. rows {bad[:5].tolist()}')
    if physics:
        for nm in ('tau0n', 'Bg'):
            nb = T.check_finite_rows(getattr(dd, nm), used)
            if nb:
                raise ValueError(f'{nb} target evaluation rows have non-finite {nm}')

    torch.manual_seed(0)
    model = M.build_model(name, hp, in_dim=int(dd.X.shape[1])).to(dev)
    state = torch.load(os.path.join(source_run, 'model.pt'), map_location=dev, weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        raise RuntimeError(f'model.pt of {source_run} does not fit a model {name} with input width {dd.X.shape[1]}: {e}')
    model.eval()
    conv_impl = None
    if windowed:
        conv_impl = T.tcn_conv_impl()
        model.conv_impl = conv_impl
        if cfg.get('tcn_conv_impl') not in (None, conv_impl):
            log(f'note: source run trained with tcn_conv_impl {cfg.get("tcn_conv_impl")}, predicting with {conv_impl}')
    eval_batch = int(hp.get('eval_batch', T.DEFAULT_EVAL_BATCH.get(name, T.MLP_EVAL_BATCH)))
    log('model ' + M.describe(model) + (f'; convolutions {conv_impl}' if conv_impl else ''))

    info = {'direction': direction, 'treatment': treatment, 'source_run': os.path.abspath(source_run),
            'source_run_name': cfg.get('run_name'), 'model': name, 'config_id': cfg.get('config_id'),
            'seed': cfg.get('seed'), 'hparams': hp, 'extra_inputs': extra, 'n_extra_cols': int(DL.n_extra_cols(extra)),
            'source_fingerprint': met.get('fingerprint'), 'source_n_params': met.get('n_params'),
            'n_params': M.count_params(model), 'source_dataset': os.path.abspath(source_dataset),
            'source_dataset_created': src_meta.get('created'),
            'source_dataset_rate_hz': RATES_HZ.get(os.path.basename(os.path.abspath(source_dataset).rstrip('/'))),
            'target_dataset': os.path.abspath(target_dataset), 'target_dataset_created': tgt.meta.get('created'),
            'target_dataset_rate_hz': RATES_HZ.get(os.path.basename(os.path.abspath(target_dataset).rstrip('/'))),
            'halo': int(model.net.halo) if windowed else None,
            'window_clipped': ({s: int(tgt.window_clipped(idx[s], model.net.halo).sum()) for s in SPLITS}
                               if windowed else None),
            'target_split_definition_version': (tgt.meta.get('split_definition') or {}).get('version'),
            'standardisation': norm_info, 'tcn_conv_impl': conv_impl, 'eval_batch': eval_batch, 'device': str(dev),
            'device_name': torch.cuda.get_device_name(0) if dev.type == 'cuda' else platform.processor() or 'cpu',
            'versions': {'torch': torch.__version__, 'numpy': np.__version__, 'python': platform.python_version()},
            'code_hash': T.code_hash(), 'splits': {}, 'input_width': int(dd.X.shape[1]),
            'n_nonfinite_input_rows_total': int(dd.x_nonfinite_rows.size),
            'note': ('inference only; no resampling or re-filtering (the source and target datasets differ in '
                     'sampling rate and filtering; G windows are counted in frames)')}
    for s in SPLITS:
        rows = idx[s]
        t0 = time.time()
        rows_t = torch.as_tensor(rows.astype(np.int64), device=dev)
        pred = T.predict_rows(model, dd, rows_t, eval_batch).detach().cpu().numpy().astype(np.float32)
        if pred.shape != (rows.size, DL.N_TARGETS):
            raise RuntimeError(f'prediction for {s} has shape {pred.shape}')
        T.write_npy(os.path.join(out, f'idx_{s}.npy'), rows.astype(np.int32))
        T.write_npy(os.path.join(out, f'pred_{s}.npy'), pred)
        y = np.asarray(tgt.Y[rows], dtype=np.float64)
        fin = np.isfinite(pred).all(axis=1)
        d = pred.astype(np.float64) - y
        info['splits'][s] = {'n': int(rows.size), 'n_nonfinite_pred': int((~fin).sum()),
                             'seconds': round(time.time() - t0, 3),
                             'val_pooled_rmse_for_log_only': float(np.sqrt(np.mean(d[fin] ** 2))) if s == 'val' and fin.any() else None}
        log(f'{s}: {rows.size} rows predicted in {time.time() - t0:.1f} s, non-finite {int((~fin).sum())}'
            + (f', pooled RMSE {info["splits"][s]["val_pooled_rmse_for_log_only"]:.4f} N m/kg' if s == 'val' else
               ' (test metrics are not computed here: blinding)'))
    info['total_seconds'] = round(time.time() - t_total, 3)
    info['finished'] = now()
    T.write_json(os.path.join(out, 'info.json'), info)
    T.write_text(done_path, f'{direction} {treatment} {os.path.basename(source_run.rstrip("/"))} {now()}\n')
    del dd, model
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return 'done'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--passes', help='file with one pass per line: direction treatment source_run source_dataset target_dataset out')
    ap.add_argument('--source-run')
    ap.add_argument('--source-dataset')
    ap.add_argument('--target-dataset')
    ap.add_argument('--treatment', choices=TREATMENTS)
    ap.add_argument('--out')
    ap.add_argument('--direction', default='')
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--root', default=os.getcwd())
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    passes = []
    if a.passes:
        with open(resolve(a.passes, root)) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) != 6:
                    raise SystemExit(f'bad pass line: {line!r}')
                passes.append(parts)
    else:
        if not all((a.source_run, a.source_dataset, a.target_dataset, a.treatment, a.out)):
            raise SystemExit('give --passes or all of --source-run --source-dataset --target-dataset --treatment --out')
        passes.append([a.direction or 'single', a.treatment, a.source_run, a.source_dataset, a.target_dataset, a.out])
    log(f'{len(passes)} pass(es), root {root}, device {a.device}')
    failures = 0
    counts = {'done': 0, 'skipped': 0, 'failed': 0}
    for direction, treatment, src_run, src_ds, tgt_ds, out in passes:
        try:
            r = one_pass(resolve(src_run, root), resolve(src_ds, root), resolve(tgt_ds, root), treatment,
                         resolve(out, root), a.device, direction)
            counts[r] += 1
        except Exception:
            counts['failed'] += 1
            failures += 1
            log(f'FAILED {direction} {treatment} {src_run} -> {out}\n{traceback.format_exc()}')
    log(f'finished: {counts}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
