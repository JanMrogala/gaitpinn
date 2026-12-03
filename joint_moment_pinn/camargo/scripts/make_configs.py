#!/usr/bin/env python3
"""make_configs.py - run configs and chunk files for the LUMI stages (pilot, stage 1, stage 2).

Usage
  python3 -I make_configs.py --stage 1 --out CONFIG_ROOT [--dataset data/dataset_v1]
      [--results results] [--npar 3] [--chunk-minutes 150]
  python3 -I make_configs.py --stage 2 --out CONFIG_ROOT --selection selection.json [...]
  python3 -I make_configs.py --stage pilot --out CONFIG_ROOT
Further options: --npar-tcn N (parallel runs in the TCN chunks, default 1: TCN runs are long and
  GPU-bound), --estimates EST.json ({model: minutes} or {model: {config_id: minutes, "default":
  minutes}}; for G also architecture keys c64_L3, c128_L3, c64_L4, c128_L4 (any learning rate;
  a full config_id wins); overrides the built-in estimates of the listed models, e.g. the
  est_tcn.json that bench_tcn.py writes in the pilot),
  --est-scale F (multiplies all estimates), --config-prefix configs (where CONFIG_ROOT lives
  relative to the LUMI work dir), --work DIR (LUMI work dir, only for the printed command).

Writes
  CONFIG_ROOT/stage<k>/<run_name>.json, one per run (CONFIG FORMAT: run_name, model, seed,
    config_id, hparams, dataset, out), run_name = <model>_<config_id>_s<seed>, out =
    <results>/<run_name>; dataset and out are relative to the LUMI work dir.
  CONFIG_ROOT/stage<k>/chunks/chunk_000.txt ...: one config path per line
    (<config-prefix>/stage<k>/<run_name>.json); stale chunk_*.txt files are deleted first.
  CONFIG_ROOT/stage<k>/plan.csv: chunk, group, position, run, estimate, simulated start/end.
  --stage pilot: CONFIG_ROOT/pilot/<run_name>.json, one small config per model, out =
    pilot_results/<run_name> (never results/, so a 2-epoch pilot can not mark a stage run done).
Stage 1 = the GRIDS (83 runs, seed 0); stage 2 = seeds 1 and 2 of the config selected per model
in selection.json ({model: config_id}, written by evaluate.py --select-stage1; 18 runs), plus seeds 1
and 2 of model A at B's selected config when A selected a different one (K4 compares B with the
physics-off network of identical architecture, PRE_SPEC line 38; 20 runs then).  This seed plan is
PRE_SPEC.md Amendment A3 items 1 and 4 (it replaces the base text's 3 seeds per configuration).
F (HGB) configs carry n_sub = null: all training rows (A1 item 8 subsamples kernel ridge only).

Chunking: each chunk is one array task whose runs are started by 'xargs -P NPAR' in file order,
so its wall time is simulated as list scheduling of the estimates on NPAR slots.  TCN runs (G)
get their own chunks; a run longer than --chunk-minutes gets a chunk of its own; every non-TCN
chunk holds at most one HGB run (F, CPU-bound on the 7 cores).  The number of chunks is the
smallest one (at least the number of F runs) for which every chunk fits in --chunk-minutes; runs
are placed longest first, filling chunks up to the balanced lower bound max(longest run,
total / (chunks x NPAR)) with the least growth of the simulated wall time (ties: the chunk that
already runs longest, so short runs fill idle slots beside long ones).
Balanced chunks keep a wide margin below the 3 h job limit when the estimates are too low.
The estimates (minutes per run, about 6.8 M training rows: AB06 397 k, AB09 363 k training rows
x 18 subjects; MLP, KRR and HGB runs sharing one MI250X GCD with NPAR-1 other runs, TCN runs alone
on it) are in EST_TABLE below and in lumi/README.md.  TCN estimates (tcn_estimate_minutes) are
placeholders for train.py's shared sequence computation of G: per epoch, TCN_TILES['train'] training
tiles in steps of TCN_TILES_PER_STEP tiles and TCN_TILES['val'] validation tiles in forward passes of
TCN_EVAL_TILES tiles, at an ASSUMED sustained TCN_ASSUMED_TFLOPS plus an ASSUMED fixed
TCN_STEP_OVERHEAD_S per training step and per forward pass:
    minutes = [TCN_PLAN_EPOCHS x (steps x (3 S F / R + o) + val_passes x (E F / R + o))
               + pred_passes x (E F / R + o)] / 60
with F = tcn_tile_flops (forward FLOPs of one tile of tile_len + 2 halo frames through the valid
convolution stack), R = TCN_ASSUMED_TFLOPS, o = TCN_STEP_OVERHEAD_S, S = tiles per step, E = tiles
per forward pass, 3 = forward + backward, TCN_PLAN_EPOCHS = max_epochs (an upper bound); replace
them by the pilot's bench_tcn.py measurements (--estimates).  A run longer than
the 3 h job limit needs several submissions of its chunk (train.py resumes from ckpt.pt after every
epoch; E, F and H can not resume, so their estimates must stay below the limit).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import csv
import glob
import itertools
import json
import math

MODELS = ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'oracle')
MLP_GRID = (('hidden', (256, 512)), ('depth', (3, 4)), ('lr', (1e-3, 3e-4)))
LAMS = (0.1, 1, 10)
TCN_GRID = (('channels', (64, 128)), ('levels', (3, 4)), ('lr', (1e-3, 3e-4)))
KRR_GRID = (('alpha', (1e-2, 1e-1, 1)), ('gamma_scale', (0.5, 1, 2)))
HGB_GRID = (('max_iter', (300, 1000)), ('learning_rate', (0.05, 0.1)),
            ('max_leaf_nodes', (31, 127)))
MLP_FIXED = {'wd': 1e-5, 'batch': 4096, 'patience': 10, 'max_epochs': 60}
TCN_FIXED = {'kernel': 5, 'window': 201, 'wd': 1e-5, 'batch': 1024, 'patience': 10,
             'max_epochs': 60, 'tile_len': 64}
KRR_FIXED = {'n_sub': 50000}
HGB_FIXED = {'n_sub': None}      # all training rows (A1 item 8)
PILOT_IDS = {'A': 'h256_d3_lr1e-3', 'B': 'h256_d3_lr1e-3', 'C': 'h256_d3_lr1e-3_lam1',
             'D': 'h256_d3_lr1e-3', 'E': 'a1e-2_g0.5', 'F': 'it300_lr0.05_l31',
             'G': 'c64_L4_lr1e-3', 'H': 'a1e-2_g0.5', 'oracle': 'oracle'}
STAGE_SEEDS = {'1': (0,), '2': (1, 2), 'pilot': (0,)}   # PRE_SPEC.md Amendment A3 item 1
EXPECTED_STAGE1 = {'A': 8, 'B': 8, 'C': 24, 'D': 8, 'E': 9, 'F': 8, 'G': 8, 'H': 9, 'oracle': 1}

# Minutes per run, wall clock, for about 6.8 M training rows (18 subjects).  MLP, KRR, HGB: while
# sharing one MI250X GCD (7 cores, 60 GB) with NPAR-1 other runs (MLP: the earlier 3.5 M-row
# numbers x 1.8; HGB: per-iteration cost measured on 100 k synthetic rows, 4 threads, scaled
# linearly to 6.8 M rows and 5 threads, 3 joints, all iterations, plus the early-stopping passes).
# TCN: alone on the GCD (--npar-tcn 1), tcn_estimate_minutes (see the module docstring): the shared
# sequence computation of train.py (tiles of 64 frames, 16 per step) at an assumed
# TCN_ASSUMED_TFLOPS plus an assumed TCN_STEP_OVERHEAD_S per step / forward pass, for
# TCN_PLAN_EPOCHS epochs.  TCN_TILES: tiles of 64 frames holding >= 1 selected row in dataset_v1
# (created 2026-10-20T19:23:37Z; data_loading.list_tiles): train 115 620 (6 533 177 rows), val
# 25 034, test_primary 6 146, test_secondary 6 432.  The window path measured 0.23-1.74 TFLOP/s on
# the MI250X in the pilot (bench_tcn.json); 0.5 and 20 ms are assumptions, not measurements.
# Planning numbers only; replace after the pilot.
TCN_TILES = {'train': 115620, 'val': 25034, 'pred': 25034 + 6146 + 6432}
TCN_TILES_LEN = 64
TCN_TILES_PER_STEP = 16
TCN_EVAL_TILES = 256
TCN_IN_CH = 56
TCN_ASSUMED_TFLOPS = 0.5
TCN_STEP_OVERHEAD_S = 0.02
TCN_PLAN_EPOCHS = 60


def tcn_halo(kernel, levels):
    """Receptive-field half-width of the TCN (models.tcn_halo; no torch import here)."""
    return int(sum(2 * (2 ** i) * ((kernel - 1) // 2) for i in range(levels)))


def tcn_tile_flops(channels, levels, kernel=5, tile_len=TCN_TILES_LEN, in_ch=TCN_IN_CH, out_dim=3):
    """Forward FLOPs (2 per multiply-add) of models.TCN.forward_sequence on ONE tile of tile_len +
    2 halo frames: valid convolutions (output length shrinks by 2 d (k - 1) / 2 per conv), the 1x1
    residual conv of the first block, and the linear head at the tile_len outputs."""
    n = tile_len + 2 * tcn_halo(kernel, levels)
    cin, fl = in_ch, 0.0
    for i in range(levels):
        d = 2 ** i
        n1 = n - d * (kernel - 1)
        fl += 2.0 * n1 * channels * cin * kernel
        n2 = n1 - d * (kernel - 1)
        fl += 2.0 * n2 * channels * channels * kernel
        if cin != channels:
            fl += 2.0 * n2 * channels * cin
        n, cin = n2, channels
    return fl + 2.0 * tile_len * channels * out_dim


def tcn_estimate_minutes(hp, epochs=TCN_PLAN_EPOCHS, tflops=TCN_ASSUMED_TFLOPS,
                         overhead_s=TCN_STEP_OVERHEAD_S):
    """Placeholder minutes per G run (formula in the module docstring).  Tile counts for another
    tile_len are scaled by 64 / tile_len (approximation)."""
    T = int(hp.get('tile_len', TCN_TILES_LEN))
    S = max(1, int(hp.get('batch', 1024)) // T)
    E = max(1, int(hp.get('eval_batch', 16384)) // T)
    f = tcn_tile_flops(hp['channels'], hp['levels'], hp.get('kernel', 5), T)
    scale = TCN_TILES_LEN / float(T)
    steps = math.ceil(TCN_TILES['train'] * scale / S)
    val_passes = math.ceil(TCN_TILES['val'] * scale / E)
    pred_passes = math.ceil(TCN_TILES['pred'] * scale / E)
    rate = tflops * 1e12
    step_s = 3.0 * S * f / rate + overhead_s
    pass_s = E * f / rate + overhead_s
    return (epochs * (steps * step_s + val_passes * pass_s) + pred_passes * pass_s) / 60.0


EST_TABLE = {
    'mlp_base': {(256, 3): 15.0, (256, 4): 18.0, (512, 3): 22.0, (512, 4): 27.0},
    'mlp_factor': {'A': 1.0, 'B': 1.15, 'C': 1.15, 'D': 1.05},
    'tcn': {(c, lv): tcn_estimate_minutes({'channels': c, 'levels': lv})
            for c in (64, 128) for lv in (3, 4)},
    'krr': 10.0,
    'hgb': {(300, 31): 15.0, (300, 127): 30.0, (1000, 31): 45.0, (1000, 127): 95.0},
    'oracle': 2.0,
}
CPU_HEAVY = ('F',)
LUMI_WORK = '/scratch/PROJECT_ID/USERNAME/camargo_pinn'
JOB_LIMIT_MIN = 180.0
RESUMABLE = ('A', 'B', 'C', 'D', 'G')     # train.py checkpoints after every epoch
BUDGET_GPU_HOURS = {'1': 100.0, 'total': 150.0}


def sci(x):
    """1e-3 -> '1e-3', 3e-4 -> '3e-4', 1 -> '1'; values >= 1 use %g."""
    x = float(x)
    if x >= 1 or x <= 0:
        return '%g' % x
    e = int(math.floor(math.log10(x) + 1e-12))
    m = x / 10.0 ** e
    if abs(m - round(m)) < 1e-9:
        return '%de%d' % (int(round(m)), e)
    return '%g' % x


def g(x):
    return '%g' % float(x)


def product(grid):
    keys = [k for k, _ in grid]
    for vals in itertools.product(*[v for _, v in grid]):
        yield dict(zip(keys, vals))


def model_grid(model):
    """List of (config_id, hparams) for one model, in a fixed order."""
    out = []
    if model in ('A', 'B', 'D', 'C'):
        for p in product(MLP_GRID):
            base = 'h%d_d%d_lr%s' % (p['hidden'], p['depth'], sci(p['lr']))
            hp = dict(p)
            hp.update(MLP_FIXED)
            if model == 'C':
                for lam in LAMS:
                    hpc = dict(hp)
                    hpc['lam'] = lam
                    out.append(('%s_lam%s' % (base, g(lam)), hpc))
            else:
                out.append((base, hp))
    elif model == 'G':
        for p in product(TCN_GRID):
            hp = {'channels': p['channels'], 'levels': p['levels'], 'lr': p['lr']}
            hp.update(TCN_FIXED)
            out.append(('c%d_L%d_lr%s' % (p['channels'], p['levels'], sci(p['lr'])), hp))
    elif model in ('E', 'H'):
        for p in product(KRR_GRID):
            hp = dict(p)
            hp.update(KRR_FIXED)
            out.append(('a%s_g%s' % (sci(p['alpha']), g(p['gamma_scale'])), hp))
    elif model == 'F':
        for p in product(HGB_GRID):
            hp = dict(p)
            hp.update(HGB_FIXED)
            out.append(('it%d_lr%s_l%d' % (p['max_iter'], g(p['learning_rate']),
                                            p['max_leaf_nodes']), hp))
    elif model == 'oracle':
        out.append(('oracle', {}))
    else:
        raise ValueError(model)
    ids = [c for c, _ in out]
    assert len(ids) == len(set(ids)), model
    return out


def make_config(model, config_id, hp, seed, dataset, results):
    run_name = '%s_%s_s%d' % (model, config_id, seed)
    return {'run_name': run_name, 'model': model, 'seed': seed, 'config_id': config_id,
            'hparams': hp, 'dataset': dataset, 'out': '%s/%s' % (results.rstrip('/'), run_name)}


def builtin_estimate(model, hp):
    t = EST_TABLE
    if model in t['mlp_factor']:
        key = (hp['hidden'], hp['depth'])
        base = t['mlp_base'].get(key, 8.0 * (hp['hidden'] / 256.0) * (hp['depth'] / 3.0))
        return base * t['mlp_factor'][model]
    if model == 'G':
        key = (hp['channels'], hp['levels'])
        if key in t['tcn'] and hp.get('tile_len', TCN_TILES_LEN) == TCN_TILES_LEN \
                and hp.get('batch', 1024) == 1024 and hp.get('kernel', 5) == 5:
            return t['tcn'][key]
        return tcn_estimate_minutes(hp)
    if model in ('E', 'H'):
        return t['krr'] * (hp.get('n_sub', 50000) / 50000.0) ** 1.5
    if model == 'F':
        key = (hp['max_iter'], hp['max_leaf_nodes'])
        return t['hgb'].get(key, 40.0 * hp['max_iter'] / 1000.0)
    return t['oracle']


def tcn_arch_key(hp):
    """'c64_L3' etc.: the architecture part of a G config_id (estimates do not depend on lr)."""
    try:
        return 'c%d_L%d' % (int(hp['channels']), int(hp['levels']))
    except (KeyError, TypeError, ValueError):
        return None


def estimate(cfg, overrides, scale):
    m, cid = cfg['model'], cfg['config_id']
    if overrides and m in overrides:
        v = overrides[m]
        if isinstance(v, dict):
            if cid in v:
                return float(v[cid]) * scale
            arch = tcn_arch_key(cfg['hparams']) if m == 'G' else None
            if arch is not None and arch in v:
                return float(v[arch]) * scale
            if 'default' in v:
                return float(v['default']) * scale
        else:
            return float(v) * scale
    return builtin_estimate(m, cfg['hparams']) * scale


def simulate(ests, npar):
    """xargs -P npar list scheduling: returns (wall time, start times) for runs in order."""
    finish = [0.0] * max(1, npar)
    starts = []
    for e in ests:
        i = min(range(len(finish)), key=lambda k: finish[k])
        starts.append(finish[i])
        finish[i] += e
    return (max(finish) if ests else 0.0), starts


def assign(runs, k, npar, target):
    """Assign runs (longest first) to k chunks.  Preferred: a chunk without another CPU-heavy
    run whose simulated wall time stays <= target, choosing the least growth and, on ties, the
    chunk that already runs longest (short runs fill the idle slots beside long ones).
    Otherwise: the chunk with the smallest resulting wall time (CPU-heavy rule kept if possible).
    """
    bins = [[] for _ in range(k)]
    spans = [0.0] * k
    for r in runs:
        heavy = r['model'] in CPU_HEAVY
        cands = []
        for i, b in enumerate(bins):
            new = simulate([x['est'] for x in b] + [r['est']], npar)[0]
            clash = heavy and any(x['model'] in CPU_HEAVY for x in b)
            cands.append((i, new, new - spans[i], clash))
        pick = None
        ok = [c for c in cands if not c[3] and c[1] <= target + 1e-9]
        if ok:
            pick = min(ok, key=lambda c: (round(c[2], 6), -round(spans[c[0]], 6), c[0]))
        else:
            pool = [c for c in cands if not c[3]] or cands
            pick = min(pool, key=lambda c: (round(c[1], 6), round(c[2], 6), c[0]))
        bins[pick[0]].append(r)
        spans[pick[0]] = pick[1]
    return bins


def plan_group(runs, npar, limit):
    """Every run longer than limit gets a chunk of its own (it needs several submissions; its own
    array task lets the long runs proceed in parallel).  For the others: the smallest number of
    chunks (>= number of CPU-heavy runs) whose simulated wall times all fit in limit; within it,
    chunks are filled up to the lower bound of the best balanced wall time, max(longest run,
    total / (chunks * npar))."""
    runs = sorted(runs, key=lambda r: (-r['est'], r['run_name']))
    alone = [[r] for r in runs if r['est'] > limit + 1e-9]
    runs = [r for r in runs if r['est'] <= limit + 1e-9]
    if not runs:
        return alone
    return alone + _plan_fitting(runs, npar, limit)


def _plan_fitting(runs, npar, limit):
    n_heavy = sum(r['model'] in CPU_HEAVY for r in runs)
    total = sum(r['est'] for r in runs)
    longest = max(r['est'] for r in runs)
    k = max(1, n_heavy, int(math.ceil(total / (npar * limit) - 1e-9)))
    while True:
        target = max(longest, total / (k * npar))
        bins = assign(runs, k, npar, target)
        spans = [simulate([x['est'] for x in b], npar)[0] for b in bins]
        if max(spans) <= limit + 1e-9 or k >= len(runs):
            return [b for b in bins if b]
        k += 1


def plan_chunks(runs, npar, npar_tcn, limit):
    """[(group, npar, [runs in xargs order])]: non-TCN chunks first, then TCN chunks."""
    chunks = []
    main = [r for r in runs if r['model'] != 'G']
    tcn = [r for r in runs if r['model'] == 'G']
    if main:
        chunks += [('main', npar, b) for b in plan_group(main, npar, limit)]
    if tcn:
        chunks += [('tcn', npar_tcn, b) for b in plan_group(tcn, npar_tcn, limit)]
    return chunks


def load_selection(path):
    with open(path) as f:
        sel = json.load(f)
    if isinstance(sel, dict) and isinstance(sel.get('selection'), dict):
        sel = sel['selection']
    out = {}
    for k, v in sel.items():
        if k not in MODELS:
            print('WARNING: selection key %r is not a model; ignored' % k)
            continue
        if isinstance(v, dict):
            v = v.get('config_id')
        out[k] = str(v)
    return out


def summarise_models(runs):
    counts = {}
    for r in runs:
        counts[r['model']] = counts.get(r['model'], 0) + 1
    return ' '.join('%s%d' % (m, counts[m]) for m in MODELS if m in counts)


def write_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)
        f.write('\n')


def submissions(minutes):
    """3-h submissions a resumable chunk of the given length needs (10 min per start lost)."""
    return int(math.ceil(minutes / (JOB_LIMIT_MIN - 10.0)))


def array_range(lo, hi):
    return '%d' % lo if lo == hi else '%d-%d' % (lo, hi)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Write run configs and chunk files.')
    ap.add_argument('--stage', required=True, choices=('1', '2', 'pilot'))
    ap.add_argument('--out', required=True, help='CONFIG_ROOT (uploaded to WORK/configs)')
    ap.add_argument('--dataset', default='data/dataset_v1')
    ap.add_argument('--results', default=None,
                    help='results dir relative to the work dir (default results; pilot: '
                         'pilot_results)')
    ap.add_argument('--selection', default=None, help='selection.json (stage 2)')
    ap.add_argument('--npar', type=int, default=3)
    ap.add_argument('--npar-tcn', type=int, default=1,
                    help='parallel runs per GCD in the TCN chunks (default 1)')
    ap.add_argument('--chunk-minutes', type=float, default=150.0)
    ap.add_argument('--estimates', default=None, help='JSON with per-model minute estimates')
    ap.add_argument('--est-scale', type=float, default=1.0)
    ap.add_argument('--config-prefix', default='configs')
    ap.add_argument('--work', default=LUMI_WORK)
    args = ap.parse_args(argv)
    if args.npar < 1 or (args.npar_tcn is not None and args.npar_tcn < 1):
        raise SystemExit('--npar must be >= 1')
    npar_tcn = args.npar_tcn
    stage = args.stage
    results = args.results or ('pilot_results' if stage == 'pilot' else 'results')
    sub = 'pilot' if stage == 'pilot' else 'stage%s' % stage
    sdir = os.path.join(os.path.abspath(args.out), sub)
    os.makedirs(sdir, exist_ok=True)

    cfgs = []
    if stage == '1':
        for m in MODELS:
            for cid, hp in model_grid(m):
                cfgs.append(make_config(m, cid, hp, 0, args.dataset, results))
    elif stage == '2':
        if not args.selection:
            raise SystemExit('--stage 2 needs --selection selection.json')
        sel = load_selection(args.selection)
        for m in MODELS:
            if m not in sel:
                print('WARNING: no selected config for model %s; it gets no stage-2 runs' % m)
                continue
            grid = dict(model_grid(m))
            if sel[m] not in grid:
                raise SystemExit('selection %s=%r is not in the stage-1 grid (%s)'
                                 % (m, sel[m], ', '.join(sorted(grid))))
            for seed in STAGE_SEEDS['2']:
                cfgs.append(make_config(m, sel[m], grid[sel[m]], seed, args.dataset, results))
        # K4 (PRE_SPEC line 38): B against the physics-off network with identical architecture and
        # inputs, i.e. model A at B's selected config_id (its seed 0 is in the stage-1 grid of A)
        if 'A' in sel and 'B' in sel and sel['B'] != sel['A']:
            grid_a = dict(model_grid('A'))
            if sel['B'] not in grid_a:
                raise SystemExit('B config %r is not in the grid of A' % sel['B'])
            for seed in STAGE_SEEDS['2']:
                cfgs.append(make_config('A', sel['B'], grid_a[sel['B']], seed, args.dataset, results))
            print('K4: model A at B\'s selected config %s added (seeds %s; seed 0 is in stage 1)'
                  % (sel['B'], ', '.join(str(s) for s in STAGE_SEEDS['2'])))
        elif 'B' in sel and 'A' not in sel:
            print('WARNING: no selected config for A; K4 needs A at B\'s config %s, which gets no '
                  'stage-2 runs' % sel['B'])
    else:
        for m in MODELS:
            grid = dict(model_grid(m))
            cfgs.append(make_config(m, PILOT_IDS[m], grid[PILOT_IDS[m]], 0, args.dataset,
                                    results))

    names = set()
    for c in cfgs:
        write_json(os.path.join(sdir, c['run_name'] + '.json'), c)
        names.add(c['run_name'] + '.json')
    extra = sorted(os.path.basename(p) for p in glob.glob(os.path.join(sdir, '*.json'))
                   if os.path.basename(p) not in names)
    if extra:
        print('WARNING: %d config files in %s are not part of this plan (left in place, not in '
              'any chunk): %s' % (len(extra), sdir, ', '.join(extra[:10])))
    counts = {}
    for c in cfgs:
        counts[c['model']] = counts.get(c['model'], 0) + 1
    print('stage %s: %d configs in %s' % (stage, len(cfgs), sdir))
    print('  per model: ' + ', '.join('%s %d' % (m, counts[m]) for m in MODELS if m in counts))
    if stage == '1' and counts != EXPECTED_STAGE1:
        raise SystemExit('stage-1 grid has %s, expected %s' % (counts, EXPECTED_STAGE1))

    if stage == 'pilot':
        print('pilot (from %s): sbatch scripts/lumi/pilot.sbatch' % args.work)
        print('  runs each configs/pilot/*.json with --max-epochs 2 --max-frames 200000 '
              '--overwrite; outputs in %s/' % results)
        return 0

    overrides = None
    if args.estimates:
        with open(args.estimates) as f:
            overrides = json.load(f)
    runs = []
    for c in cfgs:
        runs.append({'run_name': c['run_name'], 'model': c['model'],
                     'config_id': c['config_id'], 'seed': c['seed'],
                     'est': estimate(c, overrides, args.est_scale)})
    for r in runs:
        if r['est'] > args.chunk_minutes:
            print('WARNING: %s estimate %.0f min exceeds --chunk-minutes %.0f'
                  % (r['run_name'], r['est'], args.chunk_minutes))
        if r['est'] > JOB_LIMIT_MIN:
            if r['model'] in RESUMABLE:
                print('  %s: about %d submissions of its chunk (3 h limit; resumes from ckpt.pt '
                      'after every epoch)' % (r['run_name'], submissions(r['est'])))
            else:
                print('WARNING: %s (model %s) can not resume and its estimate exceeds the 3 h job '
                      'limit: it would never finish' % (r['run_name'], r['model']))
    chunks = plan_chunks(runs, args.npar, npar_tcn, args.chunk_minutes)

    cdir = os.path.join(sdir, 'chunks')
    os.makedirs(cdir, exist_ok=True)
    for p in glob.glob(os.path.join(cdir, 'chunk_*.txt')):
        os.remove(p)
    plan_rows = []
    total_gcd_min = 0.0
    groups = {}
    print('chunks (xargs order, simulated with the stated NPAR):')
    for ci, (grp, npar, rs) in enumerate(chunks):
        span, starts = simulate([r['est'] for r in rs], npar)
        total_gcd_min += span
        groups.setdefault(grp, []).append(ci)
        with open(os.path.join(cdir, 'chunk_%03d.txt' % ci), 'w') as f:
            for r in rs:
                f.write('%s/%s/%s.json\n' % (args.config_prefix.rstrip('/'), sub, r['run_name']))
        for pos, (r, st) in enumerate(zip(rs, starts)):
            plan_rows.append([ci, grp, npar, pos, r['run_name'], r['model'], r['config_id'],
                              r['seed'], '%.1f' % r['est'], '%.1f' % st, '%.1f' % (st + r['est'])])
        flag = '' if span <= args.chunk_minutes else '  (exceeds --chunk-minutes)'
        if span > JOB_LIMIT_MIN:
            flag += '  (exceeds the 3 h job limit: about %d submissions)' % submissions(span)
        print('  chunk_%03d %-4s npar %d  %2d runs  est %5.0f min  %s%s'
              % (ci, grp, npar, len(rs), span, summarise_models(rs), flag))
    with open(os.path.join(sdir, 'plan.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['chunk', 'group', 'npar', 'position', 'run_name', 'model', 'config_id',
                    'seed', 'est_minutes', 'sim_start_min', 'sim_end_min'])
        w.writerows(plan_rows)
    gcd_h = total_gcd_min / 60.0
    print('%d chunks, estimated allocation %.1f GCD-hours (sum of chunk wall times; counted '
          'as GPU-hours this is an upper bound)' % (len(chunks), gcd_h))
    if 'tcn' in groups:
        tcn_h = sum(simulate([r['est'] for r in rs], n)[0] for g_, n, rs in chunks if g_ == 'tcn') / 60.0
        print('  of which TCN chunks %.1f GCD-hours (%s; TCN estimates %s)'
              % (tcn_h, 'npar %d' % npar_tcn,
                 'from --estimates' if overrides and 'G' in overrides else
                 'built-in placeholders: %.2g TFLOP/s and %.0f ms per step assumed, %d epochs'
                 % (TCN_ASSUMED_TFLOPS, 1e3 * TCN_STEP_OVERHEAD_S, TCN_PLAN_EPOCHS)))
    if stage == '1':
        print('budget: stage 1 <= %.0f GPU-hours: %s' % (BUDGET_GPU_HOURS['1'],
              'OK' if gcd_h <= BUDGET_GPU_HOURS['1'] else 'EXCEEDED'))
    else:
        print('budget: everything <= %.0f GPU-hours (add the stage-1 usage from sacct)'
              % BUDGET_GPU_HOURS['total'])
    print('submit from %s:' % args.work)
    # a configuration root other than configs (PRE_SPEC.md A7: configs_a7) is passed to stage.sbatch as CFGROOT
    cfgroot = '' if args.config_prefix == 'configs' else ',CFGROOT=%s' % args.config_prefix
    if len(chunks) and (npar_tcn == args.npar or 'tcn' not in groups or 'main' not in groups):
        n = npar_tcn if 'main' not in groups else args.npar
        print('  sbatch --array=%s --export=ALL,STAGE=%s,NPAR=%d%s scripts/lumi/stage.sbatch'
              % (array_range(0, len(chunks) - 1), stage, n, cfgroot))
    else:
        for grp, n in (('main', args.npar), ('tcn', npar_tcn)):
            ids = groups.get(grp, [])
            if ids:
                print('  sbatch --array=%s --export=ALL,STAGE=%s,NPAR=%d%s scripts/lumi/stage.sbatch'
                      '   # %s chunks' % (array_range(ids[0], ids[-1]), stage, n, cfgroot, grp))
    for grp in ('main', 'tcn'):
        ids = groups.get(grp, [])
        if ids:
            print('  %s chunks: %s' % (grp, array_range(ids[0], ids[-1])))
    return 0


if __name__ == '__main__':
    sys.exit(main())
