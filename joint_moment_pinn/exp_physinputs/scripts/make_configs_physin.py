#!/usr/bin/env python3
"""make_configs_physin.py - run configs of exp_physinputs (camargo/PRE_SPEC.md A11, dimitrov D5,
exp_physinputs/PRE_SPEC.md): the selected stage-1 configs of D, G and B of each dataset with the
hparam `extra` set to a different physics-input set.

Variants (x 3 seeds x 2 datasets = 30 runs; the controls are the existing selected runs):
  D_<cid>_xtau0_s<seed>   D with only tau0n (3 columns)        extra = tau0
  D_<cid>_xBg_s<seed>     D with only Bg (18 columns)          extra = Bg
  G_<cid>_xall_s<seed>    G with all 21 physics columns        extra = all
  G_<cid>_xtau0_s<seed>   G with tau0n                         extra = tau0
  B_<cid>_xall_s<seed>    B with all 21 columns as inputs too  extra = all

Writes <out>/<dataset>/<run_name>.json (dataset <lumi-data>, out <lumi-results>/<dataset>/<run_name>),
chunks <out>/chunks/chunk_%03d.txt with lines <lumi-configs>/<dataset>/<run_name>.json for
exp_common/lumi/stage.sbatch (CFGROOT=<lumi-configs>): Camargo G runs 1 per chunk (NPAR 1), the other
Camargo runs 9 per chunk (NPAR 3), all Dimitrov runs in one chunk (NPAR 1, as their controls); plan.csv, submit.txt.

Usage
  python3 -I -B make_configs_physin.py --out camargo_data/configs_physin --created <UTC>
      --camargo-selection camargo_data/eval_a7/stage1/selection.json --camargo-configs camargo_data/configs_a7/stage1
      --dimitrov-selection dimitrov_data/eval/stage1_blind/selection.json --dimitrov-configs dimitrov_data/configs/stage1
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import argparse, csv, json, shutil  # noqa: E402
import make_configs as MC  # noqa: E402
import models as M  # noqa: E402

VARIANTS = (('D', 'tau0'), ('D', 'Bg'), ('G', 'all'), ('G', 'tau0'), ('B', 'all'))
SEEDS = (0, 1, 2)
DATASETS = {'camargo': {'lumi_data': 'data/dataset_a7'}, 'dimitrov': {'lumi_data': 'data/dataset_final'}}


def load_arms(selection, configs_src):
    sel = MC.load_selection(selection)
    out = {}
    for m in ('D', 'G', 'B'):
        src = os.path.join(configs_src, '%s_%s_s0.json' % (m, sel[m]))
        with open(src) as f:
            cfg = json.load(f)
        if cfg.get('model') != m or cfg.get('config_id') != sel[m]:
            raise SystemExit('%s: model/config_id mismatch' % src)
        if 'extra' in cfg['hparams']:
            raise SystemExit('%s already has an extra hparam' % src)
        out[m] = (sel[m], cfg['hparams'])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--created', required=True)
    ap.add_argument('--camargo-selection', required=True)
    ap.add_argument('--camargo-configs', required=True)
    ap.add_argument('--dimitrov-selection', required=True)
    ap.add_argument('--dimitrov-configs', required=True)
    ap.add_argument('--lumi-results', default='results_physin')
    ap.add_argument('--lumi-configs', default='configs_physin')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        if not args.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % args.out)
        shutil.rmtree(args.out)
    os.makedirs(os.path.join(args.out, 'chunks'))
    arms = {'camargo': load_arms(args.camargo_selection, args.camargo_configs),
            'dimitrov': load_arms(args.dimitrov_selection, args.dimitrov_configs)}
    runs, plan = [], []
    for dsname, spec in DATASETS.items():
        os.makedirs(os.path.join(args.out, dsname))
        for m, xs in VARIANTS:
            cid, hp = arms[dsname][m]
            for seed in SEEDS:
                hp2 = dict(hp, extra=xs)
                M.resolve_hparams(m, hp2)        # validates the value
                run_name = '%s_%s_x%s_s%d' % (m, cid, xs, seed)
                cfg = MC.make_config(m, cid, hp2, seed, spec['lumi_data'], '%s/%s' % (args.lumi_results, dsname))
                cfg['run_name'] = run_name
                cfg['out'] = '%s/%s/%s' % (args.lumi_results, dsname, run_name)
                cfg['physin'] = {'dataset': dsname, 'variant': '%s+%s' % (m, xs), 'control_run': '%s_%s_s%d' % (m, cid, seed),
                                 'created': args.created, 'source': 'exp_physinputs/PRE_SPEC.md; A11 item 2; D5 item 3'}
                path = os.path.join(args.out, dsname, run_name + '.json')
                with open(path, 'w') as f:
                    json.dump(cfg, f, indent=1)
                runs.append((dsname, m, run_name))
                plan.append({'dataset': dsname, 'run_name': run_name, 'model': m, 'config_id': cid, 'extra': xs,
                             'seed': seed, 'control_run': cfg['physin']['control_run']})
    chunks = []
    cam_g = [r for r in runs if r[0] == 'camargo' and r[1] == 'G']
    cam_other = [r for r in runs if r[0] == 'camargo' and r[1] != 'G']
    dim_all = [r for r in runs if r[0] == 'dimitrov']
    for group, lst, per in (('camargo_other', cam_other, 9), ('dimitrov', dim_all, 15), ('camargo_G', cam_g, 1)):
        for a in range(0, len(lst), per):
            chunks.append((group, lst[a:a + per]))
    for i, (group, lst) in enumerate(chunks):
        with open(os.path.join(args.out, 'chunks', 'chunk_%03d.txt' % i), 'w') as f:
            for dsname, m, run_name in lst:
                f.write('%s/%s/%s.json\n' % (args.lumi_configs, dsname, run_name))
    npar = {'camargo_other': 3, 'dimitrov': 1, 'camargo_G': 1}   # Dimitrov controls ran at NPAR=1 (review 2026-11-01)
    ranges = {}
    for i, (group, lst) in enumerate(chunks):
        ranges.setdefault(group, []).append(i)
    lines = ['sbatch --array=%d-%d --export=ALL,CFGROOT=%s,NPAR=%d scripts/lumi/stage.sbatch   # %s, %d runs'
             % (idx[0], idx[-1], args.lumi_configs, npar[group], group, sum(len(chunks[i][1]) for i in idx))
             for group, idx in ranges.items()]
    with open(os.path.join(args.out, 'plan.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(plan[0].keys()))
        w.writeheader()
        w.writerows(plan)
    with open(os.path.join(args.out, 'submit.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('%d configs in %s, %d chunks' % (len(runs), args.out, len(chunks)))
    for l in lines:
        print(l)
    return 0


if __name__ == '__main__':
    sys.exit(main())
