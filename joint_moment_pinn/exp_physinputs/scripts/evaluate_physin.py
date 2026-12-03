#!/usr/bin/env python3
"""evaluate_physin.py - evaluation of exp_physinputs (exp_physinputs/PRE_SPEC.md; camargo A11 item 2, dimitrov D5 item 3).

Variants (fetched to <runs>/<dataset>/, names <model>_<config>_x<extra>_s<seed>): D-tau0, D-Bg, G+all, G+tau0, B+all.
Controls (not rerun): the selected runs of A, A@B, B, D, G in camargo_data/lumi_results_a7 and dimitrov_data/lumi_results.
Per (dataset, split, group): seed-averaged squared errors frame by frame, pooled RMSE with the subject bootstrap
(exp_common/evalcommon), per-joint RMSE; paired ratios variant/base, variant/G, variant/A@B; H1 = G+all/G on stairs and
ramps, H2 = D-tau0/D and D-Bg/D; headline per dataset: whether any variant is "lower" than G on both test splits.
Training-cost fields (n_params, train_seconds, best_epoch, stop_reason) from metrics.json.  Writes <out>/physin.json.
Everything read from run directories is untrusted data (json.load, np.load(allow_pickle=False)).

Usage
  python3 -I -B evaluate_physin.py --runs exp_physinputs/runs --out exp_physinputs/results/eval_files
      [--a7 camargo_data/lumi_results_a7] [--dim-full dimitrov_data/lumi_results] [--datasets camargo,dimitrov]
      [--regression exp_physinputs/results/eval_files/regression_test.txt] [--n-boot 10000] [--seed 0]
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, csv, datetime, re, time  # noqa: E402
import numpy as np  # noqa: E402
import evalcommon as EC  # noqa: E402

VARIANT_RE = re.compile(r'^([A-Za-z]+)_(.+)_x(none|tau0|Bg|all)_s(\d+)$')
VARIANTS = {('D', 'tau0'): 'D-tau0', ('D', 'Bg'): 'D-Bg', ('G', 'all'): 'G+all', ('G', 'tau0'): 'G+tau0', ('B', 'all'): 'B+all'}
BASE_OF = {'D-tau0': 'D', 'D-Bg': 'D', 'G+all': 'G', 'G+tau0': 'G', 'B+all': 'B'}
BASES = ('A', 'A@B', 'B', 'D', 'G')
REFS = ('G', 'A@B')
H1 = [('G+all', 'G')]
H2 = [('D-tau0', 'D'), ('D-Bg', 'D')]
SECONDARY = [('G+tau0', 'G'), ('B+all', 'B')]
TEST_SPLITS = ('test_secondary', 'test_primary')
SELECTION = {'camargo': os.path.join(EC.PROJECT, 'camargo_data', 'eval_a7', 'stage1', 'selection.json'),
             'dimitrov': os.path.join(EC.PROJECT, 'dimitrov_data', 'eval', 'stage1_blind', 'selection.json')}
COST_KEYS = ('n_params', 'train_seconds', 'total_seconds', 'best_epoch', 'epochs_run', 'stop_reason', 'n_extra_cols', 'extra_inputs')
DIMITROV_CAVEAT = ('Dimitrov 2023: the Step-24 kill criterion fired (kernel ridge validation R2 below 0.8 on both the knee and the ankle, see '
                   'dimitrov/results/eval_files/gates_final.json kill_criteria), so the dataset is underpowered for this question; '
                   'its height input is a hip-to-ankle proxy and level walking and ramps were recorded in different sessions '
                   '(session confound, dimitrov/PRE_SPEC.md)')


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def arms_of(selection_path):
    sel = EC.read_json(selection_path)
    arms = {}
    for m in ('A', 'B', 'D', 'G'):
        v = sel.get(m)
        if isinstance(v, dict):
            v = v.get('config_id')
        if v:
            arms[m] = dict(model=m, config_id=str(v))
    if 'B' in arms:
        arms['A@B'] = dict(model='A', config_id=arms['B']['config_id'])
    return arms


def collect_bases(root, arms):
    runs, skipped = {}, {}
    if not root or not os.path.isdir(root):
        return runs, {'_root': f'no directory {root}'}
    lookup = {(a['model'], a['config_id']): name for name, a in arms.items()}
    for p in sorted(os.listdir(root)):
        d = os.path.join(root, p)
        if not os.path.isdir(d):
            continue
        try:
            model, cid, seed = EC.parse_run_name(p)
        except ValueError:
            continue
        if VARIANT_RE.match(p):
            skipped[p] = 'variant-style name in the control directory'
            continue
        arm = lookup.get((model, cid))
        if arm is None or arm not in BASES:
            continue
        if not EC.run_done(d):
            skipped[p] = 'unfinished'
            continue
        runs.setdefault(arm, {})[seed] = d
    return runs, skipped


def collect_variants(root, arms):
    runs, skipped = {}, {}
    if not root or not os.path.isdir(root):
        return runs, {'_root': f'no directory {root}'}
    for p in sorted(os.listdir(root)):
        d = os.path.join(root, p)
        if not os.path.isdir(d):
            continue
        m = VARIANT_RE.match(p)
        if not m:
            skipped[p] = 'name does not match <model>_<config>_x<extra>_s<seed>'
            continue
        if not EC.run_done(d):
            skipped[p] = 'unfinished (no done.txt or metrics.json)'
            continue
        model, cid, extra, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        cfg = EC.read_json(os.path.join(d, 'config.json'))
        hp = cfg.get('hparams') or {}
        if str(cfg.get('model')) != model or str(cfg.get('config_id')) != cid or int(cfg.get('seed', -1)) != seed:
            skipped[p] = f"config.json disagrees with the name (model {cfg.get('model')}, config {cfg.get('config_id')}, seed {cfg.get('seed')})"
            continue
        if str(hp.get('extra')) != extra:
            skipped[p] = f"hparams.extra {hp.get('extra')!r} != {extra!r} in the name"
            continue
        label = VARIANTS.get((model, extra))
        if label is None:
            skipped[p] = f'({model}, {extra}) is not a variant of this experiment'
            continue
        base = BASE_OF[label]
        if base not in arms or arms[base]['config_id'] != cid:
            skipped[p] = f"config {cid} is not the selected configuration of {base} ({arms.get(base, {}).get('config_id')})"
            continue
        if seed in runs.get(label, {}):
            skipped[p] = 'duplicate seed'
            continue
        runs.setdefault(label, {})[seed] = d
    return runs, skipped


def group_stats(data, sp, dirs, n_boot, seed):
    """Seed-averaged squared errors of the runs -> (sse, N, boot dict, per-joint, seeds, per-seed RMSE)."""
    acc, used, per_seed, bad = None, [], [], {}
    for s in sorted(dirs):
        try:
            pred = EC.load_pred(dirs[s], sp, data)
        except (ValueError, OSError) as e:
            bad[os.path.basename(dirs[s])] = str(e)
            continue
        e2 = data.e2_of(sp, pred)
        per_seed.append(float(np.sqrt(e2.mean())))
        used.append(int(s))
        acc = e2 if acc is None else acc + e2
    if acc is None:
        return None, bad
    acc /= float(len(used))
    sse, N = EC.subject_sse(acc, data.sp[sp]['si'], data.n_subj)
    b = EC.boot_rmse(sse, N, n_boot, seed)
    return dict(sse=sse, N=N, rmse=b['rmse'], ci95=b['ci95'], n_subjects=b['n_subjects'], n_frames=b['n_frames'],
                per_subject_rmse=b.get('per_subject_rmse'), per_joint_rmse=EC.per_joint_rmse(sse, N), seeds=used,
                n_seeds=len(used), per_seed_rmse=per_seed, runs=[os.path.basename(dirs[s]) for s in used]), bad


def ratio(st1, st2, n_boot, seed, who, ref):
    if st1 is None or st2 is None:
        return dict(note='not available (missing group)', reading='not available')
    r = EC.boot_ratio(st1['sse'], st2['sse'], st1['N'], n_boot, seed)
    r['reading'] = EC.reading(r['ratio'], r['ci95'], who, ref)
    r['seeds_1'], r['seeds_2'] = st1['seeds'], st2['seeds']
    return r


def strip(st):
    if st is None:
        return None
    return {k: v for k, v in st.items() if k not in ('sse', 'N')}


def plan_rows(plan_path, dataset):
    """Rows of the single configs_physin/plan.csv (columns dataset,run_name,model,config_id,extra,seed,control_run) for one dataset."""
    if not plan_path or not os.path.exists(plan_path):
        return []
    with open(plan_path) as fh:
        return [r for r in csv.DictReader(fh) if r.get('dataset') == dataset]


def plan_guard(plan_path, runs_root, control_roots, names, allow_missing):
    """Refuse to evaluate unless every planned variant run (<runs>/<dataset>/<run_name>) and every control run named in
    plan.csv is finished, or --allow-missing names exactly the missing set (exp_physinputs PRE_SPEC note 2026-11-01T23:56:42Z
    item 3).  Runs before any prediction is read."""
    if not plan_path or not os.path.isfile(plan_path):
        raise SystemExit(f'REFUSED (exp_physinputs PRE_SPEC note item 3): plan file {plan_path!r} not found; nothing was evaluated')
    missing, n_planned, n_controls, n_by_ds = [], 0, 0, {}
    for name in names:
        rows = plan_rows(plan_path, name)
        if not rows:
            raise SystemExit(f'REFUSED (exp_physinputs PRE_SPEC note item 3): plan {plan_path} has no rows for dataset {name}; nothing was evaluated')
        n_planned += len(rows)
        controls = sorted({r['control_run'] for r in rows if r.get('control_run')})
        n_controls += len(controls)
        n_by_ds[name] = len(controls)
        for r in rows:
            if not EC.run_done(os.path.join(runs_root, name, r['run_name'])):
                missing.append(f"{name}/{r['run_name']}")
        for c in controls:
            if not EC.run_done(os.path.join(control_roots[name], c)):
                missing.append(f'{name}/control:{c}')
    allowed = sorted({x.strip() for x in (allow_missing or '').split(',') if x.strip()})
    if missing and sorted(set(missing)) != allowed:
        raise SystemExit('REFUSED (exp_physinputs PRE_SPEC note item 3): %d of %d planned variant runs (+ %d controls) are missing or unfinished:\n  %s\n'
                         'nothing was evaluated; rerun with --allow-missing %s to evaluate anyway (the missing runs are then named in physin.json)'
                         % (len(missing), n_planned, n_controls, '\n  '.join(missing), ','.join(sorted(set(missing)))))
    if allowed and not missing:
        raise SystemExit(f'--allow-missing names {allowed} but every planned run is present; drop the flag')
    return dict(plan=os.path.abspath(plan_path) if plan_path else None, n_planned_variants=n_planned, n_controls=n_controls,
                n_controls_by_dataset=n_by_ds, missing=sorted(set(missing)), allow_missing=allowed)


A7_NPAR_SOURCE = 'camargo/PRE_SPEC.md A7 execution record (jobs 23087212/23087213, 23096021/23096022)'


def a7_npar(run_name):
    """NPAR of an A7 control run from the A7 execution record (camargo/PRE_SPEC.md "A7 execution record", LOG.md Step 21): the G chunks
    (stage-1 job 23087213, stage-2 job 23096022) ran at NPAR 1, every other chunk (jobs 23087212, 23096021) at NPAR 3."""
    return '1' if run_name.startswith('G_') else '3'


def cost_table(groups, a7_root=None):
    """Per-run training cost from metrics.json.  The A7 control runs (under a7_root) were trained before the D3 resource_usage
    function existed and carry no resources block; their NPAR is then filled from the A7 execution record (a7_npar) and the
    source is recorded per run as npar_source ('metrics.json' or A7_NPAR_SOURCE)."""
    rows = {}
    a7_real = os.path.realpath(a7_root) + os.sep if a7_root else None
    for g, dirs in groups.items():
        per_run = []
        for s in sorted(dirs):
            try:
                info = EC.run_info(dirs[s])
            except (OSError, ValueError) as e:
                info = dict(error=str(e))
            try:
                met = EC.read_json(os.path.join(dirs[s], 'metrics.json'))
                res = met.get('resources') or {}
                cfg = EC.read_json(os.path.join(dirs[s], 'config.json'))
                hp = cfg.get('hparams') or {}
            except (OSError, ValueError):
                res, hp = {}, {}
            run_name = os.path.basename(dirs[s])
            npar, npar_source = res.get('npar'), ('metrics.json' if res.get('npar') is not None else None)
            if npar is None and a7_real and os.path.realpath(dirs[s]).startswith(a7_real):
                npar, npar_source = a7_npar(run_name), A7_NPAR_SOURCE
            per_run.append(dict(run=run_name, seed=int(s), **{k: info.get(k) for k in COST_KEYS}, hparams=info.get('hparams'),
                                npar=npar, npar_source=npar_source, slurm_job_id=res.get('slurm_job_id'), host=res.get('host'),
                                peak_rss_kb=res.get('peak_rss_kb'), peak_device_memory_bytes=res.get('peak_device_memory_bytes'),
                                max_epochs=hp.get('max_epochs'), patience=hp.get('patience'), capped=(str(info.get('stop_reason')) == 'max_epochs')))
        agg = {}
        for k in ('n_params', 'train_seconds', 'total_seconds', 'best_epoch', 'epochs_run'):
            vals = [r[k] for r in per_run if EC.isfin(r.get(k))]
            agg[k] = dict(mean=float(np.mean(vals)), min=float(np.min(vals)), max=float(np.max(vals)), n=len(vals)) if vals else None
        agg['stop_reason'] = sorted({str(r.get('stop_reason')) for r in per_run})
        agg['npar'] = sorted({str(r.get('npar')) for r in per_run})
        agg['npar_source'] = sorted({str(r.get('npar_source')) for r in per_run})
        agg['n_capped'] = sum(1 for r in per_run if r.get('capped'))
        rows[g] = dict(runs=per_run, summary=agg)
    return rows


def cost_comparison(cost):
    """Training time of each variant against its base, read only when both groups have the same NPAR (runs per GPU)
    (exp_physinputs PRE_SPEC note item 3).  The A7 controls carry no resources block; their NPAR comes from the A7 execution record
    (cost_table), and the A7 NPAR-3 chunks shared the GCD with runs of other model types, so a comparison with such a base is
    marked cosched_confounded (approximate)."""
    out = {}
    for v, base in BASE_OF.items():
        cv, cb = cost.get(v), cost.get(base)
        if not cv or not cb:
            out[f'{v}/{base}'] = dict(comparable=False, cosched_confounded=False, note='missing group')
            continue
        nv = sorted({str(r.get('npar')) for r in cv['runs']})
        nb = sorted({str(r.get('npar')) for r in cb['runs']})
        ok = nv == nb and len(nv) == 1 and nv[0] not in ('None', '')
        src_v = sorted({str(r.get('npar_source')) for r in cv['runs']})
        src_b = sorted({str(r.get('npar_source')) for r in cb['runs']})
        from_record = A7_NPAR_SOURCE in src_v + src_b
        cosched = bool(ok and from_record and nv[0] == '3')
        if not ok:
            note = 'train time not compared: NPAR differs or is unknown (variant %s, base %s)' % (nv, nb)
        elif from_record:
            note = 'base NPAR from the A7 execution record, not from metrics.json' + \
                   ('; the A7 NPAR-3 chunks shared the GCD with runs of other model types (co-scheduling confound), so the ratio is approximate' if cosched else '')
        else:
            note = ''
        tv, tb = (cv['summary'].get('train_seconds') or {}).get('mean'), (cb['summary'].get('train_seconds') or {}).get('mean')
        out[f'{v}/{base}'] = dict(variant_npar=nv, base_npar=nb, variant_npar_source=src_v, base_npar_source=src_b, comparable=ok,
                                 cosched_confounded=cosched,
                                 train_seconds_ratio=(tv / tb) if (ok and EC.isfin(tv) and EC.isfin(tb) and tb > 0) else None,
                                 variant_train_seconds_mean=tv, base_train_seconds_mean=tb,
                                 n_params_ratio=((cv['summary'].get('n_params') or {}).get('mean') / (cb['summary'].get('n_params') or {}).get('mean'))
                                 if (cv['summary'].get('n_params') and cb['summary'].get('n_params')) else None,
                                 note=note)
    return out


def evaluate_dataset(name, data, bases, variants, n_boot, seed):
    groups = {**bases, **variants}
    per_split = {}
    lower_than_G = {v: {} for v in variants}
    for sp in EC.SPLITS:
        t0 = time.time()
        st, bad = {}, {}
        for g, dirs in groups.items():
            s, b = group_stats(data, sp, dirs, n_boot, seed)
            st[g] = s
            bad.update(b)
        ratios = {}
        for v in variants:
            base = BASE_OF[v]
            ratios[f'{v}/{base}'] = ratio(st.get(v), st.get(base), n_boot, seed, v, base)
            for ref in REFS:
                if ref != base:
                    ratios[f'{v}/{ref}'] = ratio(st.get(v), st.get(ref), n_boot, seed, v, ref)
            rg = ratios.get(f'{v}/G')
            lower_than_G[v][sp] = bool(rg and 'ratio' in rg and EC.isfin(rg['ci95'][1]) and rg['ci95'][1] < 1.0)
        named = {}
        for tag, pairs in (('H1', H1), ('H2', H2), ('secondary', SECONDARY)):
            named[tag] = {f'{a}/{b}': ratios.get(f'{a}/{b}', dict(note='not available', reading='not available')) for a, b in pairs}
        per_split[sp] = dict(rmse={g: strip(s) for g, s in st.items()}, ratios=ratios, hypotheses=named, bad_runs=bad,
                             n_frames=int(data.sp[sp]['n']), n_subjects=len(data.sp[sp]['subjects']), subjects=data.sp[sp]['subjects'],
                             seconds=round(time.time() - t0, 1))
        print(f'  {name} {sp}: {sum(1 for s in st.values() if s)} groups, {len(ratios)} ratios, {len(bad)} bad runs, {time.time() - t0:.1f} s', flush=True)
    headline = {}
    for v in variants:
        both = all(lower_than_G[v].get(sp, False) for sp in TEST_SPLITS)
        headline[v] = dict(lower_than_G_on_stairs=lower_than_G[v].get('test_secondary'), lower_than_G_on_ramps=lower_than_G[v].get('test_primary'),
                           lower_than_G_on_both_test_splits=both)
    any_both = sorted(v for v, h in headline.items() if h['lower_than_G_on_both_test_splits'])
    return per_split, dict(per_variant=headline, variants_lower_than_G_on_stairs_and_ramps=any_both,
                           statement=(f"variants with lower RMSE than G (95 % CI below 1) on both the stairs and the ramps: {', '.join(any_both)}"
                                      if any_both else 'no variant has lower RMSE than G (95 % CI below 1) on both the stairs and the ramps'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', required=True, help='fetched results_physin (contains camargo/ and dimitrov/)')
    ap.add_argument('--a7', default=os.path.join(EC.PROJECT, 'camargo_data', 'lumi_results_a7'))
    ap.add_argument('--dim-full', default=os.path.join(EC.PROJECT, 'dimitrov_data', 'lumi_results'))
    ap.add_argument('--regression', default=os.path.join(EC.PROJECT, 'exp_physinputs', 'results', 'eval_files', 'regression_test.txt'))
    ap.add_argument('--plan', default=os.path.join(EC.PROJECT, 'camargo_data', 'configs_physin', 'plan.csv'),
                    help='single plan.csv with a dataset column (31 lines for 30 runs)')
    ap.add_argument('--allow-missing', default='', help='comma list <dataset>/<run_name> (or <dataset>/control:<run>) allowed to be missing; must equal the missing set')
    ap.add_argument('--out', required=True)
    ap.add_argument('--datasets', default='camargo,dimitrov')
    ap.add_argument('--n-boot', type=int, default=EC.N_BOOT)
    ap.add_argument('--seed', type=int, default=EC.SEED)
    a = ap.parse_args(argv)
    t_all = time.time()
    names = [s.strip() for s in a.datasets.split(',') if s.strip()]
    guard = plan_guard(a.plan, a.runs, {'camargo': a.a7, 'dimitrov': a.dim_full}, names, a.allow_missing)
    print(f"  guard: {guard['n_planned_variants']} planned variant runs + {guard['n_controls']} controls, missing {guard['missing']}", flush=True)
    R = dict(created=now(), n_boot=a.n_boot, seed=a.seed, splits=list(EC.SPLITS), variants=list(VARIANTS.values()), base_of=BASE_OF, guard=guard,
             dimitrov_caveat=DIMITROV_CAVEAT,
             bases=list(BASES), references=list(REFS), hypotheses=dict(H1=[f'{x}/{y}' for x, y in H1], H2=[f'{x}/{y}' for x, y in H2],
                                                                      secondary=[f'{x}/{y}' for x, y in SECONDARY]),
             definition=('per group: squared errors averaged over the seeds frame by frame, pooled RMSE sqrt(sum SSE / (3 n)) over the '
                         f'usable frames of the split with a subject bootstrap 95 % CI ({a.n_boot} resamples, seed {a.seed}); ratios with the paired '
                         'subject bootstrap; reading by the CI against 1, no margin; headline: a variant is "lower than G" on a split '
                         'when the CI upper bound of variant/G is below 1; with at most two subjects no CI is read (per-subject values '
                         'instead); H1 is the only primary cell, everything else descriptive and unadjusted for multiplicity'),
             datasets={})
    if a.regression and os.path.exists(a.regression):
        with open(a.regression, errors='replace') as fh:
            txt = fh.read()
        R['regression_test'] = dict(path=os.path.abspath(a.regression), text=txt[:20000],
                                    passed=bool(re.search(r'^(RESULT|PASS)\b.*PASS|\bPASS\b', txt, flags=re.M)) and 'FAIL' not in txt)
    else:
        R['regression_test'] = dict(path=a.regression, note='file not found')
    for name in names:
        ds = EC.DATASETS[name]
        print(f'== {name}: loading {ds["dir"]}', flush=True)
        data = EC.Data(ds['dir'], prefix=ds['subject_prefix'])
        arms = arms_of(SELECTION[name])
        bases, sk1 = collect_bases(a.a7 if name == 'camargo' else a.dim_full, arms)
        variants, sk2 = collect_variants(os.path.join(a.runs, name), arms)
        print(f'  arms {arms}\n  bases: {{{", ".join(f"{g}: {sorted(d)}" for g, d in bases.items())}}}\n'
              f'  variants: {{{", ".join(f"{g}: {sorted(d)}" for g, d in variants.items())}}}\n  skipped: {len(sk1) + len(sk2)}', flush=True)
        per_split, headline = evaluate_dataset(name, data, bases, variants, a.n_boot, a.seed)
        entry = dict(dataset=ds['dir'], dataset_created=data.meta.get('created'), name=ds['name'], rate_hz=ds['rate_hz'], arms=arms,
                     bases_found={g: sorted(d) for g, d in bases.items()}, variants_found={g: sorted(d) for g, d in variants.items()},
                     missing_variants=sorted(set(VARIANTS.values()) - set(variants)), skipped={**sk1, **sk2},
                     per_split=per_split, headline=headline, cost={**cost_table(bases, a7_root=(a.a7 if name == 'camargo' else None)), **cost_table(variants)})
        entry['cost_comparison'] = cost_comparison(entry['cost'])
        entry['plan'] = plan_rows(a.plan, name)
        entry['missing_planned_runs'] = [m for m in guard['missing'] if m.startswith(name + '/')]
        if name == 'dimitrov':
            entry['caveat'] = DIMITROV_CAVEAT
        EC.annotate_two_subject(entry['per_split'])
        R['datasets'][name] = entry
        print(f"  headline: {headline['statement']}", flush=True)
    R['primary'] = {name: {sp: R['datasets'][name]['per_split'][sp]['hypotheses']['H1'] for sp in TEST_SPLITS} for name in R['datasets']}
    R['seconds'] = round(time.time() - t_all, 1)
    os.makedirs(a.out, exist_ok=True)
    EC.write_json(os.path.join(a.out, 'physin.json'), R)
    print('written', os.path.join(a.out, 'physin.json'), f'in {R["seconds"]} s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
