#!/usr/bin/env python3
"""Generate exp_physinputs/results/REPORT_physinputs.md from exp_physinputs/results/eval_files/physin.json (evaluate_physin.py),
results/figures/figures.json (plots_physin.py), eval_files/sacct.txt, eval_files/unblind_time.txt, eval_files/regression_test.txt,
eval_files/code_sha256.txt, the LUMI job logs of the sacct jobs (exp_common/lumi_logs/, read as text), the run folders under runs/
(config.json, done.txt file times) and the prior-result files named in exp_common/reportcommon.py. Every number is formatted from those
files; nothing is written when the wording scan fails.
Run: python3 -I -B exp_physinputs/scripts/make_report_physin.py [--json ..] [--figs ..] [--sacct ..] [--unblind ..] [--logs ..] [--out ..] [--check TEXT]
"""
import argparse, glob, json, os, re, sys
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import reportcommon as RC  # noqa: E402
from reportcommon import f, ci, rci, table, J  # noqa: E402

EXP = os.path.normpath(os.path.join(HERE, '..'))
EV = os.path.join(EXP, 'results', 'eval_files')
LIMIT_GCD_H = 3.0   # exp_physinputs/PRE_SPEC.md "Compute" (expected 1.1, worst case 3.3 GCD-h); note 2026-11-01T23:45:46Z item 4 (cap 3 GCD-h)
TIME_LIMITS = ('`-t 00:30:00` camargo_other (9 runs, NPAR 3), `-t 00:20:00` dimitrov (15 runs, NPAR 1), `-t 00:45:00` for each camargo_G task '
               '(one G run each)')   # PRE_SPEC note 2026-11-01T23:56:42Z item 7
# Times that exist only in the session record (quoted from LOG.md, Steps 25-27 entry); every other time below is read from a file.
SUBMIT_UTC = '2026-11-02T00:05:46Z'
FETCH_UTC = '2026-11-02T00:36Z'
EVAL_EDIT_NOTE = ('one-line edit in `cost_comparison`: the entry written for a missing group gained the key `cosched_confounded=False` '
                  '(no run was missing, so the edit changed no output); recorded in LOG.md, Step 26')
EXTRA = {'none': 'no extra inputs (the default, and the control, for A, B and G)', 'tau0': 'tau0n, the physics-only moment (3 columns)',
         'Bg': 'B(q) g, the kinematic wrench-to-moment map (18 columns)',
         'all': 'tau0n and B(q) g (21 columns; the default, and the control, for D, so D-tau0 and D-Bg each drop one block from D\'s inputs)'}
VARDESC = {'D-tau0': 'D with only tau0n as extra input (B(q) g dropped)', 'D-Bg': 'D with only B(q) g as extra input (tau0n dropped)',
           'G+all': 'G (TCN) with tau0n and B(q) g appended per frame', 'G+tau0': 'G with tau0n appended per frame',
           'B+all': 'B with tau0n and B(q) g appended to the wrench network input'}
LEGEND = ('reading column: the 95 % CI of each ratio against 1, stated in words (lower / higher RMSE when the CI is below / above 1; no '
          'detectable difference when the CI includes 1); two-subject cells (Dimitrov validation, P03 and P08) print the two per-subject values '
          'with their subject ids and are not read')
DATASET_TITLE = {'camargo': 'Camargo 2021 (controls = A7 selected runs)', 'dimitrov': 'Dimitrov 2023 (controls = Step-24 selected runs)'}
CONTROL_DIRS = {'camargo': 'camargo_data/lumi_results_a7/', 'dimitrov': 'dimitrov_data/lumi_results/'}
JOB_ROLES = {0: 'Camargo D and B variants (chunk 0, 9 runs, NPAR 3)', 1: 'Dimitrov variants (chunk 1, 15 runs, NPAR 1)'}
JOB_ROLE_G = 'Camargo G variants (chunks 2-7, one run each, NPAR 1)'


def rel(p):
    """Path relative to the project; a path outside it (e.g. when run from a mirror) keeps the part after the project folder name."""
    if not p:
        return 'n/a'
    r = os.path.relpath(p, RC.PROJECT)
    if r.startswith('..'):
        tail = p.split(os.sep + 'pinn_feasibility' + os.sep, 1)
        return tail[1] if len(tail) == 2 else p
    return r


def mtime_utc(p):
    try:
        return datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except OSError:
        return None


def cell_s(r, subjects=None, n=3, key=None):
    """RC.cell, with the subject ids printed next to the two per-subject values when the split has two subjects."""
    if not r or not isinstance(r, dict):
        return 'n/a'
    key = key or ('ratio' if 'ratio' in r else 'rmse' if 'rmse' in r else None)
    if key is None or key not in r:
        return r.get('note', 'n/a') if isinstance(r.get('note'), str) else 'n/a'
    if r.get('ci_read', True) is False:
        ps = RC.per_subject_values(r, key)
        if ps and subjects and len(subjects) == len(ps):
            return f"{f(r[key], n)} ({', '.join(f'{s} {f(v, n)}' for s, v in zip(subjects, ps))}; no CI read)"
    return RC.cell(r, n, key)


def ratio_row(key, r, subjects=None):
    if not r or 'ratio' not in r:
        return [key, (r or {}).get('note', 'not available'), 'n/a']
    return [key, cell_s(r, subjects), (r.get('reading') or '') if r.get('ci_read', True) else 'not read (two subjects; per-subject values printed)']


def regression_quote(text):
    lines = text.strip().split('\n')
    head = [ln for ln in lines[:12] if ln.strip()]
    sections = [ln for ln in lines if ln.startswith('[')]
    n_true = sum(1 for ln in lines if 'bitwise identical: True' in ln)
    n_false = sum(1 for ln in lines if 'bitwise identical: False' in ln and 'expected False' not in ln)
    n_ident = sum(1 for ln in lines if ln.strip().endswith('identical') or 'identical (2 epochs)' in ln)
    widths = [ln.strip() for ln in lines if 'input width' in ln and not ln.startswith('[')]
    return head, sections, n_true, n_false, n_ident, widths, lines[-1].strip() if lines else ''


def epoch_one_counts(D, variants, controls):
    """Runs whose validation RMSE was lowest after the first epoch, from the cost block (metrics.json best_epoch)."""
    cost = D.get('cost') or {}
    out = {}
    for label, groups in (('variant', variants), ('control', controls)):
        n, N, parts, stopped = 0, 0, [], set()
        for g in groups:
            runs = (cost.get(g) or {}).get('runs') or []
            k = sum(1 for r in runs if r.get('best_epoch') == 1)
            N += len(runs); n += k
            if k:
                parts.append(f'{g} {k}/{len(runs)}')
                stopped |= {r.get('epochs_run') for r in runs if r.get('best_epoch') == 1}
        out[label] = (n, N, parts, sorted(x for x in stopped if x is not None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=os.path.join(EV, 'physin.json'))
    ap.add_argument('--figs', default=os.path.join(EXP, 'results', 'figures', 'figures.json'))
    ap.add_argument('--sacct', default=os.path.join(EV, 'sacct.txt'))
    ap.add_argument('--unblind', default=os.path.join(EV, 'unblind_time.txt'))
    ap.add_argument('--prespec', default=os.path.join(EXP, 'PRE_SPEC.md'))
    ap.add_argument('--logs', default=os.path.join(RC.PROJECT, 'exp_common', 'lumi_logs'), help='directory of the LUMI job logs (exp_stage_<jobid>_<task>.out)')
    ap.add_argument('--out', default=os.path.join(EXP, 'results', 'REPORT_physinputs.md'))
    ap.add_argument('--check', default='not yet done at the time this file was generated')
    a = ap.parse_args()

    R = J(a.json)
    figs = J(a.figs)['figures'] if os.path.exists(a.figs) else {}
    ga7, gdim = J(RC.A7_GATES), J(RC.DIM_GATES)
    jobs = RC.sacct(a.sacct) if os.path.exists(a.sacct) else {}
    stamp = RC.read_stamp(a.unblind)
    t_unblind = RC.stamp_time(stamp) if stamp else None
    t_prespec, events = RC.prespec_events(a.prespec)
    reg = R.get('regression_test') or {}
    reg_text = reg.get('text') or (open(reg['path']).read() if reg.get('path') and os.path.exists(reg['path']) else '')
    rhead, rsec, n_true, n_false, n_ident, widths, rlast = regression_quote(reg_text) if reg_text else ([], [], 0, 0, 0, [], '')
    t_reg = rhead[0].split(', ')[-1] if rhead else None
    H = R['hypotheses']
    TEST = ['test_secondary', 'test_primary']
    DS = R['datasets']
    log_paths = sorted(p for jid in jobs for p in glob.glob(os.path.join(a.logs, f'exp_stage_{jid}_*.out')))
    comp = RC.job_log_completion(log_paths) if log_paths else None
    first_start = min(RC.to_utc(j['start']) for j in jobs.values()) if jobs else None
    last_end = max(RC.to_utc(j['end']) for j in jobs.values()) if jobs else None
    pre_notes = [(t, h) for t, h in events if first_start and t < first_start]
    post_notes = [(t, h) for t, h in events if not first_start or t >= first_start]
    review_ids = sorted({m for _, h in post_notes for m in re.findall(r'wf_[0-9a-f]+-[0-9a-f]+', h)})
    runs_dir = os.path.join(EXP, 'runs')
    run_dirs = sorted(glob.glob(os.path.join(runs_dir, '*', '*', 'config.json')))
    cfg_created = sorted({(J(p).get('physin') or {}).get('created') for p in run_dirs} - {None})
    done_times = sorted(mtime_utc(p) for p in glob.glob(os.path.join(runs_dir, '*', '*', 'done.txt')))
    files_per_run = sorted({len(os.listdir(os.path.dirname(p))) for p in run_dirs})
    run_files = ', '.join(sorted(os.listdir(os.path.dirname(run_dirs[0])))) if run_dirs else 'n/a'
    t_sacct = mtime_utc(a.sacct)
    t_eval_edit = mtime_utc(os.path.join(EXP, 'scripts', 'evaluate_physin.py'))
    t_hash = mtime_utc(os.path.join(EV, 'code_sha256.txt'))
    n_subj = {ds: (D['per_split'].get('test_primary') or {}).get('n_subjects') for ds, D in DS.items()}
    val_subj = {ds: (D['per_split'].get('val') or {}).get('subjects') or [] for ds, D in DS.items()}
    cav_lines = RC.dim_caveat_lines(gdim, (DS.get('dimitrov') or {}).get('caveat') or R.get('dimitrov_caveat'), n_subjects=n_subj.get('dimitrov'))

    L = []
    w = L.append
    w('# Physics as inputs rather than as a loss: Camargo 2021 and Dimitrov 2023 (Step 26)\n')
    w(f'Generated {RC.now_utc()} by `exp_physinputs/scripts/make_report_physin.py` from `{os.path.relpath(a.json, RC.PROJECT)}`, '
      f'`{os.path.relpath(a.figs, RC.PROJECT)}`, `{os.path.relpath(a.sacct, RC.PROJECT)}`, `{os.path.relpath(a.unblind, RC.PROJECT)}`, the regression-test '
      f'file, `eval_files/code_sha256.txt`, the LUMI job logs in `{os.path.relpath(a.logs, RC.PROJECT)}/`, the run folders under `exp_physinputs/runs/` '
      '(config.json, file times) and the prior-result files named in `exp_common/reportcommon.py`; every result number below is formatted from those files. '
      'Protocol constants (compute and time limits, job roles, note items) are quoted from `exp_physinputs/PRE_SPEC.md`; the sbatch submission and fetch '
      'times exist only in the session record and are quoted from LOG.md.\n')

    # 1 status
    w('## 1. Status, blinding and what the author knew\n')
    w(f"Data: Camargo 2021 ({n_subj.get('camargo')} healthy adults) and Dimitrov 2023 ({n_subj.get('dimitrov')} healthy adults); targets are the right-leg hip, "
      "knee and ankle moments in N m/kg.\n")
    w(RC.EXPLORATORY + ' The H1 cell (Dimitrov stairs) is the condition that triggered the experiment (D/G on that split was already known), so H1 is not a '
      'confirmatory test either.\n')
    w(f"Post-unblinding status: the test splits of the variant runs were first read by the final evaluation, started {t_unblind or 'no stamp file found'} "
      f"(`eval_files/unblind_time.txt`{': ' + stamp if stamp else ''}); physin.json carries this start time as `created` ({R.get('created')}) and was written "
      f"{f(R.get('seconds'), 1)} s later (`seconds`; `eval_files/evaluate.log`). Each fetched run's metrics.json also holds that run's test-split RMSEs, written on "
      "LUMI; the training logs print no test value (they state that the test metrics are in metrics.json and not printed), and by the author's account those "
      f"files were not opened before the stamp (no transcript search was made). {RC.A7_UNBLIND}; the Dimitrov Step-24 test splits were unblinded at "
      f"{RC.dimitrov_unblind()}.\n")
    w(f"Protocol: `exp_physinputs/PRE_SPEC.md` was written {t_prespec}; its notes {', '.join(t for t, _ in pre_notes) or 'none'} were added before the first "
      f"LUMI task of this experiment started ({first_start or 'n/a'}). The note {', '.join(t for t, _ in post_notes) or 'none'} was added after all runs had "
      f"finished ({last_end or 'n/a'}) and been fetched, and before any test split of this experiment was read; it records the Opus review of the evaluation, "
      f"plotting and report code ({', '.join(review_ids) or 'id in the note heading'}) and the evaluation-side changes made before the first read (run-completeness "
      "guard against plan.csv, NPAR of the A7 controls filled from the A7 execution record with the NPAR-3 train-time ratios marked approximate, H1 labelled "
      "exploratory, the Dimitrov caveat in every section and figure, legend and gloss wording), and states that H1, H2, the secondary ratios, the variants, "
      "the controls, the bootstrap and the CI reading rule were not changed (that note, item 3).\n")
    w(f"{RC.freeze_sentence('exp_physinputs')} `exp_physinputs/scripts/evaluate_physin.py` was last modified at {t_eval_edit or 'n/a'} (file time), after the "
      f"{post_notes[0][0] if post_notes else 'last'} note and before the hash and the stamp: {EVAL_EDIT_NOTE}. {RC.POST_UNBLIND_RULE} Independent check of "
      f"this report: {a.check}.\n")
    w('Participants and splits:\n')
    if 'camargo' in DS:
        w('- ' + RC.participants_sentence('Camargo 2021 (dataset_a7)', n_subj['camargo'], val_subj['camargo'], 'treadmill and level-ground trials',
                                          'ramp trials (test_primary) and stair trials (test_secondary)') +
          ' The controls are the A7 selected runs (seeds 0-2); the validation split is the treadmill and level-ground trials of the four validation subjects.')
    if 'dimitrov' in DS:
        w('- ' + RC.participants_sentence('Dimitrov 2023 (dataset_final)', n_subj['dimitrov'], val_subj['dimitrov'], 'level-ground trials',
                                          'ramp trials (test_primary) and stair trials (test_secondary)') +
          ' The controls are the Step-24 selected runs (seeds 0-2); the validation split is the level-ground trials (walk, sidestep, sit-stand-walk, '
          'stand-to-walk) of the two validation subjects.')
    w('')
    w('What the author knew before this experiment (unblinded A7 and Step-24 results from the gate files; resample counts as printed):\n')
    for ln in RC.known_lines(ga7, gdim, d_vs_g=True):
        w(ln)
    w('')
    for s in cav_lines:
        w(f'> {s}\n')
    w('D (an MLP that receives the physics features tau0n and B(q) g as inputs) already had a lower RMSE than G on the stairs of both datasets and a higher '
      'RMSE on the Camargo ramps when this experiment was planned. The questions are whether appending those features to the TCN (G) and to B lowers their '
      'RMSE, and how D\'s RMSE changes when one feature block is dropped from its inputs.\n')

    # 2 answers
    w('## 2. Hypotheses and answers\n')
    if 'dimitrov' in DS:
        for s in cav_lines:
            w(f'> {s}\n')
    w(f"H1 (primary, one cell, exploratory): G+all / G on the Dimitrov stairs. H1 is \"supported\" only when the G+all / G CI upper bound is below 1 on the stairs "
      f"of both datasets; every other cell is read by the CI rule. {LEGEND}.\n")
    rows, supported = [], []
    for ds in DS:
        for sp in TEST:
            r = (((R.get('primary') or {}).get(ds) or {}).get(sp) or {}).get('G+all/G') or DS[ds]['per_split'].get(sp, {}).get('hypotheses', {}).get('H1', {}).get('G+all/G')
            rows.append([ds, RC.SPLIT[sp], 'PRIMARY' if (ds == 'dimitrov' and sp == 'test_secondary') else 'descriptive'] + ratio_row('G+all/G', r)[1:])
            if sp == 'test_secondary':
                supported.append(None if not (r and 'ratio' in r and r.get('ci95')) else bool(r['ci95'][1] < 1.0))
    w(table(['dataset', 'split', 'role', 'G+all / G [95 % CI]', 'reading'], rows))
    if len(supported) != 2 or any(x is None for x in supported):
        h1 = 'not available (the G+all / G stairs ratio is missing for at least one dataset)'
    elif all(supported):
        h1 = 'supported (G+all / G CI upper bound below 1 on the stairs of both datasets)'
    else:
        h1 = 'not supported (the CI upper bound is not below 1 on the stairs of both datasets)'
    w(f"H1 decision (exploratory; the cell was chosen after the unblinded D/G stairs result): {h1}.\n")
    w('H2 (descriptive): does dropping one feature block change D\'s RMSE? D-tau0 / D and D-Bg / D (D-tau0 drops B(q) g, D-Bg drops tau0n; a ratio above 1 '
      'means a higher RMSE without the dropped block; each cell is read by the CI rule):\n')
    rows = []
    for ds in DS:
        for sp in R['splits']:
            hy = DS[ds]['per_split'].get(sp, {}).get('hypotheses', {}).get('H2', {})
            for key in H['H2']:
                rows.append([ds, RC.SPLIT[sp]] + ratio_row(key, hy.get(key), val_subj[ds] if sp == 'val' else None))
    w(table(['dataset', 'split', 'ratio', 'value [95 % CI]', 'reading'], rows))
    w('Secondary ratios (descriptive): G+tau0 / G and B+all / B:\n')
    rows = []
    for ds in DS:
        for sp in R['splits']:
            hy = DS[ds]['per_split'].get(sp, {}).get('hypotheses', {}).get('secondary', {})
            for key in H['secondary']:
                rows.append([ds, RC.SPLIT[sp]] + ratio_row(key, hy.get(key), val_subj[ds] if sp == 'val' else None))
    w(table(['dataset', 'split', 'ratio', 'value [95 % CI]', 'reading'], rows))
    w('Any-variant headline (per dataset; a variant counts when its CI against G is below 1 on both the stairs and the ramps):\n')
    for ds, D in DS.items():
        hl = D.get('headline') or {}
        w(f"- {ds}: {hl.get('statement', 'n/a')}.")
        pv = hl.get('per_variant') or {}
        if pv:
            w('')
            w(table(['variant', 'lower than G on stairs', 'lower than G on ramps', 'both'],
                    [[v, f(h.get('lower_than_G_on_stairs')), f(h.get('lower_than_G_on_ramps')), f(h.get('lower_than_G_on_both_test_splits'))] for v, h in sorted(pv.items())]))
    w('')
    dim_ps = (DS.get('dimitrov') or {}).get('per_split') or {}
    dt_st = (dim_ps.get('test_secondary') or {}).get('ratios', {}).get('D-tau0/D')
    dt_rp = (dim_ps.get('test_primary') or {}).get('ratios', {}).get('D-tau0/D')
    w(f"For reference, D itself, the control that receives both feature blocks, already had a lower RMSE than G on the stairs of both datasets and a higher RMSE "
      f"on the Camargo ramps (A7 and Step-24 gate files, 1000 resamples: A7 D/G stairs {RC.other_ratio(ga7, 'D', 'test_secondary')}, ramps "
      f"{RC.other_ratio(ga7, 'D', 'test_primary')}; Dimitrov D/G stairs {RC.other_ratio(gdim, 'D', 'test_secondary')}, ramps {RC.other_ratio(gdim, 'D', 'test_primary')}). "
      f"D-tau0, the Dimitrov variant that meets the headline, had a higher stair RMSE than D (D-tau0 / D {cell_s(dt_st)}; {(dt_st or {}).get('reading', 'n/a')}); "
      f"on the ramps D-tau0 / D was {cell_s(dt_rp)} ({(dt_rp or {}).get('reading', 'n/a')}). Dimitrov 2023 is underpowered by the Step-24 kill criterion (block above).\n")
    w(f"Multiplicity: one primary cell (H1 on the Dimitrov stairs), itself exploratory. The other H1 cells, H2, the secondary ratios, the variant-against-reference "
      f"ratios and the headline are descriptive and not adjusted ({len(R.get('variants') or [])} variants x 2 test splits x {len(DS)} dataset{'s' if len(DS) != 1 else ''}).\n")

    # 3 design
    w('## 3. Variants, controls and plan\n')
    w('Extra inputs appended to the standardised 48-column feature vector (the physics layer\'s own quantities, computed from the inputs; '
      'no measured force): ' + '; '.join(f'`{k}` = {v}' for k, v in EXTRA.items()) + '.\n')
    w(table(['variant', 'base arm', 'description'], [[v, R['base_of'][v], VARDESC.get(v, '')] for v in R['variants']]))
    g = R.get('guard') or {}
    mv = [m for m in (g.get('missing') or []) if '/control:' not in m]
    mc = [m for m in (g.get('missing') or []) if '/control:' in m]
    w(f"Plan `{rel(g.get('plan')) if g.get('plan') else 'plan.csv'}`: {g.get('n_planned_variants')} variant runs "
      f"({len(R['variants'])} variants x 3 seeds x {len(DS)} dataset{'s' if len(DS) != 1 else ''}) against the existing selected "
      f"control runs of A, A@B, B, D and G (3 seeds each; the A7 runs on Camargo, the Step-24 runs on Dimitrov; no control was retrained), of which the guard checks the "
      f"{g.get('n_controls')} D, G and B control runs named in plan.csv ({', '.join(f'{k} {v}' for k, v in (g.get('n_controls_by_dataset') or {}).items()) or 'per-dataset count not recorded'}); "
      f"missing variant runs {len(mv)}, missing control runs {len(mc)}"
      f"{' (' + ', '.join(g['missing']) + ')' if g.get('missing') else ''}; allowed missing {len(g.get('allow_missing') or [])}. The evaluator refuses "
      "to write test-split numbers unless every planned run is present or named as missing.\n")
    for ds, D in DS.items():
        w(f"{ds}: controls {', '.join(f'{k} = {v['model']} {v['config_id']}' for k, v in D['arms'].items())}; bases found "
          f"{', '.join(f'{k} seeds {v}' for k, v in sorted(D['bases_found'].items()))}; variants found "
          f"{', '.join(f'{k} seeds {v}' for k, v in sorted(D['variants_found'].items())) or 'none'}; missing variants {', '.join(D.get('missing_variants') or []) or 'none'}"
          f"{'; skipped ' + str(D['skipped']) if D.get('skipped') else ''}.\n")
        plan = D.get('plan') or []
        if plan:
            w(table(['run', 'model', 'configuration', 'extra', 'seed', 'control run'], [[p['run_name'], p['model'], p['config_id'], p['extra'], p['seed'], p['control_run']] for p in plan]))
    w('')

    # 4 execution record
    w('## 4. Protocol and execution record\n')
    tl = [[t_prespec, 'exp_physinputs/PRE_SPEC.md written (A7 and Step-24 test results already unblinded)', 1]] + [[t, h, 1] for t, h in events]
    if t_reg:
        tl.append([t_reg, 'extra-hparam regression test of the shared trainers (local, CPU; `eval_files/regression_test.txt`)'])
    if cfg_created:
        tl.append([cfg_created[0], f'{len(run_dirs)} variant configurations created (`config.json` physin.created{"; several values: " + ", ".join(cfg_created) if len(cfg_created) > 1 else ""})'])
    tl.append([f'{SUBMIT_UTC} (approx.)', 'three sbatch submissions (`camargo_data/configs_physin/submit.txt`, 3 lines; time from the session record, LOG.md)'])
    for jid, j in sorted(jobs.items()):
        tl.append([RC.to_utc(j['start']), f'LUMI job {jid} starts (array task{"s" if len(j["tasks"]) != 1 else ""} {RC.task_range(j["tasks"])})'])
        tl.append([RC.to_utc(j['end']), f'LUMI job {jid} ends'])
    if done_times:
        tl.append([done_times[-1], f'last `done.txt` of the {len(done_times)} runs written on LUMI (file time preserved by the fetch)'])
    tl.append([f'{FETCH_UTC} (approx.)', f'runs fetched from LUMI to `exp_physinputs/runs/` ({len(run_dirs)} runs, {", ".join(str(x) for x in files_per_run)} files each; time from the session record, LOG.md)'])
    if t_sacct:
        tl.append([t_sacct, 'sacct accounting captured (`eval_files/sacct.txt` file time)'])
    if t_eval_edit:
        tl.append([t_eval_edit, f'`evaluate_physin.py` last modified (file time): {EVAL_EDIT_NOTE}'])
    if t_hash:
        tl.append([t_hash, 'evaluation, plotting, report, configuration and regression-test code hashed (`eval_files/code_sha256.txt`); code frozen from here', 2])
    tl.append([t_unblind or 'n/a', 'unblinding stamp (`unblind_time.txt`): first read of the variant test splits', 3])
    tl.append([f"{str(R.get('created')).replace('+00:00', 'Z')} (+{f(R.get('seconds'), 1)} s)", 'evaluation (`evaluate_physin.py`) starts (physin.json `created`) and writes physin.json `seconds` later (the evaluation reported here)', 4])
    w(table(['time (UTC)', 'event'], [r[:2] for r in sorted(tl, key=lambda r: (str(r[0]).replace('+00:00', 'Z')[:20], r[2] if len(r) > 2 else 1))]))
    if jobs:
        def role(j):
            t = min(int(x) for x in j['tasks'])
            return JOB_ROLES.get(t, JOB_ROLE_G)
        jt, tot = RC.jobs_table(jobs, {jid: role(j) for jid, j in jobs.items()})
        w('LUMI jobs (`eval_files/sacct.txt`; sacct prints EET = UTC+2, converted here; one MI250 GCD per task; roles from the submission plan in PRE_SPEC note 2026-11-01T23:56:42Z item 7):\n')
        w(jt)
        w(f"Total {tot['tasks']} tasks, {tot['gpu_s']} GPU-s = {f(tot['gcd_h'], 3)} GCD-h against the limit of {LIMIT_GCD_H} GCD-h "
          f"({'within' if tot['gcd_h'] <= LIMIT_GCD_H else 'ABOVE'} the limit; stop rule {'not triggered' if tot['gcd_h'] < LIMIT_GCD_H else 'reached'}); "
          f"states {', '.join(sorted(tot['states']))}. Energy {tot['energy_J']} J = {f(tot['kwh'], 4)} kWh from the .batch step rows. "
          f"{RC.energy_note(jobs, comp['task_hosts'] if comp else None)} Time limits: {TIME_LIMITS}.\n")
        if comp:
            planned = g.get('n_planned_variants')
            once = (f" {planned} variant runs were planned, so every run started exactly once (no retry or resume)." if planned == comp['starts'] == comp['ends'] else
                    f" Planned variant runs: {planned}.")
            hosts = ', '.join(f'{n} on {h}' for h, n in sorted(comp['task_hosts'].items()))
            w(f"Completion from the LUMI job logs ({comp['files']} files `exp_common/lumi_logs/exp_stage_<job>_<task>.out`, read as text): {comp['starts']} run starts and "
              f"{comp['ends']} run ends with return codes {dict(comp['rc'])}; task exit status lines {dict(comp['status'])} ({sum(comp['status'].values())} of "
              f"{comp['files']} tasks); lines with Traceback {comp['traceback']}, time limit {comp['timelimit']}, out of memory {comp['oom']}, NaN {comp['nan']}."
              f"{once} Array tasks per node: {hosts}.\n")
        else:
            w('No LUMI job logs found for the sacct job ids.\n')
    else:
        w('No sacct file found.\n')
    defn = (R.get('definition') or '').strip()
    if defn and not defn.endswith('.'):
        defn += '.'
    w(f"Statistics: {defn} Bootstrap {R.get('n_boot')} resamples, seed {R.get('seed')}; the control CIs are therefore recomputed and can "
      f"differ in the third decimal from the A7 and Step-24 reports (1000 resamples); point estimates are identical. {RC.CI_NOTE}\n")
    w('Code lineage: the Camargo controls were trained by the A7 code, which differs from the regression-tested snapshot only by the D3 resource_usage '
      'reporting function (the pre-run review reproduced all 42 A7 fingerprints from it); the Dimitrov controls by the snapshot code (all 42 Step-24 '
      'fingerprints reproduced); the variants by the current code. The hyperparameters entering the resume fingerprint, the configurations and the '
      'outputs of every existing configuration are unchanged; the fingerprint itself changes with the code hash.\n')
    if reg_text:
        w(f"Regression test (`{rel(reg.get('path')) if reg.get('path') else 'regression_test.txt'}`, passed = {f(reg.get('passed'))}, "
          f"final line `{rlast}`). Criterion: with no `extra` key, the new code must reproduce the snapshot's idx_*.npy and pred_*.npy files bitwise, "
          f"curve.csv identically apart from its wall-clock seconds column, and metrics.json identically after dropping the timing, resources, "
          f"fingerprint, device_name, run_name and config_id fields and the new keys extra_inputs and n_extra_cols (the PRE_SPEC note's "
          f"\"curve files bitwise\" was shorthand for this). Sections [1] and [2] cover the trained arms A, B, D and G (E, the kernel ridge arm, is not a "
          f"trainer and is not covered); section [3] checks the input widths of the five variants on local Dimitrov data. Counted from the file: "
          f"{n_true} bitwise-identical array checks true, {n_false} false, {n_ident} identical metrics/curve checks; sections: {'; '.join(rsec)}. Input widths: "
          + '; '.join(widths) + '.\n')
        w('```\n' + '\n'.join(rhead) + '\n```\n')

    # 5, 6 results per dataset
    for sec_no, (ds, D) in enumerate(DS.items(), start=5):
        w(f'## {sec_no}. {DATASET_TITLE.get(ds, ds)}\n')
        if ds == 'dimitrov':
            for s in cav_lines:
                w(f'> {s}\n')
        w(f"Dataset `{rel(D['dataset'])}` (created {D['dataset_created']}, {D.get('rate_hz')} Hz); controls from `{CONTROL_DIRS.get(ds, 'n/a')}`.\n")
        groups = sorted({gr for sp in D['per_split'].values() for gr in sp.get('rmse', {})}, key=lambda s: (s not in D['arms'], s))
        for sp in R['splits']:
            ps = D['per_split'].get(sp)
            if not ps:
                continue
            subj = ps.get('subjects') or []
            two = ps.get('n_subjects', 0) <= 2
            w(f"### {RC.SPLIT[sp]}: {ps['n_subjects']} subjects, {ps['n_frames']} frames\n")
            if two:
                w(f"Pooled RMSE (hip, knee, ankle moments, N m/kg; seed-averaged squared errors; two subjects, {' and '.join(subj)}: per-subject values instead of a CI):\n")
            else:
                w('Pooled RMSE (hip, knee, ankle moments, N m/kg; seed-averaged squared errors, subject-bootstrap 95 % CI):\n')
            w(table(['group', 'RMSE (per subject)' if two else 'RMSE [95 % CI]', 'seeds', 'per-seed RMSE', 'per-joint RMSE (hip, knee, ankle)'],
                    [[gr, cell_s(ps['rmse'].get(gr), subj if two else None), ', '.join(str(s) for s in (ps['rmse'].get(gr) or {}).get('seeds') or []),
                      ', '.join(f(v, 4) for v in (ps['rmse'].get(gr) or {}).get('per_seed_rmse') or []),
                      ', '.join(f(v, 4) for v in (ps['rmse'].get(gr) or {}).get('per_joint_rmse') or [])] for gr in groups if ps['rmse'].get(gr)]))
            if sp == 'val':
                if two:
                    w('> ' + RC.two_subject_note(subj) + ' ' + RC.EARLY_STOP_LIMIT + '\n')
                else:
                    w('> ' + RC.coarse_bootstrap_sentence(subj) + ' ' + RC.EARLY_STOP_LIMIT + '\n')
            if ps.get('ratios'):
                w(f'Ratios (paired subject bootstrap; variant against its base and against the references G and A@B; {LEGEND}):\n')
                w(table(['ratio', 'value [95 % CI]' if not two else 'value (per subject)', 'reading'], [ratio_row(k, r, subj if two else None) for k, r in ps['ratios'].items()]))
            else:
                w('No variant ratios on this split (no variant runs evaluated).\n')
            if ps.get('bad_runs'):
                w(f"Bad runs: {ps['bad_runs']}\n")
        w('### Training cost\n')
        cost = D.get('cost') or {}
        rows = []
        for gr in groups:
            c = cost.get(gr)
            if not c:
                continue
            s = c['summary']
            def m(key, n=1):
                d = s.get(key) or {}
                return f"{f(d.get('mean'), n)} ({f(d.get('min'), n)}-{f(d.get('max'), n)})" if d else 'n/a'
            rows.append([gr, len(c['runs']), m('n_params', 0), m('train_seconds'), m('best_epoch'), m('epochs_run'), ', '.join(s.get('stop_reason') or []),
                         ', '.join(s.get('npar') or []), ', '.join('A7 record' if 'A7' in str(x) else str(x) for x in (s.get('npar_source') or [])) or 'n/a',
                         s.get('n_capped'), ', '.join(sorted({f"{r.get('max_epochs')}/{r.get('patience')}" for r in c['runs']}))])
        if ds == 'dimitrov':
            w('Means (min-max) over the runs of each group from metrics.json; NPAR = runs per GCD, recorded in metrics.json for every Dimitrov run '
              '(Step-24 controls and variants):\n')
        else:
            w('Means (min-max) over the runs of each group from metrics.json; NPAR = runs per GCD. The variants record NPAR in metrics.json; the A7 '
              'controls have no resources block, so their NPAR is filled from the A7 execution record (MLP chunks NPAR 3, G chunks NPAR 1; '
              'camargo/PRE_SPEC.md "A7 execution record", jobs 23087212/23087213 and 23096021/23096022) and marked "A7 record" in the NPAR source column:\n')
        w(table(['group', 'runs', 'parameters', 'train s', 'best epoch', 'epochs run', 'stop reasons', 'NPAR', 'NPAR source', 'capped', 'max_epochs/patience'], rows))
        cc = D.get('cost_comparison') or {}
        if ds == 'dimitrov':
            w('Train-time comparison variant / base, read only at equal NPAR (every Dimitrov run at NPAR 1, one run per GCD):\n')
        else:
            w('Train-time comparison variant / base, read only at equal NPAR; a comparison against an A7 NPAR-3 base is approximate, because those chunks '
              'shared the GCD with runs of other model types (co-scheduling confound):\n')
        w(table(['ratio', 'comparable', 'train s ratio', 'parameters ratio', 'variant NPAR', 'base NPAR', 'co-scheduling confound', 'note'],
                [[k, f(v.get('comparable')), f(v.get('train_seconds_ratio'), 3), f(v.get('n_params_ratio'), 3), ', '.join(str(x) for x in (v.get('variant_npar') or [])) or 'n/a',
                  ', '.join(str(x) for x in (v.get('base_npar') or [])) or 'n/a', f(v.get('cosched_confounded')),
                  v.get('note') or 'NPAR from metrics.json for both groups'] for k, v in cc.items()]))

    # figures
    n = 5 + len(DS)
    w(f'## {n}. Figures\n')
    for k, v in figs.items():
        w(f'- `figures/{k}`: {v["caption"] if isinstance(v, dict) else v}')
    if not figs:
        w('- no figures.json found')
    if figs and 'dimitrov' in DS:
        w('')
        for s in cav_lines:
            w(f'> {s}\n')
    w('')

    # limitations
    w(f'## {n + 1}. Limitations and deviations\n')
    w(f'- {RC.EXPLORATORY}')
    w('- Three seeds per variant; the controls are the three seeds of the selected configurations (hyperparameters as selected for each control, D with its '
      '21 physics columns, B and G without extra inputs, kept for the variants).')
    for ds, D in DS.items():
        e1 = epoch_one_counts(D, R['variants'], list(D['arms']))
        nv, Nv, pv, sv = e1['variant']
        nc, Nc, pc, sc = e1['control']
        mixed = []
        for gr in list(R['variants']) + list(D['arms']):
            runs = ((D.get('cost') or {}).get(gr) or {}).get('runs') or []
            be = [r.get('best_epoch') for r in runs]
            if any(b == 1 for b in be) and not all(b == 1 for b in be):
                mixed.append(f"{gr} {', '.join(str(b) for b in be)}")
        stopped = sorted(set(sv) | set(sc))
        w(f"- {ds}: the validation RMSE was lowest after the first epoch in {nv} of {Nv} variant runs ({', '.join(pv) or 'none'}) and in {nc} of {Nc} control runs "
          f"({', '.join(pc) or 'none'}); those runs stopped at epoch {', '.join(str(x) for x in stopped) or 'n/a'} (patience)"
          + (f", so the seed-averaged errors of {len(mixed)} group{'s' if len(mixed) != 1 else ''} mix one-epoch models with models selected at later epochs "
             f"(best epochs by seed: {'; '.join(mixed)})." if mixed else '.'))
    w('- Early stopping settings differ between datasets (section tables: max_epochs/patience per group), so the number of optimiser steps is not matched '
      'across datasets.')
    w(f'- {RC.EARLY_STOP_LIMIT}' + (f" {RC.coarse_bootstrap_sentence(val_subj['camargo'])}" if len(val_subj.get('camargo') or []) > 2 else ''))
    w('- Train-time comparisons are read only when both groups have the same NPAR. The Camargo A7 controls carry no resources block, so their NPAR '
      'is taken from the A7 execution record (MLP chunks 3, G chunks 1; PRE_SPEC note 2026-11-01T23:45:46Z item 2 expected this match), not from '
      'metrics.json; the A7 NPAR-3 chunks shared the GCD with runs of other model types, so the Camargo D and B train-time ratios are approximate '
      'and marked as co-scheduling confounded; the G ratios (NPAR 1, one run per GCD) are not.')
    dev = []
    for ds, D in DS.items():
        arms = D['arms']
        if 'D' in arms:
            same = [k for k, v in arms.items() if k != 'D' and v['model'] == 'A' and v['config_id'] == arms['D']['config_id']]
            dev.append(f"on {ds} D's MLP configuration {arms['D']['config_id']} is {'the one selected for ' + ' and '.join(same) if same else 'its own'}")
    w('- Deviations and design choices: A+all was not run (A with both blocks appended is D by construction; ' + '; '.join(dev) + '); no control was retrained; '
      'the Camargo train-time ratios were computed although the note of 2026-11-01T23:45:46Z (item 3) said no Camargo train-time ratio would be read, with the '
      'A7 NPAR-3 bases marked approximate (note of 2026-11-02T01:52:02Z, item 2(b)).')
    w(f"- Dimitrov wording: {RC.kill_sentence(gdim)} Height is a hip-to-ankle proxy, and the level versus ramp/stair session confound applies to both test splits.")
    w(f'- {RC.CAVEAT_JSON_NOTE}')
    w(f'- {RC.POST_UNBLIND_RULE}')
    w(f'- Wording scan: {RC.WORDING_SOURCE} ({len(RC.WORDING_PATTERNS)} patterns); this file is written only when it passes.\n')

    # files
    w(f'## {n + 2}. Files in this folder\n')
    rows = [
        ['REPORT_physinputs.md', 'this report (generated by `exp_physinputs/scripts/make_report_physin.py`)'],
        ['eval_files/physin.json', f"evaluation (started {R.get('created')}; `evaluate_physin.py`; {R.get('n_boot')} resamples, seed {R.get('seed')})"],
        ['eval_files/evaluate.log', 'log of that evaluation (guard result, per-split counts, headlines, write time)'],
        ['eval_files/plots.log, eval_files/report.log', 'logs of the figure and report generation'],
        ['eval_files/code_sha256.txt', f"sha256 of the frozen evaluation, plotting, report, configuration and regression-test scripts (written {t_hash or 'n/a'}, with the stamp)"],
        ['eval_files/regression_test.txt', 'extra-hparam regression test of the shared trainers (before any run)'],
        ['eval_files/sacct.txt', 'LUMI accounting of the jobs (local time EET)'],
        ['eval_files/unblind_time.txt', f"unblinding stamp {t_unblind or 'missing'}"],
        ['figures/*.png, figures/figures.json', f'{len(figs)} figures (`exp_physinputs/scripts/plots_physin.py`) and their captions'],
        ['runs/camargo/<run>/, runs/dimitrov/<run>/', f'the {len(run_dirs)} variant runs fetched from LUMI ({", ".join(str(x) for x in files_per_run)} files each: {run_files})'],
        ['../' + ', ../'.join(CONTROL_DIRS[d] for d in DS if d in CONTROL_DIRS), 'the control runs (A7 selected runs; Step-24 selected runs), not copied'],
        ['../exp_common/lumi_logs/exp_stage_<job>_<task>.out', f"{len(log_paths)} LUMI job logs of the jobs in sacct.txt"]]
    extra = sorted(glob.glob(os.path.join(EXP, 'results', '*v1_before_check*')) + glob.glob(os.path.join(EXP, 'results', '*', '*v1_before_check*')) +
                   glob.glob(os.path.join(EXP, 'results', '*', '*after_check*')))
    for p in extra:
        relp = os.path.relpath(p, os.path.join(EXP, 'results'))
        rows.append([relp, 'before the independent check: copy kept unchanged' if 'v1_before_check' in relp else 'after the independent check (text/layout-only changes): hashes, figure-value diff or log'])
    w(table(['file', 'content'], rows))
    RC.write_checked(a.out, L)


if __name__ == '__main__':
    main()
