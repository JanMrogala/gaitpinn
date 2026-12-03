#!/usr/bin/env python3
"""Generate exp_transfer/results/REPORT_transfer.md from exp_transfer/results/eval_files/transfer.json (evaluate_transfer.py),
results/figures/figures.json (plots_transfer.py), eval_files/sacct.txt, eval_files/unblind_time.txt, the LUMI job log (read as text)
and the prior-result files named in exp_common/reportcommon.py. Every number is formatted from those files; nothing is written when
the wording scan fails.
Run: python3 -I -B exp_transfer/scripts/make_report_transfer.py [--json ..] [--figs ..] [--sacct ..] [--unblind ..] [--out ..] [--check TEXT]
"""
import argparse, glob, os, re, sys
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import reportcommon as RC  # noqa: E402
import evalcommon as EC  # noqa: E402
from reportcommon import f, ci, cell, rci, table, J, read_code  # noqa: E402

EXP = os.path.normpath(os.path.join(HERE, '..'))
EV = os.path.join(EXP, 'results', 'eval_files')
LIMIT_GPU_H = 1.0   # exp_transfer/PRE_SPEC.md "Compute": one small-g job, limit 1 GPU-hour
DIRNAME = {'C2D': 'C2D: Camargo-trained models on the Dimitrov 2023 target', 'D2C': 'D2C: Dimitrov-trained models on the Camargo 2021 target'}
TREAT = {'T1': 'T1 = source standardisation (the model\'s own training mean/std)', 'T2': 'T2 = target standardisation (the target dataset\'s mean/std; primary)'}
LEGEND = ('reading column: the 95 % CI of each ratio against 1, stated in words (lower / higher RMSE when the CI is below / above 1; no detectable '
          'difference when the CI includes 1); "not read (transfer failed for X)" = arm X failed the validation gate and the cell is listed but not '
          'read; "not read (not evaluated for X)" = arm X has no usable validation pass; two-subject cells print the two per-subject values and are '
          'not read; the letters are the confounds of section 3 that apply to the statistic')
POS_WORDS = {'below': '95 % CI below 1', 'above': '95 % CI above 1', 'covers': '95 % CI includes 1'}
N_DIM_SUBJECTS = 10
NEVER_SEEN_GLOSS = ('"never seen" here means never trained on: the same-lab runs used these subjects\' validation frames for early stopping and '
                    'configuration selection, so these frames were seen by no run but the subjects were not unknown to the same-lab runs')
SESSION_OLD = 'the Dimitrov level/ramp session confound (dimitrov/PRE_SPEC.md) applies to its inputs and targets'
SESSION_NEW = ('the Dimitrov session confound applies to its inputs and targets: level-ground trials (training) and ramp and stair trials (both '
               'test splits) come from different sessions (dimitrov/PRE_SPEC.md)')
HASH_NOTE = ('the info.json `code_hash` is the hash of the shared training code that loaded the models (camargo/scripts data_loading.py, '
             'models.py, train.py, which gained the optional `extra` hyperparameter for exp_physinputs); predict_transfer.py is not covered '
             'by it (its local copy is in the code freeze of section 1); the source models were trained by the A7 code (Camargo) and the '
             'Step-24 snapshot code (Dimitrov); at extra = none the current code reproduces the snapshot\'s predictions bitwise for A, B, D '
             'and G in the regression test (`exp_physinputs/results/eval_files/regression_test.txt`, {regression})')


def rel(p):
    """Path relative to the project; a path outside it (e.g. when run from a mirror) keeps the part after the project folder name."""
    if not p:
        return 'n/a'
    r = os.path.relpath(p, RC.PROJECT)
    if r.startswith('..'):
        tail = p.split(os.sep + 'pinn_feasibility' + os.sep, 1)
        return tail[1] if len(tail) == 2 else p
    return r


def andlist(items):
    items = [str(x) for x in items]
    return ', '.join(items[:-1]) + ' and ' + items[-1] if len(items) > 1 else (items[0] if items else 'none')


def utc(ts):
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def norm_t(t):
    return str(t).replace('+00:00', 'Z')


def conf(r):
    ids = (r or {}).get('confound_ids') or []
    return ', '.join(f'({i})' for i in ids) if ids else ''


def gated(r):
    g = (r or {}).get('gate')
    return g not in (None, 'read')


def reading_of(r):
    """Reading column of a statistic: the gate first (a failed gate replaces the reading), then the two-subject rule, then the CI reading."""
    if gated(r):
        g = str(r.get('gate'))
        return 'not read (' + (g[:-len('; not read')] if g.endswith('; not read') else g) + ')'
    if not r.get('ci_read', True):
        return 'not read (two subjects)'
    return r.get('reading') or ''


def r2_reading(r):
    """Descriptive reading of a stored R2 CI against 0 (render-time wording of the stored interval; the gate uses the point estimate)."""
    if not r or 'r2' not in r:
        return 'n/a'
    if not r.get('ci_read', True):
        return 'not read (two subjects)'
    lo, hi = r.get('ci95') or (None, None)
    if lo is None or hi is None:
        return 'n/a'
    if lo > 0:
        return 'lower RMSE than the trivial constant (R2 95 % CI above 0)'
    if hi < 0:
        return 'higher RMSE than the trivial constant (R2 95 % CI below 0)'
    return 'no detectable difference from the trivial constant (R2 95 % CI includes 0)'


def stat_row(key, r, extra=None):
    if not r or not isinstance(r, dict):
        return [key, 'n/a', 'n/a', '']
    if 'ratio' not in r and 'rmse' not in r and 'r2' not in r:
        return [key, r.get('note', 'not available'), reading_of(r) or 'n/a', conf(r)]
    return [key, cell(r), reading_of(r), conf(r)]


def readable(r):
    return bool(r) and 'ratio' in r and r.get('ci_read', True) and (r.get('gate') in (None, 'read'))


def agree(a, b, na='C2D', nb='D2C'):
    pa = EC.ci_position(a['ci95']) if readable(a) else None
    pb = EC.ci_position(b['ci95']) if readable(b) else None
    if pa is None or pb is None:
        return None, 'one or both directions have no read value, so no general sentence is written'
    if pa == pb:
        return pa, {'below': 'both directions read lower RMSE', 'above': 'both directions read higher RMSE',
                    'covers': 'both directions read no detectable difference'}[pa] + f' ({POS_WORDS[pa]} in both)'
    return None, f'the directions disagree ({na}: {POS_WORDS[pa]}; {nb}: {POS_WORDS[pb]}), so no general sentence is written'


def near_one_bounds(r):
    """CI bounds that round to 1.000 at 3 decimals while differing from 1 (the CI note case)."""
    out = []
    for name, b in zip(('lower', 'upper'), (r or {}).get('ci95') or []):
        if b is not None and b != 1 and round(b, 3) == 1.0:
            out.append((name, b))
    return out


def pos_words_gate(g, key):
    d = g.get(key) or (g.get('secondary') or {}).get(key) or {}
    return POS_WORDS.get(EC.ci_position(d.get('ci95')), 'n/a') if d.get('ci95') else 'n/a'


def log_val_lines(paths):
    """Count of 'val: ... pooled RMSE' lines in the job log(s) (the validation values the log exposed)."""
    n = 0
    for p in paths:
        for ln in open(p, errors='replace'):
            if re.search(r'\] val: .* pooled RMSE ', ln):
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=os.path.join(EV, 'transfer.json'))
    ap.add_argument('--figs', default=os.path.join(EXP, 'results', 'figures', 'figures.json'))
    ap.add_argument('--sacct', default=os.path.join(EV, 'sacct.txt'))
    ap.add_argument('--unblind', default=os.path.join(EV, 'unblind_time.txt'))
    ap.add_argument('--prespec', default=os.path.join(EXP, 'PRE_SPEC.md'))
    ap.add_argument('--runs', default=os.path.join(EXP, 'runs'))
    ap.add_argument('--out', default=os.path.join(EXP, 'results', 'REPORT_transfer.md'))
    ap.add_argument('--check', default='not yet done at the time this file was generated')
    a = ap.parse_args()

    R = J(a.json)
    figs = J(a.figs)['figures'] if os.path.exists(a.figs) else {}
    ga7, gdim = J(RC.A7_GATES), J(RC.DIM_GATES)
    jobs = RC.sacct(a.sacct) if os.path.exists(a.sacct) else {}
    stamp = RC.read_stamp(a.unblind)
    t_unblind = RC.stamp_time(stamp) if stamp else None
    t_prespec, events = RC.prespec_events(a.prespec)
    VE = R.get('validation_exposure') or {}
    CF = R.get('confounds') or {}
    PR = R.get('primary') or {}
    dirs = R['directions']
    al = R.get('alignment') or {}
    dim_text = (CF.get('dim') or {}).get('text')
    t_created = norm_t(R.get('created'))
    secs = R.get('seconds')
    hash_file = os.path.join(EV, 'code_sha256.txt')
    t_hash = utc(os.path.getmtime(hash_file)) if os.path.exists(hash_file) else None
    regression = 'RESULT: ' + (re.search(r'^RESULT: (\w+)', open(RC.REGRESSION).read(), flags=re.M).group(1) if os.path.exists(RC.REGRESSION) else 'file missing')
    job_start = min((RC.to_utc(j['start']) for j in jobs.values()), default=None)
    job_end = max((RC.to_utc(j['end']) for j in jobs.values()), default=None)
    pre_notes = [(t, h) for t, h in events if job_start is None or t < job_start]
    post_notes = [(t, h) for t, h in events if job_start is not None and t >= job_start]
    log_paths = sorted(p for jid in jobs for p in glob.glob(os.path.join(RC.PROJECT, 'exp_common', 'lumi_logs', f'exp_transfer_{jid}*.out')))
    comp = RC.job_log_completion(log_paths) if log_paths else None
    n_val_lines = log_val_lines(log_paths) if log_paths else 0
    run_files = sorted(glob.glob(os.path.join(a.runs, '*', '*', '*', '*')))
    fetch_ct = [os.stat(p).st_ctime for p in run_files]
    fetch_range = f'{utc(min(fetch_ct))} to {utc(max(fetch_ct))}' if fetch_ct else 'n/a'
    log_ct = utc(max(os.stat(p).st_ctime for p in log_paths)) if log_paths else None
    val_subj = {d: list(((D.get('per_split') or {}).get('val') or {}).get('subjects') or []) for d, D in dirs.items()}
    n_planned = (R.get('guard') or {}).get('n_planned')
    role_txt = f'all {n_planned} inference passes (transfer.sbatch)' if n_planned else 'all inference passes (transfer.sbatch)'

    L = []
    w = L.append
    w('# Cross-lab transfer of the trained arms, Camargo 2021 <-> Dimitrov 2023, inference only (Step 27)\n')
    w(f'Generated {RC.now_utc()} by `exp_transfer/scripts/make_report_transfer.py` from `{rel(a.json)}`, `{rel(a.figs)}`, `{rel(a.sacct)}`, '
      f'`{rel(a.unblind)}`, the LUMI job log and the prior-result files named in `exp_common/reportcommon.py`; every number below is formatted from those files.\n')

    # 1 status
    w('## 1. Status, blinding, validation exposure and what the author knew\n')
    w(f"Post-unblinding status: the cross-lab test splits were first read at {t_unblind or 'no stamp file found'} (`eval_files/unblind_time.txt`"
      f"{': ' + stamp if stamp else ''}); the evaluation started {t_created} (transfer.json `created`) and wrote transfer.json "
      f"{f(secs, 1) if secs is not None else 'n/a'} s later. {RC.A7_UNBLIND}; the Dimitrov Step-24 test splits were unblinded at {RC.dimitrov_unblind()}. "
      f"The protocol (`exp_transfer/PRE_SPEC.md`, written {t_prespec}) and its notes of {andlist(t for t, _ in pre_notes)} were fixed before "
      f"the LUMI job ({job_start or 'n/a'} to {job_end or 'n/a'}).")
    if post_notes:
        w(f"The note of {andlist(t for t, _ in post_notes)} was added after the job and the fetch, when the job log's validation pooled RMSE of every "
          f"pass was on this machine (whether it was read is not recorded), and before the first read of any test split; it records the changes made "
          f"to the evaluation, plotting and report code after the Opus code review named in its heading and states (its item 7) that the primary "
          f"cells, gate rule, treatments, penalties, bootstrap and CI rule are unchanged.")
    w(f"Independent check of this report: {a.check}.\n")
    w(f"{RC.EXPLORATORY} In addition, the same-lab test results of both targets, which the penalty ratios divide by, were known when this "
      "experiment was planned.\n")
    w(f"{RC.freeze_sentence('exp_transfer')} Not covered by these hashes: the wording-pattern source ({RC.WORDING_SOURCE}) and the LUMI copy of "
      f"predict_transfer.py that ran the passes (the pass records hash only the shared training code, section 4). {RC.POST_UNBLIND_RULE}\n")
    w('Validation exposure before the job (restated next to every validation reading and the gate below):\n')
    if VE:
        w(f"- {VE.get('statement', '')}")
        w(f"- Correction to that statement: test-split numbers of the five smoke passes were computed once by the evaluator code test into a "
          f"scratchpad transfer.json and figures (PRE_SPEC note 2026-11-01T23:45:46Z item 5) and deleted unopened at {VE.get('pred_test_deleted_utc')}; "
          f"read \"computed or seen\" as \"seen\".")
        seen = VE.get('cross_lab_val_pooled_rmse_seen') or {}
        if isinstance(seen, dict):
            w('- cross-lab validation pooled RMSE seen in the smoke test (' + re.sub(r'\s*\(.*\)\s*$', '', str(VE.get('smoke_test_utc'))) + '): ' +
              '; '.join(f'{k} {f(v, 4)}' for k, v in seen.items()) + ' N m/kg.')
        else:
            w(f'- cross-lab validation pooled RMSE seen in the smoke test ({VE.get("smoke_test_utc")}): {seen}.')
        gs = VE.get('gate_r2_seen') or {}
        w('- validation gate R2 seen in the evaluator code test: ' + ('; '.join(f'{k} {f(v)}' for k, v in gs.items()) if isinstance(gs, dict) else str(gs)) + '.')
        w(f"- cross-lab pred_test files of the smoke test deleted {VE.get('pred_test_deleted_utc')} (never opened); same-lab smoke pass rerun "
          f"{VE.get('same_lab_rerun_utc')}. Source: {VE.get('source', '')}.")
    else:
        w('- no validation_exposure block in the evaluation file.')
    w(f"- After the job: the job log (`exp_common/lumi_logs/`, {len(log_paths)} file(s), {n_val_lines} lines with a validation pooled RMSE) and each pass's "
      f"info.json (`val_pooled_rmse_for_log_only`) carry the validation pooled RMSE of every pass; they were fetched to this machine from "
      f"{fetch_range} (run files) and {log_ct or 'n/a'} (log; local file-change times, the file modification times are LUMI times kept by the fetch), "
      f"before the {post_notes[0][0] if post_notes else 'last'} note and before the unblinding stamp. No test-split metric was computed on LUMI.")
    w('')
    w('What the author knew before this experiment (unblinded A7 and Step-24 same-lab results, from the gate files, 1000 resamples):\n')
    for ln in RC.known_lines(ga7, gdim, d_vs_g=True, c_vs_g=True):
        w(ln)
    w('')
    for s in RC.dim_caveat_lines(gdim, dim_text, N_DIM_SUBJECTS):
        w(f'> {s}\n')
    pa7, pdim = pos_words_gate(ga7, 'K3'), pos_words_gate(gdim, 'K3')
    w(f"The same-lab B/G on the ramps has its {pa7} for Camargo and its {pdim} for Dimitrov"
      f"{', so the two targets differ in direction' if pa7 != pdim else ''}; the transferred B/G and the penalty ratio P_B/G can therefore disagree, "
      'and the "loses less" question is read from P_B/G and P_B/A@B only. C is not transferred.\n')

    # 2 answers
    w('## 2. Primary question and answers\n')
    w(f"Primary: T2 (target standardisation), target ramps (test_primary), B/G and B/A@B among the transferred arms, both directions; the four cells "
      f"are read separately and unadjusted; a general sentence about a ratio is written only when both directions agree. Rule as evaluated: {PR.get('rule', '')}\n")
    w(f'{LEGEND}. {RC.CI_NOTE}\n')
    rows = []
    for d in dirs:
        pd = (PR.get('per_direction') or {}).get(d) or {}
        for pair in (PR.get('pairs') or R.get('primary_pairs') or []):
            rows.append([d, 'PRIMARY'] + stat_row(pair, pd.get(pair)))
        for pair in (PR.get('penalty_pairs') or R.get('penalty_pairs') or []):
            rows.append([d, '"loses less" (penalty ratio, descriptive)'] + stat_row(pair, pd.get(pair)))
    w(table(['direction', 'role', 'statistic', 'value [95 % CI]', 'reading', 'confounds'], rows))
    for d in dirs:
        pd = (PR.get('per_direction') or {}).get(d) or {}
        for pair, r in pd.items():
            for name, b in near_one_bounds(r):
                w(f'- {d} {pair}: the {name} bound {f(b, 4)} lies just {"below" if b < 1 else "above"} 1, so the reading above follows the CI rule without a margin.')
    n_agree = 0
    for pair in list(PR.get('pairs') or []) + list(PR.get('penalty_pairs') or []):
        vals = [((PR.get('per_direction') or {}).get(d) or {}).get(pair) for d in dirs]
        if len(vals) == 2:
            pos, txt = agree(vals[0], vals[1], *list(dirs))
            n_agree += pos is not None
            w(f'- {pair}: {txt}.')
    n_stats = len(list(PR.get('pairs') or [])) + len(list(PR.get('penalty_pairs') or []))
    if n_stats and n_agree == 0:
        w(f'- In none of the {n_stats} statistics above do the two directions agree, so no general sentence about any ratio is written.')
    w('')
    for s in RC.dim_caveat_lines(gdim, dim_text, N_DIM_SUBJECTS):
        w(f'> {s}\n')
    w('Gate: an arm is read in a direction and treatment only when its pooled validation R2 against the trivial (training-mean) reference is above 0 '
      '(validation split of the target, so confound (c) applies; the R2 column is a gate statistic for every arm and is read as a performance '
      'value only for arms that pass; see the exposure record in section 1):\n')
    rows = []
    for d, D in dirs.items():
        for t, arms in (D.get('gate') or {}).items():
            for arm, g in arms.items():
                cv = ((((D.get('per_split') or {}).get('val') or {}).get('treatments') or {}).get(t) or {}).get('vs_tau0n', {}).get(arm)
                rows.append([d, t, arm, f(g.get('passed')), f(g.get('r2_val')), f(g.get('r2_val_walk_frames_descriptive')), g.get('status', ''),
                             conf(g) or conf(cv)])
    w(table(['direction', 'treatment', 'arm', 'passed', 'val R2 vs trivial', 'val R2 on level walk frames (descriptive)', 'status', 'confounds'], rows))
    if VE:
        w(f"(validation exposure before the job: {str(VE.get('statement', '')).rstrip('.')}. Correction: the test-split numbers of the five smoke passes were computed "
          f"once by the evaluator code test and deleted unopened at {VE.get('pred_test_deleted_utc')}; read \"computed or seen\" as \"seen\".)\n")
    for d, subs in val_subj.items():
        if len(subs) == 2:
            w(f'{d}: {RC.two_subject_note(subs)}\n')
        elif subs:
            w(f'{d}: {RC.coarse_bootstrap_sentence(subs)}\n')
    w(f'Multiplicity: {n_stats or "four"} primary-table cells read separately, unadjusted; everything else is descriptive; all of it is exploratory like '
      'the rest of this experiment (post-unblinding design).\n')

    # 3 confounds
    w('## 3. Confounds (restated by letter next to every statistic)\n')
    for k in ['a', 'b', 'c', 'd', 'e', 'f', 'dim']:
        c = CF.get(k)
        if not c:
            continue
        txt = c.get('text', '')
        if k == 'b':
            txt = txt.replace(SESSION_OLD, SESSION_NEW)
        if k == 'dim':
            txt = RC.dim_caveat_text(txt, N_DIM_SUBJECTS)
        w(f"- ({k}) {c.get('name', '')}: {txt}")
        if k == 'd':
            w(f'  - {NEVER_SEEN_GLOSS}.')
    w(f"- Rule for attaching them: {R.get('confound_rules', '')}")
    w(f"- Reading rule: {R.get('reading_rules', '')}")
    w(f"- {R.get('two_subject_note', '')}")
    w(f"- {RC.CAVEAT_JSON_NOTE} The session clause of (b) is widened in the same way at render time; the json string is unchanged.\n")
    w(f'> {RC.kill_sentence(gdim)}\n')

    # 4 sources, targets, passes
    w('## 4. Sources, targets, treatments and passes\n')
    w(f"Definition as evaluated: {R.get('definition', '')}\n")
    w('; '.join(TREAT[t] for t in R.get('treatments') or ['T2', 'T1']) + '.\n')
    g = R.get('guard') or {}
    w(f"Plan `{rel(g.get('passes_file')) if g.get('passes_file') else 'passes.txt'}`: {g.get('n_planned')} passes planned; "
      f"missing {g.get('n_missing')}{' (' + ', '.join(g.get('missing') or []) + ')' if g.get('missing') else ''}; allowed missing {len(g.get('allow_missing') or [])}. "
      "The evaluator refuses to write test-split numbers unless every planned pass is present or named as missing.\n")
    for d, D in dirs.items():
        w(f"### {DIRNAME.get(d, d)}\n")
        w(f"Source {D['source']} -> target {D['target']}: target dataset `{rel(D['target_dataset'])}` (created {D['target_dataset_created']}, {D['target_rate_hz']} Hz; "
          f"source rate {D['source_rate_hz']} Hz; no resampling, no refiltering).\n")
        w(table(['arm', 'source model (transferred)', 'target same-lab model (reference)', 'description'],
                [[arm, f"{v['model']} {v['config_id']}", f"{D['target_arms'][arm]['model']} {D['target_arms'][arm]['config_id']}" if arm in D['target_arms'] else 'n/a',
                  RC.ARMDESC.get(arm, '')] for arm, v in D['source_arms'].items()]))
        w('Passes found (seeds) per treatment: ' + '; '.join(f"{t}: " + ', '.join(f'{arm} {s}' for arm, s in sorted(arms.items())) for t, arms in (D.get('passes_found') or {}).items()) +
          f". Same-lab runs found: {', '.join(f'{k} {v}' for k, v in sorted(D['same_lab_found'].items()))}. Missing: {', '.join(D.get('missing') or []) or 'none'}"
          f"; skipped passes: {len(D.get('skipped') or {}) if isinstance(D.get('skipped'), dict) else D.get('skipped') or 0}; bad seed groups: "
          f"{sum(len(ps.get('bad') or {}) for ps in (D.get('per_split') or {}).values())}.\n")
        pi = D.get('pass_info') or {}
        if pi:
            devs = sorted({str(p.get('device_name') or p.get('device')) for p in pi.values()})
            hashes = sorted({str(p.get('code_hash')) for p in pi.values()})
            vers = sorted({str((p.get('versions') or {}).get('torch')) for p in pi.values()})
            nonf = sum(int(p.get('n_nonfinite_input_rows_total') or 0) for p in pi.values())
            nonf_pred = sum(int((s or {}).get('n_nonfinite_pred') or 0) for p in pi.values() for s in (p.get('splits') or {}).values())
            w(f"Pass records (info.json): {len(pi)} passes; device {', '.join(devs)}; code hash {', '.join(hashes)}: "
              + HASH_NOTE.format(regression=regression) + f"; torch {', '.join(vers)}; non-finite input rows in total {nonf}; non-finite prediction rows "
              f"in total {nonf_pred}. Each pass logged its validation pooled RMSE as a code check (`val_pooled_rmse_for_log_only` in info.json and the job log); "
              "no test-split metric was computed on LUMI.\n")

    # 5 alignment
    w('## 5. Input alignment check (descriptive, inputs only)\n')
    if al:
        w(f"Definition as evaluated: {al.get('definition', '')} Written {norm_t(al.get('created'))}.\n")
        w(table(['dataset', 'walk frames', 'walk subjects', 'usable training frames (norm)', 'created'],
                [[k, (al.get(k) or {}).get('n_walk_frames'), (al.get(k) or {}).get('n_walk_subjects'), (al.get(k) or {}).get('n_train_usable'), (al.get(k) or {}).get('created')]
                 for k in ('camargo', 'dimitrov')]))
        w(f"Features flagged on the walk frames (|standardised mean shift| > 1 or sd ratio outside [0.5, 2]): {len(al.get('walk_flagged') or [])} "
          f"({', '.join(al.get('walk_flagged') or []) or 'none'}); flagged on the full training normalisation: {len(al.get('norm_flagged') or [])} "
          f"({', '.join(al.get('norm_flagged') or []) or 'none'}). Full table in `{rel(al.get('path')) if al.get('path') else 'alignment.json'}` and Figure 3.\n")
    else:
        w('No alignment block in the evaluation file.\n')

    # 6 results
    w('## 6. Results per direction and split\n')
    for d, D in dirs.items():
        w(f"### {DIRNAME.get(d, d)}\n")
        prefix = ('(dim) applies to every table of this direction, including the trivial, tau0n and same-lab rows: ' if D.get('target') == 'dimitrov' or 'Dimitrov' in DIRNAME.get(d, '').split(' on ')[-1]
                  else '(dim) applies to every transferred statistic of this direction (Dimitrov-trained source models): ')
        lines = RC.dim_caveat_lines(gdim, dim_text, N_DIM_SUBJECTS)
        w(f'> {prefix}{lines[0]}\n')
        w(f'> {lines[1]}\n')
        for sp in R['splits']:
            ps = D['per_split'].get(sp)
            if not ps:
                continue
            w(f"#### {RC.SPLIT[sp]}: {ps['n_subjects']} subjects, {ps['n_frames']} frames\n")
            if sp == 'val':
                if VE:
                    w(f"(validation exposure before the job: {str(VE.get('statement', '')).rstrip('.')}. Correction: read \"computed or seen\" as \"seen\", section 1.)\n")
                subs = list(ps.get('subjects') or [])
                if len(subs) == 2:
                    w(RC.two_subject_note(subs) + '\n')
                elif subs:
                    w(RC.coarse_bootstrap_sentence(subs) + '\n')
                w(RC.EARLY_STOP_LIMIT + '\n')
            refs = ps.get('references') or {}
            w('References and same-lab models (pooled RMSE, N m/kg, 95 % subject-bootstrap CI):\n')
            rows = [[k + ' (' + RC.ARMDESC.get(k, '') + ')', cell(v), ', '.join(f(x, 4) for x in (v or {}).get('per_joint_rmse') or [])] for k, v in refs.items()]
            rows += [[f'same-lab {arm}', cell(v), ', '.join(f(x, 4) for x in (v or {}).get('per_joint_rmse') or [])] for arm, v in (ps.get('same_lab') or {}).items()]
            w(table(['group', 'RMSE [95 % CI]', 'per-joint RMSE (hip, knee, ankle)'], rows))
            w('R2 against the trivial reference: same-lab arms ' + '; '.join(f'{arm} {cell(v, key="r2")}' for arm, v in (ps.get('same_lab_r2_vs_trivial') or {}).items()) +
              f"; tau0n {cell(ps.get('tau0n_r2_vs_trivial') or {}, key='r2')}.\n")
            for t, T in (ps.get('treatments') or {}).items():
                w(f"**{TREAT.get(t, t)}**\n")
                w('Transferred RMSE per arm:\n')
                w(table(['arm', 'RMSE [95 % CI]', 'seeds', 'per-joint RMSE (hip, knee, ankle)', 'confounds'],
                        [[arm, cell(v), ', '.join(str(s) for s in (v or {}).get('seeds') or []), ', '.join(f(x, 4) for x in (v or {}).get('per_joint_rmse') or []), conf(v)]
                         for arm, v in (T.get('rmse') or {}).items()]))
                w('Ratios among the transferred arms (paired subject bootstrap):\n')
                w(table(['ratio', 'value [95 % CI]', 'reading', 'confounds'], [stat_row(k, v) for k, v in (T.get('ratios') or {}).items()]))
                w('Transfer penalty per arm = transferred RMSE / same-lab RMSE of the same arm (paired):\n')
                w(table(['arm', 'penalty [95 % CI]', 'reading', 'confounds'], [stat_row(k, v) for k, v in (T.get('penalty') or {}).items()]))
                w('Penalty ratios ("loses less"; below 1 = B loses less than the reference arm):\n')
                w(table(['statistic', 'value [95 % CI]', 'reading', 'confounds'], [stat_row(k, v) for k, v in (T.get('loses_less') or {}).items()]))
                w('Each transferred arm against tau0n (RMSE ratio) and against the trivial reference (R2; the R2 reading is descriptive wording of the '
                  'stored CI against 0, the gate itself uses the validation point estimate):\n')
                w(table(['arm', 'RMSE / tau0n [95 % CI]', 'reading', 'R2 vs trivial [95 % CI]', 'R2 reading (descriptive)', 'confounds'],
                        [[arm, cell(v), reading_of(v) if 'ratio' in v else v.get('note', 'n/a'),
                          cell((T.get('r2_vs_trivial') or {}).get(arm) or {}, key='r2'), r2_reading((T.get('r2_vs_trivial') or {}).get(arm)), conf(v)]
                         for arm, v in (T.get('vs_tau0n') or {}).items()]))
                pvs = T.get('penalty_val_subjects')
                if pvs:
                    vs = ps.get('val_subjects_in_split') or {}
                    vsub = list(vs.get('subjects') or [])
                    w(f"Descriptive: penalty on the frames of the target's validation subjects in this split ({', '.join(vsub)}, {vs.get('n_frames')} frames; "
                      "never in any training split; their level-ground validation frames served the same-lab runs for early stopping and configuration "
                      "selection; these test frames were seen by no run):\n")
                    if len(vsub) == 2:
                        w(RC.two_subject_note(vsub) + '\n')
                    elif vsub:
                        w(RC.coarse_bootstrap_sentence(vsub) + '\n')
                    w(table(['arm', 'penalty [95 % CI]', 'reading', 'confounds'], [stat_row(k, v) for k, v in pvs.items()]))
                    w('Penalty ratios on the same validation-subject frames (descriptive; below 1 = B loses less than the reference arm):\n')
                    w(table(['statistic', 'value [95 % CI]', 'reading', 'confounds'], [stat_row(k, v) for k, v in (T.get('loses_less_val_subjects') or {}).items()]))
                wf = T.get('walk_frames')
                if wf:
                    w(f"Walk frames ({wf.get('n_frames')} frames): {wf.get('note', '')} (confound letters as on the arm's gate row and tau0n ratio):\n")
                    w(table(['arm', 'RMSE [95 % CI]', 'R2 vs trivial [95 % CI]', 'confounds'],
                            [[arm, cell(v), cell((wf.get('r2_vs_trivial') or {}).get(arm) or {}, key='r2'),
                              conf((T.get('vs_tau0n') or {}).get(arm)) or conf(((D.get('gate') or {}).get(t) or {}).get(arm))]
                             for arm, v in (wf.get('rmse') or {}).items()]))
            if ps.get('bad'):
                w(f"Bad passes on this split: {ps['bad']}\n")

    # 7 execution record
    w('## 7. Protocol and execution record\n')
    tl = [[t_prespec, 'exp_transfer/PRE_SPEC.md written (A7 and Step-24 same-lab test results already unblinded)', 1]]
    for t, h in events:
        gloss = ' (its "before any run" means before any LUMI run; the local smoke test preceded it)' if t == '2026-11-01T23:45:46Z' else ''
        tl.append([t, f'PRE_SPEC note: {h}{gloss}', 1])
    if VE.get('smoke_test_utc'):
        st = str(VE['smoke_test_utc'])
        m = re.match(r'(\S+) to (\S+)', st)
        tl.append([m.group(1) if m else st, f"local CPU smoke test of predict_transfer.py{' until ' + m.group(2) if m else ''} (validation pooled RMSE of five cross-lab passes seen)", 1])
        if m and VE.get('pred_test_deleted_utc'):
            tl.append([f'between {m.group(2)} and {VE["pred_test_deleted_utc"]}', 'evaluator code test on the smoke passes (two validation gate R2 values seen; '
                       'scratch json and figures with test-split numbers deleted unopened at the next row)', 1])
    if VE.get('pred_test_deleted_utc'):
        tl.append([str(VE['pred_test_deleted_utc']), 'cross-lab pred_test files of the smoke test and the scratch evaluator output deleted unopened', 1])
    if VE.get('same_lab_rerun_utc'):
        sr = str(VE['same_lab_rerun_utc'])
        tl.append([sr.split(' ')[0], 'same-lab smoke pass rerun' + (' ' + sr.split(' ', 1)[1] if ' ' in sr else ''), 1])
    if al.get('created'):
        tl.append([norm_t(al['created']), 'alignment check written (inputs only)', 1])
    for jid, j in sorted(jobs.items()):
        tl.append([RC.to_utc(j['start']), f'LUMI job {jid} starts', 1])
        tl.append([RC.to_utc(j['end']), f'LUMI job {jid} ends (job log: validation pooled RMSE of every pass, no test metric)', 1])
    if fetch_ct:
        tl.append([fetch_range.split(' to ')[0], f'fetch of the run files and the job log to this machine ({fetch_range}, log {log_ct}; local file-change times)', 1])
    if os.path.exists(a.sacct):
        tl.append([utc(os.path.getmtime(a.sacct)), 'sacct.txt written (file time)', 1])
    if post_notes:
        tl.append([f'before {post_notes[0][0]}', 'Opus code review of the evaluation, plotting and report code (named in the next note)', 0])
    if t_hash:
        tl.append([t_hash, 'code freeze: `eval_files/code_sha256.txt` written (file time)', 2])
    tl.append([t_unblind or 'n/a', 'unblinding stamp (`unblind_time.txt`): first read of the cross-lab test splits', 3])
    tl.append([t_created, f"evaluation (`evaluate_transfer.py`) starts; writes transfer.json {f(secs, 1) if secs is not None else 'n/a'} s later (the evaluation reported here)", 4])
    tl.sort(key=lambda r: (norm_t(r[0]).replace('before ', '').replace('between ', '')[:20], r[2]))
    w(table(['time (UTC)', 'event'], [r[:2] for r in tl]))
    if comp:
        w(f"Job log completion (`{', '.join(rel(p) for p in log_paths)}`, read as text): final line(s) {', '.join(comp['finished']) or 'none found'}; "
          f"end status {dict(comp['status']) or 'n/a'}; host(s) {', '.join(sorted(comp['task_hosts'])) or 'n/a'}; lines with Traceback {comp['traceback']}, "
          f"time limit {comp['timelimit']}, out of memory {comp['oom']}, NaN {comp['nan']}; {n_val_lines} validation pooled RMSE lines.\n")
    if jobs:
        jt, tot = RC.jobs_table(jobs, {jid: role_txt for jid in jobs})
        w('LUMI job (`eval_files/sacct.txt`; sacct prints EET = UTC+2, converted here; one MI250 GCD):\n')
        w(jt)
        w(f"Total {tot['gpu_s']} GPU-s = {f(tot['gcd_h'], 3)} GCD-h against the limit of {LIMIT_GPU_H} GPU-hour ({'within' if tot['gcd_h'] <= LIMIT_GPU_H else 'ABOVE'} the limit); "
          f"states {', '.join(sorted(tot['states']))}. Energy {tot['energy_J']} J = {f(tot['kwh'], 4)} kWh from the .batch step row. "
          f"{RC.energy_note(jobs, comp['task_hosts'] if comp else None)}\n")
    else:
        w('No sacct file found.\n')
    w(f"Statistics: bootstrap {R.get('n_boot')} resamples, seed {R.get('seed')}; the same-lab reference CIs are recomputed and can differ in the third decimal "
      f"from the A7 and Step-24 reports (1000 resamples); point estimates are identical. {RC.CI_NOTE}\n")

    # 8 figures
    w('## 8. Figures\n')
    for k, v in figs.items():
        w(f'- `figures/{k}`: {v["caption"] if isinstance(v, dict) else v}')
    if not figs:
        w('- no figures.json found')
    else:
        w(f'- Dimitrov caveat for every figure that shows C2D values (Dimitrov target) or D2C values (Dimitrov-trained source models): '
          f'{RC.dim_caveat_text(dim_text, N_DIM_SUBJECTS)} {RC.kill_sentence(gdim)}')
        if 'fig4_never_seen_subjects.png' in figs:
            w('- Reading note for `figures/fig4_never_seen_subjects.png`: restricting to the target\'s validation subjects removes the training-subject '
              'overlap of confound (d) only; those subjects\' validation frames still served the same-lab runs for early stopping and configuration '
              'selection, so the tables keep (d) on these rows and the panel is descriptive.')
    w('')

    # 9 limitations
    w('## 9. Limitations and deviations\n')
    w('- Inference only: no fine-tuning, no re-standardisation beyond T1/T2, no resampling or refiltering between labs; every ratio carries the confounds of section 3.')
    w('- Confound (a) is attached to every transferred statistic: its resampling/refiltering clause applies to every arm, its tau0n clause to the '
      'statistics with B in them (B\'s output layer holds the target\'s own tau0n term). The receptive-field confound (e) is attached to every statistic '
      'with G in it, including G against tau0n and G\'s RMSE.')
    w(f'- {RC.EARLY_STOP_LIMIT} The transferred models were early-stopped on the other lab\'s validation subjects, so the two sides of every penalty '
      'ratio were stopped on different data.')
    for d, subs in val_subj.items():
        if len(subs) == 2:
            w(f'- {d}: two-subject validation split ({", ".join(subs)}) and two-subject validation-subject penalty block: per-subject values printed, not read.')
        elif subs:
            w(f'- {d}: {RC.coarse_bootstrap_sentence(subs)} The validation-subject penalty block of this direction rests on the same {len(subs)} subjects.')
    w(f'- The job log and the pass records exposed the validation pooled RMSE of every pass before the evaluation (declared deviation from the original '
      f'line 70 of PRE_SPEC.md, recorded in the note of 2026-11-01T23:45:46Z); no test-split metric was computed on LUMI; the R2 gate values of the '
      f'evaluation were first computed at {t_created}.')
    w('- C is not transferred (higher than G on the ramps of both datasets, section 1).')
    w(f'- {RC.EXPLORATORY}')
    w(f'- {RC.POST_UNBLIND_RULE}')
    w(f'- {RC.CAVEAT_JSON_NOTE}')
    w(f"- Dimitrov wording: {RC.kill_sentence(gdim)} Height is a hip-to-ankle proxy and the level versus ramp/stair session confound applies (confound (b)).")
    w(f'- Wording scan: {RC.WORDING_SOURCE} ({len(RC.WORDING_PATTERNS)} patterns); this file is written only when it passes.\n')

    w('## 10. Files in this folder\n')
    n_run_dirs = len({os.path.dirname(p) for p in run_files})
    rows = [
        ['REPORT_transfer.md', 'this report (generated by `exp_transfer/scripts/make_report_transfer.py`)'],
        ['eval_files/transfer.json', f"evaluation ({t_created}; `evaluate_transfer.py`; {R.get('n_boot')} resamples, seed {R.get('seed')})"],
        ['eval_files/evaluate.log', 'log of that evaluation (passes found, per-split counts, gate results, write time)'],
        ['eval_files/alignment.json, eval_files/alignment.csv', f"input alignment check ({norm_t(al.get('created', 'n/a'))}; `alignment_check.py`), json and per-feature table"],
        ['eval_files/sacct.txt', 'LUMI accounting of the job (local time EET)'],
        ['eval_files/unblind_time.txt', f"unblinding stamp {t_unblind or 'missing'}"],
        ['eval_files/code_sha256.txt', f"sha256 of the frozen evaluation, plotting, report, listing, alignment and prediction scripts (written {t_hash or 'n/a'}, with the stamp)"],
        ['eval_files/plots.log, eval_files/report.log', 'logs of the figure and report generation'],
        ['figures/*.png, figures/figures.json', f'{len(figs)} figures (`exp_transfer/scripts/plots_transfer.py`) and their captions'],
        ['../runs/<direction>/<treatment>/<pass>/', f'the {n_run_dirs} inference passes fetched from LUMI ({len(run_files)} files: done.txt, info.json, idx_*.npy and pred_*.npy per split)'],
        ['../../exp_common/lumi_logs/exp_transfer_<job>.out', f'{len(log_paths)} LUMI job log(s) of the job in sacct.txt']]
    extra = sorted(glob.glob(os.path.join(EXP, 'results', '*v1_before_check*')) + glob.glob(os.path.join(EXP, 'results', '*', '*v1_before_check*')) +
                   glob.glob(os.path.join(EXP, 'results', '*', '*after_check*')))
    for p in extra:
        relp = os.path.relpath(p, os.path.join(EXP, 'results'))
        rows.append([relp, 'before the independent check: copy kept unchanged' if 'v1_before_check' in relp else 'after the independent check (text/layout-only changes): hashes, figure-value diff or log'])
    w(table(['file', 'content'], rows))
    RC.write_checked(a.out, L)


if __name__ == '__main__':
    main()
