#!/usr/bin/env python3
"""secondary_dim.py - secondary outcomes of the Dimitrov 2023 experiment (dimitrov/PRE_SPEC.md, "Secondary
outcomes"; PLAN_multi_dataset.md S1-S15), computed from the fetched run directories after unblinding.

Run AFTER evaluate_dim.py --selection (the primary evaluation); the selection must agree with the seed-0 validation
rule exactly as there (evaluate.select_configs with the stored selection; disagreement -> exit 2).  Uses
camargo/scripts/evaluate.py (through evaluate_dim's patches) for run loading, the per-cell squared errors and the
paired subject bootstrap, so every RMSE here is recomputed from the stored predictions.

  S1  training cost: train_seconds, total_seconds, epochs (metrics.json), median over seeds, ratio arm/comparator
      with a bootstrap over seeds (three seeds: the per-seed range is the honest number; NPAR recorded).
  S2  parameters (metrics.json n_params), peak device memory and peak RSS (metrics.json resources, Amendment D3).
  S3  copied from s3_latency_dim.py's JSON (--s3), ratios arm/comparator.
  S4  learning curve (--results-s4): pooled test RMSE per training-set size, draws averaged (MSE), subject-bootstrap
      CI; B versus the comparator at every size (both trained on the same draws); smallest size whose CI lower
      bound reaches the comparator's full-data RMSE.
  S7  seed SD of the pooled RMSE; coverage of the 90 % seed-ensemble interval (mean +- 1.645 SD over seeds).
  S8  shift penalty: RMSE on each test split / RMSE on val (all subjects, and val subjects only); no CI (two
      validation subjects).
  S9  B's wrench against the measured plate wrench (w_bw, pelvis-heading frame): RMSE per component in body
      weights and in N / N m (subject's model mass), reference = constant training-mean wrench.
  S10 energy from an sacct listing (--sacct, 'sacct -P --format=JobID,JobName,ElapsedRaw,ConsumedEnergyRaw,...').
  S12 B only, the one exception to the usable-frame rule (Amendment D4): B's vertical force on EVERY frame of
      each trial of the split (mass_model x g x w_hat[:, 1]); predicted contacts = runs of Fy > 20 N lasting >= 0.25 s
      with a peak > 50 N inside the trial (the G3 stance rule), heel-strike = first frame, toe-off = first frame after;
      measured events = starts/ends of the stance runs of frames.npz inside the trial; one-to-one nearest pairing
      within +-500 ms, unpaired measured = missed, unpaired predicted = spurious; counts pooled over seeds.
  S13 joint power: (predicted moment x IK angular velocity) against (measured moment x the same velocity),
      RMSE in W/kg, B versus comparator ratio with the subject bootstrap.
  S14 peak sagittal moment per stance (contiguous usable stance frames, >= 10 frames): magnitude and timing error.
  S15 primary ratio (B / comparator) per incline, direction, incline x direction and speed; stairs per direction
      and speed; exploratory.
S5, S6 and S11 are not computed here (deferred / not measured / filled in the report).

Usage
  python3 -I -B secondary_dim.py --results dimitrov_data/lumi_results --dataset dimitrov_data/dataset_final
      --selection <eval>/selection.json --out dimitrov/results/secondary [--results-s4 dimitrov_data/lumi_results_s4]
      [--s3 dimitrov/results/s3_latency.json] [--sacct file] [--index dimitrov_data/raw_npz/index.csv]
      [--n-boot 1000] [--seed 0] [--splits val,test_primary,test_secondary]
--splits val is the blind code test (nothing from the test splits is read or written).
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

import evaluate_dim as ED  # noqa: E402  (patches evaluate for this dataset on import)
import make_configs as MC  # noqa: E402
EV = ED.EV
SD = ED.SD

RATE_HZ = float(ED.RATE_HZ)
FORCE_THRESHOLD_N = 20.0
PEAK_N = 50.0                 # G3 stance rule (dimitrov/notes/G3_G5_gates.md): contact peak above 50 N
MIN_CONTACT_S = 0.25          # G3 stance rule: contact lasting at least 0.25 s
PAIR_TOL_MS = 500.0           # Amendment D4: nearest-event pairing window
MIN_STANCE_FRAMES = 10
WRENCH_NAMES = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
S4_RUN = re.compile(r'^s4_n(\d+)_d(\d+)_([A-Za-z]+)_(.+)_s(\d+)$')


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def pct(a, q):
    a = np.asarray(a, dtype=np.float64)
    return float(np.percentile(a, q)) if a.size else None


def med(a):
    a = np.asarray(a, dtype=np.float64)
    return float(np.median(a)) if a.size else None


# --------------------------------------------------------------------------------------------
# frame-level tables of the dataset
class Frames:
    """Per-row subject index, trial, stance, group, speed, mass for the usable rows of each split."""

    def __init__(self, data, index_csv):
        self.data = data
        ds = data.ds
        with np.load(os.path.join(ds, 'frames.npz'), allow_pickle=False) as fr:
            self.stance = fr['stance'].astype(bool)
            self.subj = fr['subj'].astype(np.int64)
            self.trial_id = fr['trial_id'].astype(np.int64)
            self.label_id = fr['label_id'].astype(np.int64)
            self.cond = fr['cond'].astype(np.float64)
        lut = np.full(max(data.subject_nums) + 1, -1, dtype=np.int64)
        for i, k in enumerate(data.subject_nums):
            lut[k] = i
        self.si_all = lut[self.subj]
        self.labels = np.array(data.labels + [''])
        with open(os.path.join(ds, 'trials.csv')) as fh:
            trials = list(csv.DictReader(fh))
        self.trials = trials
        self.trial_mass = {int(t['trial_id']): float(t['mass_model']) for t in trials}
        self.trial_name = {int(t['trial_id']): (t['subject'], t['trial']) for t in trials}
        self.speed_of_trial = {}
        self.index_note = None
        if index_csv and os.path.exists(index_csv):
            with open(index_csv) as fh:
                ix = {(r['subject'], r['trial']): r for r in csv.DictReader(fh)}
            miss = 0
            for tid, key in self.trial_name.items():
                r = ix.get(key)
                if r is None:
                    miss += 1
                    continue
                self.speed_of_trial[tid] = r.get('speed') or 'none'
            self.index_note = '%d of %d trials matched in %s' % (len(self.trial_name) - miss, len(self.trial_name), index_csv)
        else:
            self.index_note = 'no index.csv: speed breakdown not available'
        self.g = float(data.meta.get('g', 9.80665))
        self.feature_names = list(data.meta['feature_names'])
        self.X = np.load(os.path.join(ds, 'X.npy'), mmap_mode='r', allow_pickle=False)
        self.w_bw = np.load(os.path.join(ds, 'w_bw.npy'), mmap_mode='r', allow_pickle=False)

    def rows(self, sp):
        idx = self.data.sp[sp]['idx']
        tid = self.trial_id[idx]
        out = dict(idx=idx, si=self.si_all[idx], stance=self.stance[idx], trial=tid,
                   label=self.labels[self.label_id[idx]], cond=self.cond[idx],
                   mass=np.array([self.trial_mass[int(t)] for t in tid], dtype=np.float64),
                   speed=np.array([self.speed_of_trial.get(int(t), 'unknown') for t in tid]))
        return out

    def qd(self, idx, targets):
        cols = [self.feature_names.index('qd_' + t) for t in targets]
        return np.asarray(self.X[idx][:, cols], dtype=np.float64)

    def runs_of(self, idx, trial, mask=None):
        """Contiguous runs (start, end) of positions in idx with consecutive row numbers and one trial
        (and mask True when given)."""
        ok = np.ones(idx.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        brk = np.ones(idx.size, dtype=bool)
        brk[1:] = (np.diff(idx) != 1) | (trial[1:] != trial[:-1]) | (~ok[1:]) | (~ok[:-1])
        starts = np.flatnonzero(brk & ok)
        ends = []
        for s in starts:
            e = s + 1
            while e < idx.size and not brk[e]:
                e += 1
            ends.append(e)
        return list(zip(starts.tolist(), ends))


# --------------------------------------------------------------------------------------------
def subj_sse(e2, si, n_subj):
    """Per-subject squared-error sums (S, 1, 1, 3) and counts (S, 1, 1) from per-row errors."""
    e2 = np.asarray(e2, dtype=np.float64)
    sse = np.stack([np.bincount(si, weights=e2[:, j], minlength=n_subj) for j in range(e2.shape[1])], axis=1)
    N = np.bincount(si, minlength=n_subj).astype(np.float64)
    return sse.reshape(n_subj, 1, 1, e2.shape[1]), N.reshape(n_subj, 1, 1)


def bootstrap_rmse(sse, N, n_boot, seed):
    """Subject bootstrap of the pooled RMSE sqrt(sum_s SSE_s / (3 sum_s n_s)); sse (S, ..., 3), N (S, ...)."""
    e = sse.reshape(sse.shape[0], -1).sum(axis=1)
    n = N.reshape(N.shape[0], -1).sum(axis=1)
    present = n > 0
    e, n = e[present], n[present]
    k = int(present.sum())
    nj = sse.shape[-1]
    if k == 0:
        return dict(rmse=None, ci95=[None, None], n_subjects=0)
    obs = math.sqrt(e.sum() / (nj * n.sum()))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    C = np.zeros((n_boot, k))
    np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
    b = np.sqrt((C @ e) / (nj * (C @ n)))
    return dict(rmse=obs, ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_subjects=k,
                n_frames=int(n.sum()))


def ratio_of(sse1, sse2, N, n_boot, seed):
    b = EV.bootstrap_ratio(sse1, sse2, N, n_boot, seed)
    return {k: b[k] for k in ('ratio', 'ci95', 'half_width', 'n_subjects', 'n_frames')}


def load_preds(run_dir, sp):
    return np.load(os.path.join(run_dir, 'pred_%s.npy' % sp), allow_pickle=False).astype(np.float64)


# --------------------------------------------------------------------------------------------
def s1_s2(sel_runs, comparator, n_boot, seed):
    rows, cost = {}, {}
    for m, rs in sel_runs.items():
        per = []
        for r in rs:
            met = r.metrics if isinstance(r.metrics, dict) else {}
            res = met.get('resources') if isinstance(met.get('resources'), dict) else {}
            per.append(dict(seed=r.seed, run=r.name, train_seconds=met.get('train_seconds'), total_seconds=met.get('total_seconds'),
                            epochs_run=met.get('epochs_run'), best_epoch=met.get('best_epoch'), stop_reason=met.get('stop_reason'),
                            device_name=met.get('device_name'), n_params=met.get('n_params'),
                            npar=res.get('npar'), slurm_job_id=res.get('slurm_job_id'),
                            peak_device_memory_bytes=res.get('peak_device_memory_bytes'),
                            peak_rss_kb=res.get('peak_rss_kb'),
                            hgb_best_iter=(met.get('hgb') or {}).get('best_iter') if isinstance(met.get('hgb'), dict) else None))
        tr = [p['train_seconds'] for p in per if fin(p['train_seconds'])]
        to = [p['total_seconds'] for p in per if fin(p['total_seconds'])]
        ep = [p['epochs_run'] for p in per if fin(p['epochs_run'])]
        pm = [p['peak_device_memory_bytes'] for p in per if fin(p['peak_device_memory_bytes'])]
        pr = [p['peak_rss_kb'] for p in per if fin(p['peak_rss_kb'])]
        rows[m] = dict(config_id=rs[0].config_id, seeds=[r.seed for r in rs], per_seed=per,
                       train_seconds_median=med(tr), train_seconds_range=[min(tr), max(tr)] if tr else None,
                       total_seconds_median=med(to), epochs_median=med(ep), epochs_range=[min(ep), max(ep)] if ep else None,
                       n_params=per[0]['n_params'], peak_device_memory_bytes_max=max(pm) if pm else None,
                       peak_rss_kb_max=max(pr) if pr else None, npar=sorted({str(p['npar']) for p in per}))
        cost[m] = tr
    if comparator in cost and cost[comparator]:
        rng = np.random.default_rng(seed)
        base = np.asarray(cost[comparator], dtype=np.float64)
        for m, tr in cost.items():
            if not tr:
                rows[m]['train_ratio_vs_comparator'] = None
                continue
            a = np.asarray(tr, dtype=np.float64)
            obs = float(np.median(a) / np.median(base))
            bs = np.median(rng.choice(a, (n_boot, a.size)), axis=1) / np.median(rng.choice(base, (n_boot, base.size)), axis=1)
            rows[m]['train_ratio_vs_comparator'] = dict(ratio=obs, ci95_over_seeds=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                        comparator=comparator, note='median train_seconds ratio; bootstrap over seeds only')
    return rows


def s7(sel_runs, agg, data, splits):
    out = {}
    for m, rs in sel_runs.items():
        o = dict(seeds=[r.seed for r in rs], seed_sd={}, per_seed_rmse={}, coverage90={})
        for sp in splits:
            per = agg[m]['per_seed'][sp]
            o['per_seed_rmse'][sp] = per
            o['seed_sd'][sp] = float(np.std(per, ddof=1)) if len(per) >= 2 and all(fin(v) for v in per) else None
            if len(rs) >= 2:
                P = np.stack([load_preds(r.dir, sp) for r in rs])          # (seeds, n, 3)
                mu, sd = P.mean(axis=0), P.std(axis=0, ddof=1)
                y = data.sp[sp]['y']
                inside = np.abs(y - mu) <= 1.645 * sd
                o['coverage90'][sp] = dict(pooled=float(inside.mean()), per_joint=[float(v) for v in inside.mean(axis=0)],
                                           median_half_width=float(np.median(1.645 * sd)), n_seeds=len(rs))
            else:
                o['coverage90'][sp] = None
        out[m] = o
    return out


def s8(agg, data, splits):
    out = {}
    if 'val' not in splits:
        return {'note': 'val split not evaluated'}
    for m, a in agg.items():
        rv = EV.rmse(a['sse']['val'], data.sp['val']['N'])
        rvv = EV.rmse(a['sse']['val'], data.sp['val']['N'], subj=data.val_subj_mask)
        o = dict(rmse_val=rv, rmse_val_val_subjects=rvv)
        for sp in splits:
            if sp == 'val':
                continue
            rt = EV.rmse(a['sse'][sp], data.sp[sp]['N'])
            rtv = EV.rmse(a['sse'][sp], data.sp[sp]['N'], subj=data.val_subj_mask)
            o['rmse_' + sp] = rt
            o['rmse_%s_val_subjects' % sp] = rtv
            o['ratio_%s_all_over_val' % sp] = rt / rv if fin(rv) and rv > 0 and fin(rt) else None
            o['ratio_%s_val_subjects' % sp] = rtv / rvv if fin(rvv) and rvv > 0 and fin(rtv) else None
        out[m] = o
    out['note'] = ('ratio = test RMSE / validation RMSE of the same arm (seed-averaged MSE); all-subject test over '
                   'two-subject validation and val-subject-only versions; no CI (two validation subjects)')
    return out


def b_wrench(run, ds_torch, rows, batch=8192):
    import torch
    import models as M
    with open(os.path.join(run.dir, 'config.json')) as fh:
        hp = json.load(fh)['hparams']
    net = M.build_model('B', hp, M.input_dim('B', ds_torch.n_features))
    state = torch.load(os.path.join(run.dir, 'model.pt'), map_location='cpu', weights_only=True)
    net.load_state_dict(state, strict=True)
    net.eval()
    out = np.empty((rows.size, 6), dtype=np.float64)
    with torch.no_grad():
        for a in range(0, rows.size, batch):
            r = rows[a:a + batch]
            x = torch.from_numpy(ds_torch.model_inputs(r, extra=False).astype(np.float32))
            out[a:a + batch] = net.wrench(x).cpu().numpy().astype(np.float64)
    return out


def s9(sel_runs, frames, data, ds_torch, splits):
    """S9 wrench RMSE of every selected B run (model.pt) on the usable rows of the split, pooled over seeds."""
    if 'B' not in sel_runs:
        return {'note': 'no selected B run'}
    out = {}
    # reference: constant wrench = mean measured wrench of the training rows (split 0, usable)
    with np.load(os.path.join(data.ds, 'frames.npz'), allow_pickle=False) as fr:
        tr_idx = np.flatnonzero((fr['split'] == SD.SPLIT_TRAIN) & fr['valid'])
    wtr = np.asarray(frames.w_bw[tr_idx], dtype=np.float64)
    wtr = wtr[np.isfinite(wtr).all(axis=1)]
    w_mean = wtr.mean(axis=0)
    for sp in splits:
        fr_ = frames.rows(sp)
        idx, mass = fr_['idx'], fr_['mass']
        w_meas = np.asarray(frames.w_bw[idx], dtype=np.float64)
        okm = np.isfinite(w_meas).all(axis=1)
        scale = (mass * frames.g)[:, None]                              # BW -> N (forces) / N m (moments)
        per_seed, mse_sum, mse_sum_st, mse_ref = [], np.zeros(6), np.zeros(6), np.zeros(6)
        for run in sel_runs['B']:
            w_hat = b_wrench(run, ds_torch, idx)
            e2 = (w_hat - w_meas) ** 2
            mse = e2[okm].mean(axis=0)
            mse_st = e2[okm & fr_['stance']].mean(axis=0)
            mse_sum += mse
            mse_sum_st += mse_st
            mse_ref += ((w_mean[None, :] - w_meas) ** 2)[okm].mean(axis=0)
            e2n = e2 * scale ** 2
            per_seed.append(dict(seed=run.seed, rmse_bw=[float(v) for v in np.sqrt(mse)],
                                 rmse_SI=[float(v) for v in np.sqrt(e2n[okm].mean(axis=0))]))
        ns = len(sel_runs['B'])
        out[sp] = dict(components=list(WRENCH_NAMES), n_frames=int(okm.sum()), n_stance_frames=int((okm & fr_['stance']).sum()),
                       rmse_bw=[float(v) for v in np.sqrt(mse_sum / ns)],
                       rmse_bw_stance=[float(v) for v in np.sqrt(mse_sum_st / ns)],
                       rmse_bw_constant_reference=[float(v) for v in np.sqrt(mse_ref / ns)],
                       per_seed=per_seed, units='body weights (forces) and body weight x m (moments); SI via subject model mass x g',
                       frame='pelvis heading (dataset_final)', rows='usable frames of the split (valid, finite wrench)')
    return out


def contact_events(fy, min_frames, peak_n):
    """(heel_strikes, toe_offs): a predicted contact is a run of frames with fy > FORCE_THRESHOLD_N that lasts at
    least min_frames, peaks above peak_n and lies inside the trace (the G3 stance rule); heel-strike = its first
    frame, toe-off = the first frame after it."""
    fy = np.asarray(fy, dtype=np.float64)
    loaded = fy > FORCE_THRESHOLD_N
    d = np.diff(np.concatenate([[0], loaded.astype(np.int8), [0]]))
    hs, to = [], []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if a == 0 or b == loaded.size or b - a < min_frames or fy[a:b].max() <= peak_n:
            continue
        hs.append(int(a))
        to.append(int(b))
    return hs, to


def stance_events(st):
    """Measured events of one trial: starts and ends of the stance runs of frames.npz that lie inside the trial."""
    s = np.asarray(st, dtype=bool)
    d = np.diff(np.concatenate([[0], s.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (starts > 0) & (ends < s.size)
    return [int(x) for x in starts[keep]], [int(x) for x in ends[keep]]


def pair_events(meas, pred, tol):
    """One-to-one pairing, nearest first, within tol frames: (errors pred - meas in frames, missed, spurious)."""
    cands = sorted((abs(p - m), i, j) for i, m in enumerate(meas) for j, p in enumerate(pred) if abs(p - m) <= tol)
    um, up, err = set(), set(), []
    for _, i, j in cands:
        if i in um or j in up:
            continue
        um.add(i)
        up.add(j)
        err.append(pred[j] - meas[i])
    return err, len(meas) - len(um), len(pred) - len(up)


def trial_split_name(t):
    """Split of a trials.csv row from its mode and subject (splits_dim rules; trial_split only says train/test)."""
    if t['mode'] == 'ramp':
        return 'test_primary'
    if t['mode'] == 'stair':
        return 'test_secondary'
    if t['mode'] == 'levelground':
        return 'val' if SD.subject_num(t['subject']) in SD.VAL_SUBJECTS else 'train'
    return 'excluded'


def s12(sel_runs, frames, data, ds_torch, splits):
    """S12 contact timing of model B: its vertical force on EVERY frame of each trial of the split (the one
    exception to the usable-frame rule, Amendment D4) against the stance transitions of frames.npz."""
    if 'B' not in sel_runs:
        return {'note': 'no selected B run'}
    min_frames = int(round(MIN_CONTACT_S * RATE_HZ))
    tol = int(round(PAIR_TOL_MS / 1000.0 * RATE_HZ))
    out = {}
    for sp in splits:
        trials = [t for t in frames.trials if trial_split_name(t) == sp]
        if not trials:
            out[sp] = {'note': 'no trials of this split'}
            continue
        n_fr = [int(t['n_frames']) for t in trials]
        rows = np.concatenate([np.arange(int(t['start_row']), int(t['start_row']) + n) for t, n in zip(trials, n_fr)])
        mass = np.concatenate([np.full(n, float(t['mass_model'])) for t, n in zip(trials, n_fr)])
        bounds = np.cumsum([0] + n_fr)
        meas = [stance_events(frames.stance[rows[a:b]]) for a, b in zip(bounds[:-1], bounds[1:])]
        n_meas = dict(hs=sum(len(m[0]) for m in meas), to=sum(len(m[1]) for m in meas))
        agg = dict(hs=[], to=[], missed_hs=0, missed_to=0, spurious_hs=0, spurious_to=0, per_seed=[])
        for run in sel_runs['B']:
            fy = b_wrench(run, ds_torch, rows)[:, 1] * mass * frames.g          # vertical force in N, every frame
            ev = dict(hs=[], to=[], missed_hs=0, missed_to=0, spurious_hs=0, spurious_to=0)
            for (mh, mt), a, b in zip(meas, bounds[:-1], bounds[1:]):
                ph, pt = contact_events(fy[a:b], min_frames, PEAK_N)
                for kind, m, p in (('hs', mh, ph), ('to', mt, pt)):
                    err, miss, spur = pair_events(m, p, tol)
                    ev[kind] += [e * 1000.0 / RATE_HZ for e in err]
                    ev['missed_' + kind] += miss
                    ev['spurious_' + kind] += spur
            agg['per_seed'].append(dict(seed=run.seed, n_hs=len(ev['hs']), n_to=len(ev['to']),
                                        hs_median_abs_ms=med(np.abs(ev['hs'])), to_median_abs_ms=med(np.abs(ev['to'])),
                                        missed_hs=ev['missed_hs'], missed_to=ev['missed_to'],
                                        spurious_hs=ev['spurious_hs'], spurious_to=ev['spurious_to']))
            for k in ('hs', 'to'):
                agg[k] += ev[k]
                agg['missed_' + k] += ev['missed_' + k]
                agg['spurious_' + k] += ev['spurious_' + k]
        ns = len(sel_runs['B'])

        def block(k):
            e = np.asarray(agg[k], dtype=np.float64)
            return dict(n=int(e.size), measured=int(n_meas[k]), median_signed_ms=med(e), median_abs_ms=med(np.abs(e)),
                        p90_abs_ms=pct(np.abs(e), 90), missed=int(agg['missed_' + k]), spurious=int(agg['spurious_' + k]),
                        detection_rate=(float(e.size) / (ns * n_meas[k]) if n_meas[k] else None))

        out[sp] = dict(threshold_N=FORCE_THRESHOLD_N, peak_N=PEAK_N, min_contact_s=MIN_CONTACT_S, tolerance_ms=PAIR_TOL_MS,
                       frame_ms=1000.0 / RATE_HZ, n_seeds=ns, n_trials=len(trials), n_frames=int(rows.size),
                       heel_strike=block('hs'), toe_off=block('to'), per_seed=agg['per_seed'],
                       definition='every frame of every trial of the split (not only usable frames; Amendment D4); predicted '
                                  'Fy = w_hat[:, 1] x mass_model x g; predicted contact = run of Fy > 20 N lasting >= 0.25 s '
                                  'with a peak > 50 N and inside the trial (G3 stance rule), heel-strike = its first frame, '
                                  'toe-off = the first frame after it; measured events = starts/ends of the frames.npz stance '
                                  'runs inside the trial; one-to-one nearest pairing within +-500 ms; error = predicted - '
                                  'measured in ms; missed = unpaired measured, spurious = unpaired predicted; n, missed and '
                                  'spurious are sums over seeds, detection_rate = n / (seeds x measured)')
    return out


def s13(sel_runs, frames, data, splits, comparator, n_boot, seed):
    out = {}
    for sp in splits:
        fr_ = frames.rows(sp)
        idx, si = fr_['idx'], fr_['si']
        qd = frames.qd(idx, data.targets)
        y = data.sp[sp]['y']
        p_true = y * qd
        e2_mean, per_model = {}, {}
        for m, rs in sel_runs.items():
            e2 = np.zeros_like(p_true)
            for r in rs:
                e2 += (load_preds(r.dir, sp) * qd - p_true) ** 2
            e2 /= len(rs)
            e2_mean[m] = e2
            sse, N = subj_sse(e2, si, data.n_subj)
            per_model[m] = dict(rmse_W_per_kg=float(np.sqrt(e2.mean())), per_joint=[float(v) for v in np.sqrt(e2.mean(axis=0))],
                                ci95=bootstrap_rmse(sse, N, n_boot, seed)['ci95'],
                                power_rms_measured=[float(v) for v in np.sqrt((p_true ** 2).mean(axis=0))])
        if 'B' in e2_mean and comparator in e2_mean:
            s1, N = subj_sse(e2_mean['B'], si, data.n_subj)
            s2, _ = subj_sse(e2_mean[comparator], si, data.n_subj)
            per_model['B_vs_comparator'] = dict(comparator=comparator, **ratio_of(s1, s2, N, n_boot, seed))
        out[sp] = per_model
    out['definition'] = ('P = tau x qd per joint, qd the IK angular velocity input (qd_<joint>, rad/s) of the same frame; RMSE of '
                         'P_pred - P_meas in W/kg over usable frames, seed-averaged MSE; CI = subject bootstrap')
    return out


def s14(sel_runs, frames, data, splits):
    out = {}
    for sp in splits:
        fr_ = frames.rows(sp)
        idx = fr_['idx']
        y = data.sp[sp]['y']
        stances = [(a, b) for a, b in frames.runs_of(idx, fr_['trial'], fr_['stance']) if b - a >= MIN_STANCE_FRAMES]
        res = {'n_stances': len(stances), 'min_frames': MIN_STANCE_FRAMES}
        for m, rs in sel_runs.items():
            mag = {j: [] for j in range(3)}
            tim = {j: [] for j in range(3)}
            peak_true = {j: [] for j in range(3)}
            for r in rs:
                P = load_preds(r.dir, sp)
                for a, b in stances:
                    for j in range(3):
                        yt, pp = y[a:b, j], P[a:b, j]
                        i = int(np.argmax(np.abs(yt)))
                        s = 1.0 if yt[i] >= 0 else -1.0
                        ip = int(np.argmax(pp)) if s > 0 else int(np.argmin(pp))
                        mag[j].append(abs(pp[ip]) - abs(yt[i]))
                        tim[j].append((ip - i) * 1000.0 / RATE_HZ)
                        peak_true[j].append(abs(yt[i]))
            res[m] = dict(n_seeds=len(rs), per_joint=[dict(joint=data.targets[j],
                                                           magnitude_median_abs_Nm_per_kg=med(np.abs(mag[j])), magnitude_p90_abs=pct(np.abs(mag[j]), 90),
                                                           magnitude_median_signed=med(mag[j]),
                                                           timing_median_abs_ms=med(np.abs(tim[j])), timing_p90_abs_ms=pct(np.abs(tim[j]), 90),
                                                           timing_median_signed_ms=med(tim[j]),
                                                           measured_peak_median=med(peak_true[j])) for j in range(3)])
        out[sp] = res
    out['definition'] = ('per contiguous run of usable stance frames of one trial (>= 10 frames) and joint: measured peak = '
                         'frame of max |tau|; predicted peak = extremum of the predicted trace with the sign of the measured '
                         'peak; magnitude error = |pred| - |meas| (N m/kg), timing error = frame difference x 10 ms; pooled over seeds')
    return out


def s15(sel_runs, agg, frames, data, splits, comparator, n_boot, seed):
    out = {'comparator': comparator, 'exploratory': True}
    if 'B' not in agg or comparator not in agg:
        out['note'] = 'B or the comparator has no selected run'
        return out
    for sp in splits:
        if sp == 'val':
            continue
        groups = data.sp[sp]['groups']
        N = data.sp[sp]['N']
        sB, sC = agg['B']['sse'][sp], agg[comparator]['sse'][sp]
        cells = {}
        for gi, gname in enumerate(groups):
            if gname == 'other':
                continue
            cells[gname] = ratio_of(sB[:, :, [gi], :], sC[:, :, [gi], :], N[:, :, [gi]], n_boot, seed)
        if sp == 'test_primary':
            for inc in SD.ALL_RAMP_INCLINES:
                gs = [gi for gi, g in enumerate(groups) if g.startswith('ramp %g deg' % inc)]
                if gs:
                    cells['ramp %g deg' % inc] = ratio_of(sB[:, :, gs, :], sC[:, :, gs, :], N[:, :, gs], n_boot, seed)
        for d in ('ascent', 'descent'):
            gs = [gi for gi, g in enumerate(groups) if g.endswith(d)]
            if gs:
                cells[d] = ratio_of(sB[:, :, gs, :], sC[:, :, gs, :], N[:, :, gs], n_boot, seed)
        for st, name in ((1, 'stance'), (0, 'swing')):
            cells[name] = ratio_of(sB[:, [st], :, :], sC[:, [st], :, :], N[:, [st], :], n_boot, seed)
        # per speed from per-row errors (seed-averaged)
        fr_ = frames.rows(sp)
        y = data.sp[sp]['y']
        e2 = {}
        for m in ('B', comparator):
            e = np.zeros_like(y)
            for r in sel_runs[m]:
                e += (load_preds(r.dir, sp) - y) ** 2
            e2[m] = e / len(sel_runs[m])
        for spd in sorted(set(fr_['speed'].tolist())):
            mk = fr_['speed'] == spd
            s1, N1 = subj_sse(e2['B'][mk], fr_['si'][mk], data.n_subj)
            s2, _ = subj_sse(e2[comparator][mk], fr_['si'][mk], data.n_subj)
            cells['speed %s' % spd] = ratio_of(s1, s2, N1, n_boot, seed)
        out[sp] = cells
    out['note'] = ('ratio of pooled RMSE B / comparator (seed-averaged MSE), paired subject bootstrap, %d resamples; cells '
                   'with few frames or subjects are exploratory; %s' % (n_boot, frames.index_note))
    return out


# --------------------------------------------------------------------------------------------
def s4_curve(results_s4, sel, agg, data, splits, comparator, n_boot, seed, sizes_full):
    """Learning curve from the S4 runs (child datasets): size -> draws -> runs of the selected configs."""
    out = {'results_s4': os.path.abspath(results_s4), 'sizes': {}, 'skipped': {}}
    if not os.path.isdir(results_s4):
        out['note'] = 'no S4 results directory'
        return out
    runs = {}   # (model, size) -> {draw: run_dir}
    for p in sorted(os.listdir(results_s4)):
        d = os.path.join(results_s4, p)
        if not os.path.isdir(d):
            continue
        cp = os.path.join(d, 'config.json')
        if not os.path.exists(cp) or not os.path.exists(os.path.join(d, 'done.txt')):
            out['skipped'][p] = 'unfinished'
            continue
        with open(cp) as fh:
            cfg = json.load(fh)
        s4 = cfg.get('s4') or {}
        m = S4_RUN.match(p)
        size = int(s4.get('size', m.group(1) if m else -1))
        draw = int(s4.get('draw', m.group(2) if m else -1))
        model, cid, sd_ = cfg.get('model'), cfg.get('config_id'), int(cfg.get('seed', -1))
        if model not in sel or sel[model]['config_id'] != cid:
            out['skipped'][p] = 'not the selected config'
            continue
        if sd_ != draw:
            out['skipped'][p] = 'seed %d != draw %d' % (sd_, draw)
            continue
        ok = True
        for sp in splits:
            ip = os.path.join(d, 'idx_%s.npy' % sp)
            if not os.path.exists(ip) or not np.array_equal(np.load(ip, allow_pickle=False), data.sp[sp]['idx']):
                ok = False
        if not ok:
            out['skipped'][p] = 'idx files differ from the parent dataset'
            continue
        runs.setdefault((model, size), {})[draw] = d
    full_sizes = sizes_full
    for sp in splits:
        res = {}
        y = data.sp[sp]['y']
        si = None
        with np.load(os.path.join(data.ds, 'frames.npz'), allow_pickle=False) as fr:
            lut = np.full(max(data.subject_nums) + 1, -1, dtype=np.int64)
            for i, k in enumerate(data.subject_nums):
                lut[k] = i
            si = lut[fr['subj'].astype(np.int64)[data.sp[sp]['idx']]]
        e2_by = {}
        for (model, size), draws in sorted(runs.items()):
            e = np.zeros_like(y)
            for dr, d in sorted(draws.items()):
                e += (load_preds(d, sp) - y) ** 2
            e /= len(draws)
            e2_by[(model, size)] = e
            sse, N = subj_sse(e, si, data.n_subj)
            b = bootstrap_rmse(sse, N, n_boot, seed)
            res.setdefault(model, {})[str(size)] = dict(n_draws=len(draws), draws=sorted(draws), rmse=b['rmse'], ci95=b['ci95'],
                                                        per_draw_rmse=[float(np.sqrt(((load_preds(d, sp) - y) ** 2).mean())) for _, d in sorted(draws.items())])
        for model in agg:
            if model in EV.MODELS and model in sel:
                b = bootstrap_rmse(agg[model]['sse'][sp], data.sp[sp]['N'], n_boot, seed)
                res.setdefault(model, {})[str(full_sizes)] = dict(n_draws=len(agg[model]['seeds']), draws=agg[model]['seeds'], rmse=b['rmse'],
                                                                 ci95=b['ci95'], per_draw_rmse=agg[model]['per_seed'][sp], full_data=True)
        ratios = {}
        for (model, size), e in e2_by.items():
            if model == 'B' and (comparator, size) in e2_by:
                s1, N1 = subj_sse(e, si, data.n_subj)
                s2, _ = subj_sse(e2_by[(comparator, size)], si, data.n_subj)
                ratios[str(size)] = ratio_of(s1, s2, N1, n_boot, seed)
        if 'B' in agg and comparator in agg:
            ratios[str(full_sizes)] = ratio_of(agg['B']['sse'][sp], agg[comparator]['sse'][sp], data.sp[sp]['N'], n_boot, seed)
        base = res.get(comparator, {}).get(str(full_sizes), {}).get('rmse')
        reach = {}
        for model, by_size in res.items():
            k = None
            for size in sorted(by_size, key=int):
                lo = by_size[size]['ci95'][0]
                if base is not None and lo is not None and lo <= base:
                    k = int(size)
                    break
            reach[model] = k
        out['sizes'][sp] = dict(per_model=res, B_vs_comparator=ratios, comparator_full_data_rmse=base,
                                smallest_size_whose_ci_reaches_comparator_full_rmse=reach)
    out['definition'] = ('child datasets of 1, 2, 4 training subjects x 3 draws (s4_subsets_dim.py), the full point = the stage 1+2 '
                         'seeds on all %d training subjects; pooled RMSE of the draw-averaged MSE with a subject bootstrap CI; '
                         'B / comparator at equal size with the paired subject bootstrap' % full_sizes)
    return out


def s10_sacct(path):
    if not path:
        return {'note': 'no sacct listing given'}
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip('\n').split('|')
            if len(parts) < 2 or parts[0].lower() == 'jobid':
                continue
            rows.append(parts)
    hdr = None
    with open(path) as fh:
        first = fh.readline().rstrip('\n').split('|')
        if first and first[0].lower() == 'jobid':
            hdr = [h.strip() for h in first]
    if hdr is None:
        return {'note': 'sacct file without a JobID header line', 'n_lines': len(rows)}
    ix = {h.lower(): i for i, h in enumerate(hdr)}
    out = dict(n_rows=len(rows), jobs=[], total_energy_J=0.0, total_elapsed_s=0.0, energy_reported=False)
    for p in rows:
        jid = p[ix['jobid']]
        if '.' in jid:
            continue
        en = p[ix['consumedenergyraw']] if 'consumedenergyraw' in ix else ''
        el = p[ix['elapsedraw']] if 'elapsedraw' in ix else ''
        try:
            enf = float(en) if en not in ('', None) else 0.0
        except ValueError:
            enf = 0.0
        try:
            elf = float(el) if el else 0.0
        except ValueError:
            elf = 0.0
        out['jobs'].append(dict(job=jid, name=p[ix['jobname']] if 'jobname' in ix else None, elapsed_s=elf, energy_J=enf,
                                state=p[ix['state']] if 'state' in ix else None))
        out['total_energy_J'] += enf
        out['total_elapsed_s'] += elf
        out['energy_reported'] |= enf > 0
    out['total_energy_kWh'] = out['total_energy_J'] / 3.6e6
    if not out['energy_reported']:
        out['note'] = 'ConsumedEnergyRaw is zero or absent for every job: the partition does not report energy'
    return out


def s3_from(path, comparator):
    if not path:
        return {'note': 'no S3 latency file given'}
    with open(path) as fh:
        d = json.load(fh)
    models = d.get('models', {})
    out = dict(source=os.path.abspath(path), created=d.get('created'), environment=d.get('environment'), models={})
    for m, e in models.items():
        b = e.get('batches', {})
        out['models'][m] = dict(config_id=e.get('config_id'), method=e.get('method'), n_params=e.get('n_params'),
                                batch1_median_us=(b.get('1') or {}).get('median_us'),
                                batch1024_per_frame_us=(b.get('1024') or {}).get('per_frame_median_us'),
                                batch1024_frames_per_s=(1e6 / (b.get('1024') or {}).get('per_frame_median_us')) if (b.get('1024') or {}).get('per_frame_median_us') else None)
    c = out['models'].get(comparator)
    if c:
        for m, e in out['models'].items():
            e['ratio_batch1_vs_comparator'] = e['batch1_median_us'] / c['batch1_median_us'] if e['batch1_median_us'] and c['batch1_median_us'] else None
            e['ratio_batch1024_vs_comparator'] = e['batch1024_per_frame_us'] / c['batch1024_per_frame_us'] if e['batch1024_per_frame_us'] and c['batch1024_per_frame_us'] else None
    return out


# --------------------------------------------------------------------------------------------
def f3(x, nd=3):
    return ('%.*f' % (nd, x)) if fin(x) else 'n/a'


def ci(d):
    return '%s [%s, %s]' % (f3(d.get('ratio', d.get('rmse'))), f3(d['ci95'][0]), f3(d['ci95'][1])) if d and d.get('ci95') and fin(d['ci95'][0]) else 'n/a'


def write_md(path, R, splits):
    L = ['# Secondary outcomes (Dimitrov 2023 experiment)', '',
         'Generated %s by secondary_dim.py from %s (dataset created %s); comparator (best data-only model by validation RMSE): %s; '
         'splits: %s. Every RMSE is recomputed from the stored predictions; moments in N m/kg.' %
         (R['created'], R['results'], R['dataset_created'], R['comparator'], ', '.join(splits)), '']
    L += ['## S1 training cost and S2 size', '',
          '| model | config | seeds | train s median (range) | epochs median | train ratio vs comparator [CI over seeds] | params | peak device MB | peak RSS MB | NPAR |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for m, r in R['S1_S2'].items():
        tr = r.get('train_ratio_vs_comparator')
        L.append('| %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |' % (
            m, r['config_id'], ','.join(str(s) for s in r['seeds']), f3(r['train_seconds_median'], 1),
            '-'.join(f3(v, 1) for v in r['train_seconds_range']) if r['train_seconds_range'] else 'n/a',
            f3(r['epochs_median'], 0), ('%s [%s, %s]' % (f3(tr['ratio'], 2), f3(tr['ci95_over_seeds'][0], 2), f3(tr['ci95_over_seeds'][1], 2))) if tr else 'n/a',
            r['n_params'], f3(r['peak_device_memory_bytes_max'] / 2 ** 20, 0) if r['peak_device_memory_bytes_max'] else 'n/a',
            f3(r['peak_rss_kb_max'] / 1024, 0) if r['peak_rss_kb_max'] else 'n/a', '/'.join(r['npar'])))
    L.append('')
    s3 = R['S3']
    if s3.get('models'):
        L += ['## S3 inference latency (local, one CPU thread; %s)' % (s3.get('environment') or {}).get('cpu'), '',
              '| model | method | batch 1 us/call | batch 1024 us/frame | frames/s at 1024 | ratio batch 1 | ratio batch 1024 |', '|---|---|---|---|---|---|---|']
        for m, e in s3['models'].items():
            L.append('| %s | %s | %s | %s | %s | %s | %s |' % (m, e['method'], f3(e['batch1_median_us'], 0), f3(e['batch1024_per_frame_us'], 2),
                                                           f3(e['batch1024_frames_per_s'], 0), f3(e.get('ratio_batch1_vs_comparator'), 2),
                                                           f3(e.get('ratio_batch1024_vs_comparator'), 2)))
        L.append('')
    else:
        L += ['## S3 inference latency', '', s3.get('note', ''), '']
    s4 = R['S4']
    if s4.get('sizes'):
        for sp, d in s4['sizes'].items():
            L += ['## S4 learning curve (%s)' % sp, '', '| model | ' + ' | '.join('n=%s RMSE [CI]' % k for k in sorted({k for v in d['per_model'].values() for k in v}, key=int)) + ' | smallest n reaching comparator full RMSE |']
            sizes = sorted({k for v in d['per_model'].values() for k in v}, key=int)
            L.append('|---|' + '---|' * (len(sizes) + 1))
            for m, by in d['per_model'].items():
                L.append('| %s | ' % m + ' | '.join(ci(by[k]) if k in by else 'n/a' for k in sizes) + ' | %s |' % d['smallest_size_whose_ci_reaches_comparator_full_rmse'].get(m))
            L += ['', 'B / %s at equal size: ' % R['comparator'] + '; '.join('n=%s %s' % (k, ci(v)) for k, v in sorted(d['B_vs_comparator'].items(), key=lambda kv: int(kv[0]))), '']
        if s4.get('skipped'):
            L += ['Skipped S4 run dirs: %d (%s)' % (len(s4['skipped']), '; '.join('%s: %s' % kv for kv in list(s4['skipped'].items())[:8])), '']
    else:
        L += ['## S4 learning curve', '', s4.get('note', 'no S4 results'), '']
    tsp = [s for s in splits if s != 'val']
    L += ['## S7 seed stability and S8 shift penalty', '',
          '| model | ' + ' | '.join('%s RMSE / seed SD / cov90' % sp for sp in splits) +
          (' | ' + ' | '.join('%s/val ratio (all; val subj)' % sp for sp in tsp) if tsp else '') + ' |',
          '|---|' + '---|' * (len(splits) + len(tsp))]
    for m, o in R['S7'].items():
        cells = []
        for sp in splits:
            cov = o['coverage90'].get(sp)
            cells.append('%s / %s / %s' % (f3(R['rmse'][m][sp]), f3(o['seed_sd'].get(sp)), f3(cov['pooled'], 2) if cov else 'n/a'))
        s8 = R['S8'].get(m, {})
        for sp in splits:
            if sp != 'val':
                cells.append('%s; %s' % (f3(s8.get('ratio_%s_all_over_val' % sp), 2), f3(s8.get('ratio_%s_val_subjects' % sp), 2)))
        L.append('| %s | %s |' % (m, ' | '.join(cells)))
    L.append('')
    s9 = R['S9']
    L += ['## S9 wrench of model B against the measured plate wrench', '']
    for sp, d in s9.items():
        if sp == 'note' or not isinstance(d, dict):
            continue
        L += ['%s (%d usable frames, %d stance): RMSE in BW ' % (sp, d['n_frames'], d['n_stance_frames']) +
              ', '.join('%s %s' % (c, f3(v)) for c, v in zip(d['components'], d['rmse_bw'])) +
              '; stance only ' + ', '.join('%s' % f3(v) for v in d['rmse_bw_stance']) +
              '; constant-wrench reference ' + ', '.join('%s' % f3(v) for v in d['rmse_bw_constant_reference']), '']
    L += ['## S12 contact timing from the vertical force (model B)', '']
    for sp, d in R['S12'].items():
        if sp == 'note' or not isinstance(d, dict):
            continue
        if 'note' in d:
            L.append('%s: %s' % (sp, d['note']))
            continue
        L.append('%s: %d trials, %d frames (all frames), %d seeds; measured heel-strikes %d, toe-offs %d' %
                 (sp, d['n_trials'], d['n_frames'], d['n_seeds'], d['heel_strike']['measured'], d['toe_off']['measured']))
        for k in ('heel_strike', 'toe_off'):
            e = d[k]
            L.append('%s %s: paired %d (detection rate %s), median signed %s ms, median |err| %s ms, p90 %s ms, missed %d, spurious %d' %
                     (sp, k, e['n'], f3(e['detection_rate'], 2), f3(e['median_signed_ms'], 0), f3(e['median_abs_ms'], 0),
                      f3(e['p90_abs_ms'], 0), e['missed'], e['spurious']))
    L.append('')
    L += ['## S13 joint power RMSE (W/kg)', '', '| split | model | pooled [CI] | hip | knee | ankle |', '|---|---|---|---|---|---|']
    for sp, d in R['S13'].items():
        if sp == 'definition':
            continue
        for m, e in d.items():
            if m == 'B_vs_comparator':
                L.append('| %s | B / %s | %s | | | |' % (sp, e['comparator'], ci(e)))
            else:
                L.append('| %s | %s | %s [%s, %s] | %s | %s | %s |' % (sp, m, f3(e['rmse_W_per_kg']), f3(e['ci95'][0]), f3(e['ci95'][1]), *[f3(v) for v in e['per_joint']]))
    L.append('')
    L += ['## S14 peak sagittal moment per stance', '', '| split | model | joint | abs magnitude error median / p90 (N m/kg) | signed median | abs timing error median / p90 (ms) | measured peak median |', '|---|---|---|---|---|---|---|']
    for sp, d in R['S14'].items():
        if sp == 'definition':
            continue
        for m, e in d.items():
            if m in ('n_stances', 'min_frames'):
                continue
            for j in e['per_joint']:
                L.append('| %s (%d stances) | %s | %s | %s / %s | %s | %s / %s | %s |' % (sp, d['n_stances'], m, j['joint'], f3(j['magnitude_median_abs_Nm_per_kg']),
                                                                                  f3(j['magnitude_p90_abs']), f3(j['magnitude_median_signed']),
                                                                                  f3(j['timing_median_abs_ms'], 0), f3(j['timing_p90_abs_ms'], 0), f3(j['measured_peak_median'])))
    L.append('')
    L += ['## S15 breakdown of the primary ratio (B / %s), exploratory' % R['comparator'], '']
    for sp, d in R['S15'].items():
        if not isinstance(d, dict) or sp in ('comparator',):
            continue
        L += ['| %s cell | ratio [CI] | subjects | frames |' % sp, '|---|---|---|---|']
        for name, c in d.items():
            L.append('| %s | %s | %s | %s |' % (name, ci(c), c.get('n_subjects'), c.get('n_frames')))
        L.append('')
    s10 = R['S10']
    L += ['## S10 energy', '', s10.get('note') or 'total %.0f J (%.3f kWh) over %d jobs, elapsed %.0f s' % (s10.get('total_energy_J', 0), s10.get('total_energy_kWh', 0), len(s10.get('jobs', [])), s10.get('total_elapsed_s', 0)), '']
    L += ['## Not computed here', '', 'S5 adaptation (deferred, no protocol); S6 physical-consistency residual (not defined for this dataset); S11 development cost (report).', '']
    L += ['## Notes', ''] + ['- ' + n for n in R['notes']] + ['']
    text = '\n'.join(L)
    bad = EV.check_wording(text)
    if bad:
        text += '\nWORDING WARNINGS: %s\n' % bad
    with open(path, 'w') as fh:
        fh.write(text)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--results', required=True)
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--selection', required=True)
    ap.add_argument('--out', required=True, help='output directory (secondary.json, secondary.md)')
    ap.add_argument('--results-s4', default=None)
    ap.add_argument('--s3', default=None)
    ap.add_argument('--sacct', default=None)
    ap.add_argument('--index', default=None, help='raw_npz/index.csv for the speed per trial (default from meta.source.npz_root)')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--splits', default='val,test_primary,test_secondary')
    ap.add_argument('--tcn-impl', default='gemm')
    args = ap.parse_args(argv)
    EV.TCN_IMPL_REQUIRED = None if args.tcn_impl == 'any' else args.tcn_impl
    splits = [s for s in args.splits.split(',') if s]
    for s in splits:
        if s not in EV.SPLITS:
            raise SystemExit('unknown split %r' % s)
    notes = []
    data = EV.Data(args.dataset)
    index_csv = args.index or os.path.join((data.meta.get('source') or {}).get('npz_root', ''), 'index.csv')
    frames = Frames(data, index_csv)
    notes.append(frames.index_note)
    import data_loading as DL
    ds_torch = DL.load_dataset(args.dataset)
    runs = [EV.load_run(p, data) for p in EV.find_run_dirs(args.results)]
    sel_override = MC.load_selection(args.selection)
    sel, sel_notes, sel_errors = EV.select_configs(runs, sel_override)
    if sel_errors:
        for e in sel_errors:
            print('ERROR: selection disagrees with the seed-0 validation rule: %s' % e)
        return 2
    notes += sel_notes
    agg, agg_notes = EV.model_aggregates(runs, sel, data)
    notes += agg_notes
    agg = {m: a for m, a in agg.items() if m != 'oracle'}
    vp = {m: EV.rmse(agg[m]['sse']['val'], data.sp['val']['N']) for m in agg if m in EV.MODELS}
    comparator = EV._best(EV.DATA_ONLY_POOL, vp)
    sel_runs = {}
    for m, a in agg.items():
        if m == 'oracle':
            continue
        rs = [r for r in runs if r.ok and r.name in a['runs']]
        rs.sort(key=lambda r: r.seed)
        sel_runs[m] = rs
    print('%d runs, %d usable; selected %s; comparator %s' % (len(runs), sum(r.ok for r in runs),
                                                           {m: a['config_id'] for m, a in agg.items()}, comparator), flush=True)
    R = dict(created=now(), results=os.path.abspath(args.results), dataset=data.ds, dataset_created=data.meta.get('created'),
             selection=os.path.abspath(args.selection), splits=splits, comparator=comparator, n_boot=args.n_boot, seed=args.seed,
             selected={m: dict(config_id=a['config_id'], seeds=a['seeds'], runs=a['runs']) for m, a in agg.items()},
             rmse={m: {sp: EV.rmse(a['sse'][sp], data.sp[sp]['N']) for sp in splits} for m, a in agg.items()}, notes=notes)
    print('S1/S2', flush=True)
    R['S1_S2'] = s1_s2(sel_runs, comparator, args.n_boot, args.seed)
    R['S3'] = s3_from(args.s3, comparator)
    print('S7/S8', flush=True)
    R['S7'] = s7(sel_runs, agg, data, splits)
    R['S8'] = s8(agg, data, splits)
    print('S9/S12', flush=True)
    R['S9'] = s9(sel_runs, frames, data, ds_torch, splits)
    R['S12'] = s12(sel_runs, frames, data, ds_torch, splits)
    print('S13', flush=True)
    R['S13'] = s13(sel_runs, frames, data, splits, comparator, args.n_boot, args.seed)
    print('S14', flush=True)
    R['S14'] = s14(sel_runs, frames, data, splits)
    print('S15', flush=True)
    R['S15'] = s15(sel_runs, agg, frames, data, splits, comparator, args.n_boot, args.seed)
    print('S4', flush=True)
    n_train_subj = len([s for s in data.subject_nums if s not in SD.VAL_SUBJECTS])
    R['S4'] = s4_curve(args.results_s4, sel, agg, data, splits, comparator, args.n_boot, args.seed, n_train_subj) if args.results_s4 \
        else {'note': 'no --results-s4 given'}
    R['S10'] = s10_sacct(args.sacct)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'secondary.json'), 'w') as fh:
        json.dump(EV._jsonable(R), fh, indent=1)
    bad = write_md(os.path.join(args.out, 'secondary.md'), EV._jsonable(R), splits)
    print('wrote %s/secondary.json and secondary.md%s' % (args.out, ('; WORDING WARNINGS %s' % bad) if bad else ''))
    return 0


if __name__ == '__main__':
    sys.exit(main())
