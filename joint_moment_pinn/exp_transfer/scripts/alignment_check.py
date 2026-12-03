#!/usr/bin/env python3
"""alignment_check.py - descriptive input alignment of the two datasets (exp_transfer/PRE_SPEC.md "Alignment
check"): for the 48 raw input features, mean and standard deviation over the level-ground "walk" frames of each
dataset's training split (usable frames: valid and finite Y), the standardised mean shift (mu_D - mu_C) / sd_C and
the ratio sd_D / sd_C; features with |shift| > 1 or ratio outside [0.5, 2] are flagged.  A second table gives the
same comparison for the training-split standardisation constants meta.norm (all training frames), which are the
constants T1 and T2 apply.  Inputs only; no label and no prediction is read.  Local, run before the LUMI job.

Usage: python3 -I -B alignment_check.py --camargo camargo_data/dataset_a7 --dimitrov dimitrov_data/dataset_final
                                        --out exp_transfer/results/eval_files
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, csv, datetime  # noqa: E402
import numpy as np  # noqa: E402
import evalcommon as EC  # noqa: E402

CHUNK = 1 << 20


def walk_stats(ds_dir):
    meta = EC.read_json(os.path.join(ds_dir, 'meta.json'))
    names = list(meta['feature_names'])
    labels = list(meta['labels'])
    walk_id = labels.index('walk')
    lg = int(meta['mode_codes']['levelground'])
    Y = np.load(os.path.join(ds_dir, 'Y.npy'), mmap_mode='r')
    X = np.load(os.path.join(ds_dir, 'X.npy'), mmap_mode='r')
    with np.load(os.path.join(ds_dir, 'frames.npz'), allow_pickle=False) as fr:
        split = fr['split'].astype(np.int64)
        valid = fr['valid'].astype(bool)
        mode = fr['mode'].astype(np.int64)
        label = fr['label_id'].astype(np.int64)
        subj = fr['subj'].astype(np.int64)
    n = split.size
    finite = np.zeros(n, dtype=bool)
    for a in range(0, n, CHUNK):
        finite[a:a + CHUNK] = np.isfinite(Y[a:a + CHUNK]).all(axis=1)
    mask = valid & finite & (split == 0) & (mode == lg) & (label == walk_id)
    rows = np.flatnonzero(mask)
    k = len(names)
    s1 = np.zeros(k)
    s2 = np.zeros(k)
    for a in range(0, rows.size, CHUNK):
        x = np.asarray(X[rows[a:a + CHUNK]], dtype=np.float64)
        s1 += x.sum(axis=0)
        s2 += (x * x).sum(axis=0)
    mu = s1 / rows.size
    var = np.maximum(s2 / rows.size - mu * mu, 0.0)
    sd = np.sqrt(var)
    norm = meta['norm']
    return dict(dir=os.path.abspath(ds_dir), created=meta.get('created'), feature_names=names, n_walk_frames=int(rows.size),
                n_walk_subjects=int(np.unique(subj[rows]).size), n_train_usable=int((valid & finite & (split == 0)).sum()),
                mu=mu, sd=sd, norm_mean=np.asarray(norm['mean'], dtype=np.float64), norm_std=np.asarray(norm['std'], dtype=np.float64),
                norm_definition=norm.get('definition'), norm_n_frames=norm.get('n_frames'))


def compare(names, mu_c, sd_c, mu_d, sd_d):
    rows = []
    with np.errstate(divide='ignore', invalid='ignore'):
        shift = (mu_d - mu_c) / sd_c
        ratio = sd_d / sd_c
    for i, nm in enumerate(names):
        flag = []
        if np.isfinite(shift[i]) and abs(shift[i]) > 1:
            flag.append('|shift| > 1')
        if not np.isfinite(ratio[i]) or ratio[i] < 0.5 or ratio[i] > 2:
            flag.append('sd ratio outside [0.5, 2]')
        rows.append(dict(feature=nm, mu_C=float(mu_c[i]), sd_C=float(sd_c[i]), mu_D=float(mu_d[i]), sd_D=float(sd_d[i]),
                         shift=float(shift[i]) if np.isfinite(shift[i]) else None,
                         sd_ratio=float(ratio[i]) if np.isfinite(ratio[i]) else None, flags=flag))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--camargo', default=EC.DATASETS['camargo']['dir'])
    ap.add_argument('--dimitrov', default=EC.DATASETS['dimitrov']['dir'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    C = walk_stats(a.camargo)
    D = walk_stats(a.dimitrov)
    if C['feature_names'] != D['feature_names']:
        raise SystemExit('feature_names differ between the datasets')
    names = C['feature_names']
    walk = compare(names, C['mu'], C['sd'], D['mu'], D['sd'])
    norm = compare(names, C['norm_mean'], C['norm_std'], D['norm_mean'], D['norm_std'])
    out = dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               definition=('level-ground "walk" frames of the training split (usable: valid and finite Y) of each dataset; '
                           'shift = (mu_D - mu_C) / sd_C, sd_ratio = sd_D / sd_C; flags: |shift| > 1 or sd_ratio outside [0.5, 2]. '
                           'The "norm" table compares the training-split standardisation constants meta.norm (all training '
                           'frames, all level labels; Camargo includes treadmill) that treatments T1/T2 apply.'),
               camargo={k: C[k] for k in ('dir', 'created', 'n_walk_frames', 'n_walk_subjects', 'n_train_usable', 'norm_definition', 'norm_n_frames')},
               dimitrov={k: D[k] for k in ('dir', 'created', 'n_walk_frames', 'n_walk_subjects', 'n_train_usable', 'norm_definition', 'norm_n_frames')},
               walk=walk, walk_flagged=[r['feature'] for r in walk if r['flags']],
               norm=norm, norm_flagged=[r['feature'] for r in norm if r['flags']],
               feature_names=names)
    os.makedirs(a.out, exist_ok=True)
    EC.write_json(os.path.join(a.out, 'alignment.json'), out)
    with open(os.path.join(a.out, 'alignment.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['table', 'feature', 'mu_C', 'sd_C', 'mu_D', 'sd_D', 'shift', 'sd_ratio', 'flags'])
        for tab, rows in (('walk', walk), ('norm', norm)):
            for r in rows:
                w.writerow([tab, r['feature'], r['mu_C'], r['sd_C'], r['mu_D'], r['sd_D'], r['shift'], r['sd_ratio'], '; '.join(r['flags'])])
    print(f"Camargo walk frames {C['n_walk_frames']} ({C['n_walk_subjects']} subjects), Dimitrov walk frames {D['n_walk_frames']} ({D['n_walk_subjects']} subjects)")
    print(f"walk table: {len(out['walk_flagged'])} of {len(names)} features flagged: {out['walk_flagged']}")
    print(f"norm table: {len(out['norm_flagged'])} of {len(names)} features flagged: {out['norm_flagged']}")
    for r in walk:
        if r['flags']:
            print(f"  {r['feature']:28s} shift {r['shift']:+.2f}  sd_ratio {r['sd_ratio']:.2f}  ({', '.join(r['flags'])})")
    print('written', os.path.join(a.out, 'alignment.json'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
