"""Text readers for the Dimitrov 2023 files (untrusted data: plain text parsing only, no code executed).

read_trc(path)  -> dict(t (m,), markers {name: (m,3) float, metres}, rate, units, header)
read_sto(path)  -> dict(t (n,), cols [names without time], data (n, k) float, header {nRows, nColumns, inDegrees})
                   for OpenSim .mot and .sto files (force MOT, IK .mot, ID .sto)
force_plates(sto) -> {1: {'F': (n,3), 'P': (n,3), 'T': (n,3)}, 2: {...}}  from ground_force{k}_v*, _p*, ground_torque{k}_*
"""
import re
import numpy as np

def _to_float(tok):
    try:
        return float(tok)
    except ValueError:
        return np.nan

def read_trc(path):
    with open(path, 'r', errors='replace') as fh:
        lines = fh.read().splitlines()
    keys = lines[1].split('\t'); vals = lines[2].split('\t')
    header = {k: v for k, v in zip(keys, vals) if k}
    idx = next(i for i, l in enumerate(lines) if l.startswith('Frame#'))
    names_row = lines[idx].split('\t')
    names = [n for n in names_row[2:] if n != '']
    # data rows: after the X1 Y1 Z1 line, skipping blanks
    rows = []
    for l in lines[idx + 2:]:
        if not l.strip():
            continue
        toks = l.split('\t')
        rows.append(toks)
    nm = len(names)
    width = 2 + 3 * nm
    arr = np.full((len(rows), width), np.nan)
    for i, toks in enumerate(rows):
        toks = toks[:width]
        arr[i, :len(toks)] = [_to_float(x) for x in toks]
    t = arr[:, 1]
    units = header.get('Units', 'mm')
    scale = 0.001 if units.lower() == 'mm' else 1.0
    markers = {n: arr[:, 2 + 3 * j: 5 + 3 * j] * scale for j, n in enumerate(names)}
    return dict(t=t, frame=arr[:, 0], markers=markers, rate=float(header.get('DataRate', 'nan')),
                units=units, header=header, names=names)

def read_sto(path):
    header = {}
    with open(path, 'r', errors='replace') as fh:
        lines = fh.read().splitlines()
    k = next(i for i, l in enumerate(lines) if l.strip().lower() == 'endheader')
    for l in lines[:k]:
        m = re.match(r'\s*(\w+)\s*=\s*(.*)$', l)
        if m:
            header[m.group(1)] = m.group(2).strip()
    cols = [c for c in lines[k + 1].split('\t') if c.strip() != '']
    cols = [c.strip() for c in cols]
    rows = [l.split() for l in lines[k + 2:] if l.strip()]
    data = np.array([[_to_float(x) for x in r[:len(cols)]] for r in rows], dtype=float)
    if data.ndim != 2 or data.shape[1] != len(cols):
        raise ValueError(f'{path}: {data.shape} vs {len(cols)} columns')
    return dict(t=data[:, 0], cols=cols[1:], data=data[:, 1:], header=header, path=path)

def col(sto, name):
    return sto['data'][:, sto['cols'].index(name)]

def force_plates(sto):
    out = {}
    for k in (1, 2):
        try:
            F = np.stack([col(sto, f'ground_force{k}_v{a}') for a in 'xyz'], 1)
            P = np.stack([col(sto, f'ground_force{k}_p{a}') for a in 'xyz'], 1)
            T = np.stack([col(sto, f'ground_torque{k}_{a}') for a in 'xyz'], 1)
        except ValueError:
            continue
        out[k] = dict(F=F, P=P, T=T)
    return out

def runs(mask):
    """start/end (exclusive) indices of the True runs of a bool array."""
    m = np.asarray(mask, bool)
    if m.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)

def interp_marker(trc, name, t_new):
    x = trc['markers'][name]
    out = np.empty((t_new.size, 3))
    for a in range(3):
        v = x[:, a]
        ok = np.isfinite(v)
        if ok.sum() < 2:
            out[:, a] = np.nan
        else:
            out[:, a] = np.interp(t_new, trc['t'][ok], v[ok], left=np.nan, right=np.nan)
    return out
