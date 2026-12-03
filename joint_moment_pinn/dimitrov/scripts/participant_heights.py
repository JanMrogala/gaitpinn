"""Read Participant_Information (Age, Sex, Weight, Height) from the per-participant MAT files. Read-only.
Usage: python3 -I -B dimitrov/scripts/participant_heights.py <extract_dir>"""
import sys, json
import numpy as np
import scipy.io
root = sys.argv[1]
out = {}
for i in range(1, 11):
    p = f'P{i:02d}'
    m = scipy.io.loadmat(f'{root}/{p}/{p}.mat', squeeze_me=True, struct_as_record=False)
    keys = [k for k in m if not k.startswith('__')]
    top = m[keys[0]]
    info = getattr(top, 'Participant_Information', None)
    if info is None:
        print(p, 'top keys', keys, [f for f in dir(top) if not f.startswith('_')][:20]); continue
    d = {}
    for f in info._fieldnames:
        v = getattr(info, f)
        d[f] = v.item() if isinstance(v, np.ndarray) and v.size == 1 else (v.tolist() if isinstance(v, np.ndarray) else v)
    out[p] = d
    print(p, {k: (repr(v)[:40]) for k, v in d.items()})
json.dump(out, open(sys.argv[2], 'w'), indent=1, default=str) if len(sys.argv) > 2 else None
