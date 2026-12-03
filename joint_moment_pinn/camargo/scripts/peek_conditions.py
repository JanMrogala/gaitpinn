import sys, glob, os, collections; sys.path.insert(0, "/path/to/pinn_feasibility/camargo/scripts")
import numpy as np, pandas as pd; from mcos_table import load_mat
root = sys.argv[1]; subj = os.path.basename(root)
sess = [d for d in os.listdir(root) if d != 'osimxml'][0]
for mode in ['treadmill', 'levelground', 'ramp', 'stair']:
    files = sorted(glob.glob(f"{root}/{sess}/{mode}/conditions/*.mat"))
    print(f"== {subj} {mode}: {len(files)} files")
    agg = collections.defaultdict(collections.Counter)
    for f in files:
        d = load_mat(f)
        meta = {k: v for k, v in d.items() if not isinstance(v, pd.DataFrame)}
        for k, v in meta.items():
            agg[k][str(np.asarray(v).ravel().tolist() if hasattr(v, '__len__') and not isinstance(v, str) else v)] += 1
        if f == files[0]:
            print("  first file:", os.path.basename(f), "| vars:", {k: (type(v).__name__, getattr(v, 'shape', None)) for k, v in d.items()})
            print("  meta:", meta)
            if 'speed' in d and isinstance(d['speed'], pd.DataFrame): print("  speed range:", d['speed']['Speed'].min(), d['speed']['Speed'].max(), "unique:", np.unique(d['speed']['Speed'].round(3))[:40])
    for k, c in agg.items(): print(f"  {k}: {dict(c)}")
    names = collections.Counter(os.path.basename(f).rsplit('_', 2)[0] for f in files); print("  name stems:", dict(names))
