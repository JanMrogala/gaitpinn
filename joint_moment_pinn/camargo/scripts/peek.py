import sys; sys.path.insert(0, "/path/to/pinn_feasibility/camargo/scripts")
import numpy as np, pandas as pd; from mcos_table import load_mat_tables
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
for p in sys.argv[1:]:
    for name, df in load_mat_tables(p).items():
        print(f"== {p.split('/AB06/AB06/')[-1]} [{name}] {df.shape}")
        num = df.select_dtypes("number")
        print("  dt=%.5f" % np.median(np.diff(num['Header'].values)) if 'Header' in num else "")
        desc = num.describe().loc[["min", "max"]].T
        print(desc.to_string(max_rows=60))
        obj = df.select_dtypes(exclude="number")
        for c in obj.columns: print("  ", c, df[c].astype(str).value_counts().head(12).to_dict())
