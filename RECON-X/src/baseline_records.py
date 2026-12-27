"""Run the submitted source unchanged and preserve every trial for inspection."""
import os, csv, runpy
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
b=runpy.run_path("reconx_sim.py")
assert len(b["kept"])==len(b["extra"])==160
assert set(b["kept"])==set(b["extra"])=={156}
assert np.isclose(b["lam"],0.1)
with open("baseline_trials.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["electrode","seed","condition","nre","correlation"])
    for key,vals in b["res"].items():
        assert len(vals)==160
        for n,(e,c) in enumerate(vals):
            i,j=divmod(n,10)
            w.writerow([i+1 if key not in ("clean","skip_clean") else 0,1000*i+j,key,e,c])
