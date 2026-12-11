"""Check mixed_models.posterior_diag (Python) against the R package posterior.

Reads the draws and the posterior::ess_bulk / ess_tail / rhat values that
dev/generality/ess_posterior.R computed for the Table 2 refit
(results_orthodont_toenail_ext_parallel*), recomputes them in Python and
prints the largest relative differences. Run from the package root with
jmjax's Python environment:
    python dev/generality/check_ess_port.py
"""
import csv
import os
import sys
import numpy as np
import numpyro

numpyro.enable_x64()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mixed_models import posterior_diag  # noqa: E402

base = os.path.join(HERE, "results_orthodont_toenail_ext_parallel")
ref = {}
with open(base + "_posterior.csv") as fh:
    for r in csv.DictReader(fh):
        ref[(r["dataset"], r["seed"], r["arm"], r["param"])] = (
            float(r["ess_bulk"]), float(r["ess_tail"]), float(r["rhat"]))
worst = [0.0, 0.0, 0.0]
n = 0
for ds in ("orthodont", "toenail"):
    path = base + f"_draws_{ds}.csv"
    if not os.path.exists(path):
        print(f"{path} not found; run mixed_models.py with GEN_SAVE_DRAWS=1 first")
        continue
    rows = {}
    with open(path) as fh:
        rd = csv.reader(fh)
        head = next(rd)
        pars = head[5:]
        for r in rd:
            rows.setdefault((r[1], r[2]), []).append(r)
    for (seed, arm), rr in rows.items():
        nc = max(int(r[3]) for r in rr)
        for j, p in enumerate(pars):
            x = np.array([float(r[5 + j]) for r in sorted(rr, key=lambda r: (int(r[3]), int(r[4])))])
            x = x.reshape(nc, -1)
            got = posterior_diag(x)
            want = ref[(ds, seed, arm, p)]
            for i in range(3):
                d = abs(got[i] - want[i]) / abs(want[i]) if i < 2 else abs(got[i] - want[i])
                worst[i] = max(worst[i], d)
            n += 1
print(f"{n} parameters compared; largest relative difference: bulk ESS {worst[0]:.2e}, "
      f"tail ESS {worst[1]:.2e}; largest absolute R-hat difference {worst[2]:.2e}")
print("(below about 1e-3 means the bar is checked with posterior's own numbers)")
