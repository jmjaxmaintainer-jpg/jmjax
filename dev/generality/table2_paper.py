"""dev/generality/table2_paper.py - Table 2 of the JCGS article in its own layout.

Reads results_orthodont_toenail_ext_parallel_posterior.csv (mixed_models.py,
then ess_posterior.R: posterior::ess_bulk on the saved draws) and the steps per
draw from results_orthodont_toenail_ext_parallel.csv. For each arm against the
unrotated fit U with a diagonal metric, on the same dataset and seed:
  ratio of ESS per 1000 gradients (warm-up + sampling leapfrog steps), and in
  brackets the ratio of ESS per second of sampling (compilation excluded:
  measured cost per gradient x gradients);
median over the seeds of the per-seed ratio, then the range of those medians
over the coefficients of a group. Also: steps per draw, seconds per run
(sampling; whole run with compilation) and divergences, summed over seeds.

    python dev/generality/table2_paper.py            # prints markdown and LaTeX rows
"""
import csv
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
POST = os.path.join(HERE, "results_orthodont_toenail_ext_parallel_posterior.csv")
RAW = os.path.join(HERE, "results_orthodont_toenail_ext_parallel.csv")
GROUPS = {
    "orthodont": [("intercept, subject-const.", ["intercept", "male"]),
                  ("absorbed by slope", ["age", "age:male"]),
                  ("variance comp.", ["sigma_b0", "sigma_b1", "sigma_e", "rho"])],
    "toenail": [("intercept, subject-const.", ["intercept", "trt"]),
                ("not absorbable (time, trt x time)", ["time", "trt:time"]),
                ("variance comp.", ["sigma_b0"])],
}
ARMS = [("U", "unrotated"), ("R_diag", "rotated, diagonal"), ("R", "rotated, dense block"),
        ("U_dense", "unrotated, full dense"), ("C", "centered")]

rows = list(csv.DictReader(open(POST)))
steps = {(r["dataset"], r["seed"], r["arm"]): float(r["steps_per_draw"])
         for r in csv.DictReader(open(RAW))}
fit = defaultdict(dict)      # (ds, arm, seed) -> {param: row}
for r in rows:
    fit[(r["dataset"], r["arm"], r["seed"])][r["param"]] = r


def per(r, metric):
    e = float(r["ess_bulk"])
    if metric == "grad":
        return 1000 * e / float(r["grads_total"])
    if metric == "grad_sampling":           # sampling gradients only (the submission's count)
        return 1000 * e / float(r["grads"])
    return e / float(r["sec_sampling"])


def med_ratio(ds, arm, p, metric):
    out = []
    for (d, a, s), F in fit.items():
        if d != ds or a != arm or p not in F:
            continue
        B = fit.get((ds, "U", s))
        if B and p in B:
            out.append(per(F[p], metric) / per(B[p], metric))
    return st.median(out) if out else float("nan")


def rng(v):
    lo, hi = min(v), max(v)
    return f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}--{hi:.1f}"


for ds in ("orthodont", "toenail"):
    seeds = sorted({s for (d, a, s) in fit if d == ds}, key=int)
    print(f"\n== {ds}: {len(seeds)} seeds; median of per-seed ratios to U, range over the group")
    print("| arm | " + " | ".join(g for g, _ in GROUPS[ds]) +
          " | steps/draw | sec sampling | sec whole run | div. |")
    print("|---|" + "---:|" * (len(GROUPS[ds]) + 4))
    tex = []
    for arm, lab in ARMS:
        cells = []
        for g, ps in GROUPS[ds]:
            if arm == "U":
                cells.append("1"); continue
            gg = [med_ratio(ds, arm, p, "grad") for p in ps]
            ss = [med_ratio(ds, arm, p, "sec") for p in ps]
            cells.append(f"{rng(gg)} ({rng(ss)})")
        F = [fit[(ds, arm, s)] for s in seeds if (ds, arm, s) in fit]
        one = [next(iter(x.values())) for x in F]
        stp = st.mean(steps[(ds, s, arm)] for s in seeds if (ds, s, arm) in steps)
        secs = st.mean(float(o["sec_sampling"]) for o in one)
        secw = st.mean(float(o["sec"]) for o in one)
        div = sum(int(float(o["ndiv"])) for o in one)
        print(f"| {lab} | " + " | ".join(cells) + f" | {stp:.1f} | {secs:.2f} | {secw:.1f} | {div} |")
        tex.append(f"{lab:22s}& " + " & ".join(cells) + f" & {stp:.1f} & {secs:.2f} & {secw:.1f} & {div} \\\\")
    print("\nLaTeX rows:"); print("\n".join(tex))
    print("\nFor comparison, per SAMPLING gradient only (warm-up excluded, as in the submission):")
    for arm, lab in ARMS[1:]:
        print(f"  {lab:22s} " + " | ".join(rng([med_ratio(ds, arm, p, "grad_sampling") for p in ps])
                                         for g, ps in GROUPS[ds]))
    print("  warm-up gradients / sampling gradients, median: " + ", ".join(
        f"{a} {st.median(float(next(iter(fit[(ds, a, s)].values()))['grads_warmup']) / float(next(iter(fit[(ds, a, s)].values()))['grads']) for s in seeds):.1f}"
        for a, _ in ARMS))
