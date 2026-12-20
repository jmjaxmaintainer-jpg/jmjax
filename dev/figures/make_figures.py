"""Figures 1-3 of the methods paper (dev/notes/paper-methods-outline.md, Sec 5).

Run from the package root:   python3 dev/figures/make_figures.py
Needs only NumPy and Matplotlib; no new model fits.

  Fig 1  fig1_ridge.{pdf,png}   exact Gaussian toy (dev/theory_rotation_toy.py)
  Fig 2  fig2_gain.{pdf,png}    ESS per gradient (figS_gain_sec: per second, supplement);
                                dev/pilot_rotate_grid.csv (core q = 2 grid),
                                dev/pilot_rotate_stress.csv, dev/pilot_rotate_q1.csv
  Fig 3  fig3_alpha.{pdf,png}   numbers from vignette Section 8.1
                                (dev/alpha_missing_information.R and
                                dev/study_realdata_rotate.R output)

Every number plotted is also printed, so the figure can be checked against
the vignette tables without opening it.

JCGS REVISION (Dec 2026). The editor's rules for figures:
- every text element at least 10 pt at printed size;
- readable in black and white;
- no colour words in the captions.
So each figure is drawn at the size it is printed, and saved without
cropping or scaling: 6.4 in (the text width) for figures 1 and 2, 4.5 in for
figure 3 (S1 in the supplement). Each PNG also has a grayscale twin
(*_gray.png) for checking the black-and-white reading. Inputs for figure 2
can be pointed at the rerun's results with FIG2_CORE, FIG2_STRESS and FIG2_Q1.
FIG2_CONVERGE=<converge/fits.csv> takes the core-grid points from the runs to
convergence instead, and FIG2_Q1LONG=<study_q1_longrun.csv> the q = 1 points
from the runs where both arms met the criterion (FIG2_Q1 then only supplies
the mean visits per subject).
Needs Matplotlib 3.7 or later (legends outside a constrained layout).
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) < (3, 7):
    sys.exit("make_figures.py needs Matplotlib >= 3.7 (pip install 'matplotlib>=3.7')")

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.path.dirname(HERE)
# FIG_OUTDIR: where the figures are written (default: next to this script)
OUTF = os.environ.get("FIG_OUTDIR") or HERE
os.makedirs(OUTF, exist_ok=True)
sys.path.insert(0, DEV)
from theory_rotation_toy import design, posterior, intercept_basis  # noqa: E402

# Reference categorical palette, first three slots (validated all-pairs,
# light mode); every series also has its own marker so grayscale works.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

TEXT_WIDTH = 6.4        # in, the paper's text width
MIN_PT = 10             # the editor's minimum text size at printed size
plt.rcParams.update({
    "font.family": "DejaVu Sans",   # ships with Matplotlib: the same widths on every machine
    "mathtext.fontset": "dejavusans",
    "font.size": MIN_PT, "axes.titlesize": MIN_PT, "axes.labelsize": MIN_PT,
    "legend.fontsize": MIN_PT, "xtick.labelsize": MIN_PT, "ytick.labelsize": MIN_PT,
    "figure.titlesize": MIN_PT, "legend.title_fontsize": MIN_PT,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def _check_text(fig, name):
    """Every text element at least MIN_PT (catches a stray fontsize=)."""
    small = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_text().strip() and t.get_visible() and t.get_fontsize() < MIN_PT})
    if small:
        raise SystemExit(f"{name}: text below {MIN_PT} pt: {small}")


def save(fig, name):
    """Saved at its printed size: no bbox_inches='tight', which would crop or
    grow the page and so rescale the text when the paper includes it."""
    _check_text(fig, name)
    w, h = fig.get_size_inches()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTF, f"{name}.{ext}"))
    try:                                   # grayscale twin for the B/W check
        from PIL import Image, ImageOps
        im = Image.open(os.path.join(OUTF, f"{name}.png"))
        ImageOps.grayscale(im).save(os.path.join(OUTF, f"{name}_gray.png"))
    except Exception as e:                 # Pillow ships with Matplotlib; just in case
        print(f"  (no grayscale preview: {e})")
    print(f"  saved {name}: {w:.2f} x {h:.2f} in, all text >= {MIN_PT} pt")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
def _sym_inv_root(M):
    e, V = np.linalg.eigh(M)
    return V @ np.diag(e ** -0.5) @ V.T


def _slice(W, E):
    """2-D conditional covariance of the whitened posterior N(0, W) along
    the orthonormal directions E (columns): the contour a sampler sees
    through the mode when the other coordinates are held at theirs."""
    return np.linalg.inv(E.T @ np.linalg.inv(W) @ E)


def fig1(N=300, k=3, nmin=2, nmax=11, rho=0.3, se=0.3):
    d = design(N=N, nmin=nmin, nmax=nmax)
    g = intercept_basis(d)[0][:, 0]           # mean direction (Q0 column 1)
    sgn = np.sign(g.sum())                    # QR fixes Q0 only up to sign:
    g = sgn * g                               # orient u as +mean(b), so the
    panels = []                               # ridge shows its true (negative) sign

    # (a) unrotated, diagonal metric: u = g'b is spread over N coordinates
    S, _, _ = posterior(d, 0, 0, None, rho=rho, se=se)
    m = np.diag(S); W = S / np.sqrt(np.outer(m, m))
    e0 = np.zeros(len(m)); e0[0] = 1
    v = np.zeros(len(m)); v[4:4 + N] = g * np.sqrt(m[4:4 + N]); v /= np.linalg.norm(v)
    panels.append(("(a) unrotated, diagonal", W, np.column_stack([e0, v])))

    # (b) rotated, diagonal metric: u is one coordinate, ridge unchanged
    S, _, _ = posterior(d, 0, 0, "all", rho=rho, se=se)
    m = np.diag(S); W = S / np.sqrt(np.outer(m, m))
    E = np.zeros((len(m), 2)); E[0, 0] = 1; E[4, 1] = sgn
    panels.append(("(b) rotated, diagonal", W, E))

    # (c) rotated, dense block over (beta, U): symmetric-root whitening
    blk = list(range(4)) + list(range(4, 4 + k)) + list(range(4 + N, 4 + N + k))
    M = np.diag(m).copy(); M[np.ix_(blk, blk)] = S[np.ix_(blk, blk)]
    R = _sym_inv_root(M); W = R @ S @ R; W = 0.5 * (W + W.T)
    panels.append(("(c) rotated, dense block", W, E))

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 3.3), sharex=True, sharey=True,
                             layout="constrained")
    t = np.linspace(0, 2 * np.pi, 400)
    circ = np.vstack([np.cos(t), np.sin(t)])
    print("Figure 1  (design: visits %d-%d, N=%d, rho=%.1f, sigma_e=%.1f)" % (nmin, nmax, N, rho, se))
    for ax, (title, W, E) in zip(axes, panels):
        C = _slice(W, E)
        r = C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
        ev = np.linalg.eigvalsh(W)
        kap = ev.max() / ev.min()
        L = np.linalg.cholesky(C)
        ax.plot(circ[0] * 2, circ[1] * 2, ls=(0, (3, 3)), color=INK2, lw=0.9)
        for s, a in ((1, 1.0), (2, 0.65), (3, 0.35)):
            xy = s * L @ circ
            ax.plot(xy[0], xy[1], color=C1, alpha=a, lw=1.6)
        ax.set_aspect("equal")
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
        ax.axhline(0, color=GRID, lw=0.6, zorder=0); ax.axvline(0, color=GRID, lw=0.6, zorder=0)
        ax.set_title(f"{title}\ncorr {r:+.2f},  cond. {kap:,.0f}", loc="left", color=INK)
        print(f"  {title.replace(chr(10), ' '):38s} slice corr {r:+.4f}  "
              f"slice sds {np.sqrt(np.diag(C)).round(3)}  whitened condition number {kap:,.0f}")
    for ax in axes:
        ax.set_xlabel(r"$\beta_0$ (metric units)")
    axes[0].set_ylabel("direction $u$ (metric units)")
    fig.legend([Line2D([], [], color=C1, lw=1.6), Line2D([], [], color=INK2, lw=0.9, ls=(0, (3, 3)))],
               ["posterior slice: 1, 2, 3 sd contours", "2 sd contour, perfectly scaled target"],
               loc="outside lower center", ncol=2, frameon=False)
    save(fig, "fig1_ridge")


# ---------------------------------------------------------------- Figure 2
def _paired(path, qty, metric="grad", arm_a="A", arm_r="A_rotdense", sigma0=0.8):
    """Per design cell: the per-seed ratios rotated/unrotated of ESS per
    gradient (metric 'grad': ess_per_kgrad, warm-up included) or per second
    ('sec'), and their median - the paper's convention."""
    col = "ess_per_kgrad" if metric == "grad" else "ess_per_sec"
    rows = [r for r in csv.DictReader(open(path)) if r["quantity"] == qty]
    if rows and col not in rows[0]:
        raise KeyError(f"{path} has no column {col}: rerun dev/pilot_rotate_grid.R (jmjax >= 0.6.0)")
    by = defaultdict(dict)
    for r in rows:
        by[(r["cell"], r["seed"])][r["arm"]] = r
    cells = defaultdict(list)
    for (cell, seed), arms in by.items():
        if arm_a in arms and arm_r in arms:
            a, b = arms[arm_a], arms[arm_r]
            ratio = float(b[col]) / float(a[col])
            info = float(a["mean_visits"]) * sigma0 ** 2 / float(a["sigma_e"]) ** 2
            cells[cell].append((info, ratio))
    out = []
    for cell, v in sorted(cells.items()):
        info = np.mean([x[0] for x in v]); rs = np.array([x[1] for x in v])
        out.append((cell, info, float(np.median(rs)), rs))
    return out


def _paired_converge(path, qty, metric="grad", sigma0=0.8, sigma_e=0.3):
    """Core grid from dev/jcgs_rev_converge.R's fits.csv (runs to convergence):
    per seed, the last attempt of arms A and R (the one that met the bar);
    ESS per 1000 gradients of warm-up and sampling, or per second of the whole
    fit (compilation included, as in Table 1's per-second columns)."""
    col = {"intercept": "ess_intercept", "time": "ess_time"}[qty]
    last = {}
    for r in csv.DictReader(open(path)):
        if r["part"] != "core" or r["arm"] not in ("A", "R"):
            continue
        k = (r["design"], r["seed"], r["arm"])
        if k not in last or int(r["attempt"]) > int(last[k]["attempt"]):
            last[k] = r
    def eff(r):
        e = float(r[col])
        if metric == "grad":
            return 1000 * e / (float(r["n_grad_warmup"]) + float(r["n_grad_sampling"]))
        return e / float(r["sec"])
    cells = defaultdict(list)
    for (d, s, a), r in last.items():
        if a != "A" or (d, s, "R") not in last:
            continue
        b = last[(d, s, "R")]
        if r["meets_bar"] != "TRUE" or b["meets_bar"] != "TRUE":
            continue
        cells[d].append((float(r["mean_visits"]) * sigma0 ** 2 / sigma_e ** 2, eff(b) / eff(r)))
    return [(c, np.mean([x[0] for x in v]), float(np.median([x[1] for x in v])), np.array([x[1] for x in v]))
            for c, v in sorted(cells.items())]


def _paired_q1long(path, qty, metric="grad", visits_from=None, sigma0=0.8):
    """q = 1 from dev/study_q1_longrun.R: per cell and seed, each arm's FIRST
    run length that met the convergence criterion; only seeds where both arms
    met it. Mean visits per subject from the standard-length q = 1 grid
    (same simulator and data seeds), via visits_from."""
    # The two arms converge at very different run lengths (rotated x1 =
    # 1,000 draws per chain, unrotated x16-x32), and both pay the same 500
    # warm-up iterations; counting warm-up would charge the short run a far
    # larger share. So efficiency here is per SAMPLING gradient (draws x mean
    # leapfrog steps), and per second of sampling (time scaled by the
    # sampling share of the gradients).
    def eff(r):
        g_s = float(r["n_draws"]) * float(r["mean_num_steps"])
        e = float(r["ess"])
        if metric == "grad":
            return 1000 * e / g_s
        return e / (float(r["sec"]) * g_s / float(r["grads"]))
    rows = [r for r in csv.DictReader(open(path)) if r["quantity"] == qty]
    first = {}
    for r in rows:
        if r["converged"] != "TRUE":
            continue
        k = (r["cell"], r["seed"], r["arm"])
        if k not in first or int(r["mult"]) < int(first[k]["mult"]):
            first[k] = r
    vis = defaultdict(list)
    if visits_from and os.path.exists(visits_from):
        for r in csv.DictReader(open(visits_from)):
            v, n = r["cell"].split("_se")[0], r["cell"].split("_n")[-1]
            if float(r["sigma_e"]) == 0.3:
                vis[f"{v}_n{n}"].append(float(r["mean_visits"]))
    cells = defaultdict(list)
    for (c, s, a), r in first.items():
        if a != "A" or (c, s, "A_rotdense") not in first:
            continue
        info = np.mean(vis[c]) * sigma0 ** 2 / 0.3 ** 2 if vis[c] else float("nan")
        cells[c].append((info, eff(first[(c, s, "A_rotdense")]) / eff(r)))
    return [(c, np.mean([x[0] for x in v]), float(np.median([x[1] for x in v])), np.array([x[1] for x in v]))
            for c, v in sorted(cells.items())]


def fig2(metric="grad", name="fig2_gain"):
    """Figure 2 (metric 'grad': ESS per gradient, the method) and its
    supplement twin (metric 'sec': ESS per second, method and engine)."""
    src = {
        "core grid, q = 2": (os.environ.get("FIG2_CORE", os.path.join(DEV, "pilot_rotate_grid.csv")), C1, "o"),
        "stress grid, q = 2": (os.environ.get("FIG2_STRESS", os.path.join(DEV, "pilot_rotate_stress.csv")), C2, "s"),
        "random intercept, q = 1": (os.environ.get("FIG2_Q1", os.path.join(DEV, "pilot_rotate_q1.csv")), C3, "^"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.9), sharey=True, layout="constrained")
    what = "ESS per gradient" if metric == "grad" else "ESS per second"
    print(f"\n{name}  ({what}, rotated / unrotated; per cell: median of the per-seed ratios)")
    allr = []
    for ax, qty, title in ((axes[0], "intercept", "(a) intercept"), (axes[1], "time", "(b) time slope")):
        for lab, (path, col, mk) in src.items():
            try:
                if lab.startswith("core") and os.environ.get("FIG2_CONVERGE"):
                    cells = _paired_converge(os.environ["FIG2_CONVERGE"], qty, metric)
                elif "q = 1" in lab and os.environ.get("FIG2_Q1LONG"):
                    cells = _paired_q1long(os.environ["FIG2_Q1LONG"], qty, metric, visits_from=path)
                else:
                    cells = _paired(path, qty, metric)
            except KeyError as e:
                print(f"  skipped: {e}")
                plt.close(fig)
                return
            q1_slope = qty == "time" and "q = 1" in lab
            for cell, info, gm, rs in cells:
                ax.scatter(np.full(len(rs), info), rs, s=9, marker=mk,
                           color=col, lw=0, alpha=0.45, zorder=2)
                print(f"  {qty:9s} {lab:24s} {cell:28s} info {info:6.1f}  ratio {gm:7.2f}x  seeds {np.round(rs, 2)}")
                if not q1_slope:
                    allr.extend(rs)
            xs = [c[1] for c in cells]; ys = [c[2] for c in cells]
            ax.scatter(xs, ys, s=46, marker=mk, color="white" if q1_slope else col,
                       edgecolor=INK if not q1_slope else col, lw=0.8 if not q1_slope else 1.4, zorder=3,
                       label=lab + (" (slope not rotated)" if q1_slope else ""))
        ax.axhline(1, color=INK2, lw=0.9, ls=(0, (3, 3)), zorder=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks([10, 30, 100, 300]); ax.set_xticklabels(["10", "30", "100", "300"])
        ax.set_yticks([0.5, 1, 3, 10, 30, 100, 300])
        ax.set_yticklabels(["0.5", "1", "3", "10", "30", "100", "300"])
        ax.grid(True, which="major", axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel(r"information  $\bar n\,\sigma_0^2/\sigma_e^2$")
    axes[0].set_ylabel(f"{what}, rotated / unrotated")
    mk_ = lambda m, c, fill=True, ms=7: Line2D([], [], ls="", marker=m, ms=ms, color=c,
                                              markerfacecolor=c if fill else "white",
                                              markeredgecolor=INK if fill else c, markeredgewidth=0.8 if fill else 1.4)
    h = [mk_("o", C1), mk_("s", C2), mk_("^", C3), mk_("^", C3, fill=False),
         Line2D([], [], ls="", marker="o", ms=3.5, color=INK2, alpha=0.6)]
    l = ["core grid, q = 2", "stress grid, q = 2", "random intercept, q = 1",
         "q = 1, time slope (not rotated)", "single seed; large: median"]
    fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
    print(f"  range over rotated per-seed ratios plotted: {min(allr):.2f}x - {max(allr):.2f}x")
    save(fig, name)


# ---------------------------------------------------------------- Figure 3
# R^2 and jmjax's ESS/draw: dev/alpha_missing_information.R (long rotated
# fit, 4 chains x 5000). JMbayes2's ESS/draw: dev/study_common_ess.R, its
# draws analysed with NumPyro's estimator (3 seeds; JMbayes2's own
# estimator gives 0.035 and 0.028).
ALPHA = {  # submitted values (jmjax 0.3.0, NumPyro's ESS)
    "aids": dict(R2=0.873, R2_re=0.30, jmb=0.032, jmjax=1.05),
    "pbc2": dict(R2=0.853, R2_re=0.20, jmb=0.025, jmjax=1.72),
}
# FIG3_ALPHA=<csv> replaces them with dev/alpha_missing_information.R's output
# (columns dataset, R2, R2_re, jmb, jmjax; posterior's ESS from 0.6.0 on).
if os.environ.get("FIG3_ALPHA"):
    import csv as _csv
    with open(os.environ["FIG3_ALPHA"]) as _fh:
        for _r in _csv.DictReader(_fh):
            ALPHA[_r["dataset"]] = {k: float(_r[k]) for k in ("R2", "R2_re", "jmb", "jmjax")}


def fig3():
    """Black and white only. Method by marker - jmjax filled circle, JMbayes2
    cross, ideal at the measured R^2 open square, ideal with alpha blocked
    with the survival parameters open diamond - and the dataset by a text
    label beside each point (aids to the right, pbc2 to the left)."""
    ideal = lambda r2: (1 - r2) / (1 + r2)
    fig, ax = plt.subplots(figsize=(4.5, 4.6), layout="constrained")
    x = np.linspace(0, 0.995, 400)
    ax.plot(x, ideal(x), color=INK, lw=1.4)
    ax.text(0.22, 0.13, "ideal two-block sampler,\n" + r"$(1-R^2)/(1+R^2)$", color=INK,
            va="top", ha="left")
    ax.axhline(1, color=INK2, lw=0.9, ls=(0, (3, 3)))
    ax.text(0.01, 1.08, "independent draws", color=INK2, va="bottom")
    STY = {  # key: (marker, size, face, edge, linewidth, legend label)
        "jmjax": ("o", 46, INK, INK, 0.8, "jmjax (NUTS), measured"),
        "jmb": ("x", 52, INK2, INK2, 1.6, "JMbayes2, measured"),
        "ideal": ("s", 44, "white", INK, 1.2, "ideal two-block, at measured $R^2$"),
        "ideal_re": ("D", 40, "white", INK2, 1.2, "ideal, alpha blocked with the survival parameters"),
    }
    print("\nFigure 3  (alpha ESS per draw)")
    for ds, side in (("aids", 1), ("pbc2", -1)):
        a = ALPHA[ds]
        pts = {"jmjax": (a["R2"], a["jmjax"]), "jmb": (a["R2"], a["jmb"]),
               "ideal": (a["R2"], ideal(a["R2"])), "ideal_re": (a["R2_re"], ideal(a["R2_re"]))}
        for key, (px, py) in pts.items():
            m, sz, fc, ec, lw, lab = STY[key]
            ax.scatter([px], [py], marker=m, s=sz, c=[fc] if m != "x" else [ec],
                       edgecolors=ec if m != "x" else None, linewidths=lw, zorder=3,
                       label=lab if ds == "aids" else None)
            sd, dy = side, 0
            if key == "jmjax":                  # clear of the dashed line at 1
                dy = 5
            if key == "jmb":                    # both to the left, clear of the curve
                sd, dy = -1, (5 if ds == "aids" else -5)
            ax.annotate(ds, (px, py), xytext=(9 * sd, dy), textcoords="offset points",
                        ha="left" if sd > 0 else "right", va="center", color=INK2)
        print(f"  {ds}: R2 {a['R2']:.3f} -> ideal {ideal(a['R2']):.3f}; JMbayes2 {a['jmb']:.3f}; "
              f"jmjax {a['jmjax']:.2f}; R2(random effects only) {a['R2_re']:.2f} -> ideal {ideal(a['R2_re']):.2f}")
    ax.set_yscale("log"); ax.set_xlim(0, 1); ax.set_ylim(0.01, 3)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3]); ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel(r"$R^2$ of alpha on the other parameters")
    ax.set_ylabel("alpha ESS per draw")
    fig.legend(loc="outside lower center", ncol=1, frameon=False, handletextpad=0.4)
    save(fig, "fig3_alpha")


if __name__ == "__main__":
    fig1()
    fig2("grad", "fig2_gain")          # main text: ESS per gradient
    fig2("sec", "figS_gain_sec")       # supplement: ESS per second
    fig3()
