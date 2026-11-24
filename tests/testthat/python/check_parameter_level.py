"""Parameter-level absorbable directions (jmjax 0.6.0; Milestone 2 theory
note, notes/m2-theory/verify_parameter_level.py in the paper repo, ported).

    python3 check_parameter_level.py [<inst/python>]     (numpy + scipy)

Model: psi_i = X_i beta + Z b_i (r parameters, q random effects, Z a
selection matrix), theta_i = exp(psi_i), trajectory m_i(t) = f(t; theta_i),
Gaussian observations, Weibull hazard with
log h_i(t) = log h0(t) + gamma w_i + alpha log m_i(t) + eta TTG(theta_i).

Checks, each on the PACKAGE construction (absorbable._absorbable_basis_param)
and, where it says so, against the note's reference construction:
 1. Stein-Fojo, random effects on all three parameters, covariates (1, arm):
    k = 2, A = span{1, arm}, same subspace as the reference.
 2. Exact invariance of the joint log-likelihood along every generator,
    closed form and through a numerical ODE; a non-absorbable shift changes it.
 3. No random effect on log g, which has (1, age): age is not absorbable.
 4. A coefficient shared by log s and log g: its generator moves two columns.
 5. Lemma 1 under 20 random full L.
 6. 25 random parameter models (r = 2-4, q = 1-r, random selection, shared
    and parameter-specific coefficients): package == reference subspace,
    every generator satisfies (P).
 7. Several markers (a linear marker's time-grid basis and a nonlinear
    marker's parameter-level basis): the union is the sum of the two
    subspaces and Lemma 1 holds for it under a full L across markers.
 8. Random-effect SDs by group, with span(Q) extended by the indicators.
 9. The note v2's checks 6a-6c (Proposition 4) on the PACKAGE extension
    absorbable._extend_by_groups, both bases (SVD and group-blocked): the
    rule is closure of span(Q) under the group indicators, not whether the
    grouping variable is in the design. 6a: span{1, arm}, SDs by arm:
    closed, k stays 2. 6b: age on every parameter, SDs by arm: not closed,
    k 3 -> 4 and the leak vanishes. 6c: a 3-level site not in the design:
    k 2 -> 6. The blocked basis has every column inside one group.
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
from scipy.integrate import solve_ivp

_root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, os.pardir, "inst", "python")
_spec = importlib.util.spec_from_file_location(
    "jmjax_absorbable_check_param", os.path.join(_root, "jmjax_backend", "absorbable.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
basis_param = _mod._absorbable_basis_param
union_basis = _mod._union_basis
basis_joint = _mod._absorbable_basis_joint
extend_by_groups = _mod._extend_by_groups

rng = np.random.default_rng(20261118)
N = 40
arm = rng.integers(0, 2, N).astype(float)
age = rng.normal(size=N)
w = rng.normal(size=N)
T = rng.uniform(0.5, 3.0, N)
event = rng.integers(0, 2, N)
tobs = [np.sort(rng.uniform(0, Ti, rng.integers(1, 6))) for Ti in T]
y = [rng.normal(1.0, 0.3, len(t)) for t in tobs]
gl_x, gl_w = np.polynomial.legendre.leggauss(15)


def null_space(A, tol=1e-9):
    _, s, vt = np.linalg.svd(A)
    r = int((s > tol * max(1.0, s.max())).sum())
    return vt[r:].T


def orth(A, tol=1e-9):
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    return u[:, s > tol * max(1.0, s.max())]


def ref_basis(Xpsi, Z):
    """The note's reference: M stacks (I - Z Z^+) X_i; delta_i = -Z^+ X_i d."""
    Zp = np.linalg.pinv(Z)
    P = np.eye(Z.shape[0]) - Z @ Zp
    D = null_space(np.vstack([P @ X for X in Xpsi]))
    gens, cols = [], []
    for d in D.T:
        Delta = np.array([-Zp @ (X @ d) for X in Xpsi])
        gens.append((d, Delta))
        cols += list(Delta.T)
    if not cols:
        return None, gens
    return orth(np.array(cols).T), gens


def pkg(Xpsi, Z):
    Q, info = basis_param(np.asarray(Xpsi), np.asarray(Z, float))
    return Q, info["generators"], info


def same_span(A, B, tol=1e-8):
    if A is None or B is None:
        return (A is None or A.shape[1] == 0) and (B is None or B.shape[1] == 0)
    if A.shape[1] != B.shape[1]:
        return False
    return np.linalg.norm(A - B @ (B.T @ A)) < tol * max(1.0, np.sqrt(A.shape[1]))


def in_span(Q, v):
    return np.linalg.norm(v - Q @ (Q.T @ v)) < 1e-8 * max(1.0, np.linalg.norm(v))


def sf(t, th):
    b, s, g = th
    return b * (np.exp(-s * t) + np.exp(g * t) - 1.0)


def ode(t, th):
    b, s, g = th
    rhs = lambda u, z: [-s * z[0], g * z[1]]
    tt = np.atleast_1d(t)
    sol = solve_ivp(rhs, (0.0, tt.max() + 1e-12), [b, b], t_eval=tt, rtol=1e-12, atol=1e-14)
    return sol.y[0] + sol.y[1] - b


def loglik(beta, B, Xpsi, Z, traj, gam=0.3, alpha=0.5, eta=0.2, sig=0.3, shape=1.3, scale=1.5):
    ll = 0.0
    for i in range(N):
        th = np.exp(Xpsi[i] @ beta + Z @ B[i])
        ttg = np.log(th[1] / th[2]) / (th[1] + th[2])
        ll += -0.5 * np.sum((y[i] - traj(tobs[i], th)) ** 2) / sig ** 2
        u = 0.5 * T[i] * (gl_x + 1)
        lh = (np.log(shape / scale) + (shape - 1) * np.log(u / scale)
              + gam * w[i] + alpha * np.log(traj(u, th)) + eta * ttg)
        ll += -0.5 * T[i] * np.sum(gl_w * np.exp(lh)) + event[i] * lh[-1]
    return ll


def report(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return bool(ok)


ok = True
# 1. Stein-Fojo, (1, arm) on all three parameters, RE on all.
X1 = np.array([np.kron(np.eye(3), np.array([[1.0, arm[i]]])) for i in range(N)])
Z1 = np.eye(3)
Q1, g1, i1 = pkg(X1, Z1)
R1, _ = ref_basis(X1, Z1)
ok &= report(f"1. Stein-Fojo, RE on all: k = {i1['k']}, A = span{{1, arm}}, package == reference",
             Q1 is not None and Q1.shape[1] == 2 and in_span(Q1, np.ones(N))
             and in_span(Q1, arm) and same_span(Q1, R1))

# 2. Invariance along the package's generators.
beta = np.array([0.0, 0.1, np.log(0.5), 0.2, np.log(0.3), -0.1])
B = rng.normal(0, 0.3, (N, 3))
for name, traj in [("closed form", sf), ("ODE", ode)]:
    l0 = loglik(beta, B, X1, Z1, traj)
    worst = max(abs(loglik(beta + 0.7 * np.asarray(d), B + 0.7 * np.asarray(D), X1, Z1, traj) - l0)
                for d, D in g1)
    e = np.zeros(6); e[1] = 0.7
    moved = abs(loglik(beta + e, B, X1, Z1, traj) - l0)
    tol = 1e-12 if traj is sf else 1e-8
    ok &= report(f"2. invariance ({name}): max |dlogL| / |logL| = {worst / abs(l0):.1e} "
                 f"(non-absorbable shift: {moved:.1f})",
                 worst < tol * abs(l0) and moved > 1.0)

# 3. No RE on log g (covariates 1, age).
X3 = np.array([np.vstack([np.r_[1, arm[i], 0, 0, 0, 0], np.r_[0, 0, 1, arm[i], 0, 0],
                          np.r_[0, 0, 0, 0, 1, age[i]]]) for i in range(N)])
Z3 = np.eye(3)[:, :2]
Q3, g3, _ = pkg(X3, Z3)
R3, _ = ref_basis(X3, Z3)
ok &= report(f"3. no RE on log g: k = {Q3.shape[1]}, age not absorbable",
             Q3.shape[1] == 2 and in_span(Q3, arm) and not in_span(Q3, age) and same_span(Q3, R3))

# 4. Shared arm coefficient on log s and log g.
X4 = np.array([[[1, 0, 0, 0], [0, 1, 0, arm[i]], [0, 0, 1, arm[i]]] for i in range(N)], float)
Q4, g4, _ = pkg(X4, Z1)
shared = [np.asarray(D) for d, D in g4 if abs(np.asarray(d)[3]) > 1e-8]
# The witness space mixes coordinates; the shared column's direction is the
# one with d_3 != 0 after removing the intercept directions.
ok &= report(f"4. shared coefficient: k = {Q4.shape[1]}, a generator moves two columns",
             Q4.shape[1] == 2 and len(shared) > 0
             and any((np.abs(D) > 1e-12).any(axis=0).sum() >= 2 for D in shared)
             and same_span(Q4, ref_basis(X4, Z1)[0]))

# 5. Lemma 1 under random full L.
leak = 0.0
for _ in range(20):
    A = rng.normal(size=(3, 3)); L = np.linalg.cholesky(A @ A.T + 0.1 * np.eye(3))
    for Q, gens in [(Q1, g1), (Q4, g4)]:
        for d, D in gens:
            S = np.asarray(D) @ np.linalg.inv(L.T)
            leak = max(leak, np.linalg.norm(S - Q @ (Q.T @ S)))
    Lq = L[:2, :2]
    for d, D in g3:
        S = np.asarray(D) @ np.linalg.inv(Lq.T)
        leak = max(leak, np.linalg.norm(S - Q3 @ (Q3.T @ S)))
ok &= report(f"5. Lemma 1 localization (20 random L): max leak {leak:.1e}", leak < 1e-10)

# 6. Random parameter models.
n_ok, worst_viol = 0, 0.0
for rep in range(25):
    r = int(rng.integers(2, 5)); q = int(rng.integers(1, r + 1))
    sel = np.sort(rng.choice(r, q, replace=False))
    Z = np.zeros((r, q)); Z[sel, np.arange(q)] = 1.0
    covs = np.column_stack([np.ones(N), arm, age, rng.normal(size=N)])
    blocks = []
    for k in range(r):
        m = int(rng.integers(1, 4))
        blocks.append(sorted(rng.choice(4, m, replace=False).tolist()))
    # one shared coefficient (covariate 'arm') across two random parameters, sometimes
    share = rep % 3 == 0 and r >= 2
    cols = sum(len(b) for b in blocks) + (1 if share else 0)
    Xr = np.zeros((N, r, cols)); c = 0
    for k, bl in enumerate(blocks):
        for j in bl:
            Xr[:, k, c] = covs[:, j]; c += 1
    if share:
        ks = rng.choice(r, 2, replace=False)
        Xr[:, ks[0], c] = arm; Xr[:, ks[1], c] = arm
    Qp, gp, ip = pkg(Xr, Z)
    Rr, _ = ref_basis(list(Xr), Z)
    worst_viol = max(worst_viol, ip["max_violation"])
    n_ok += same_span(Qp, Rr)
ok &= report(f"6. 25 random parameter models: package == reference in {n_ok}; "
             f"max (P) violation {worst_viol:.1e}", n_ok == 25 and worst_viol < 1e-10)

# 7. A linear marker (y ~ time + age, RE ~ time) and an SF marker ((1, arm)
#    on all three parameters), stacked: the union of the two bases, and
#    Lemma 1 for it under a random full 5 x 5 L.
n_obs = np.array([len(t) for t in tobs])
mo = int(n_obs.max())
Xl = np.zeros((N, mo, 3)); Zl = np.zeros((N, mo, 2))
for i in range(N):
    t = tobs[i]
    Xl[i, :len(t)] = np.column_stack([np.ones(len(t)), t, np.full(len(t), age[i])])
    Zl[i, :len(t)] = np.column_stack([np.ones(len(t)), t])
XS = np.column_stack([np.ones(N), T, age]); ZS = np.column_stack([np.ones(N), T])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    Ql, il = basis_joint(Xl, Zl, n_obs, XS, ZS)
Qu = union_basis([Ql, Q1])
expect = orth(np.column_stack([np.ones(N), age, arm]))
leak7 = 0.0
gens7 = [(np.r_[np.asarray(d), np.zeros(6)], np.column_stack([np.asarray(D), np.zeros((N, 3))]))
         for d, D in il["generators"]] + \
        [(np.r_[np.zeros(3), np.asarray(d)], np.column_stack([np.zeros((N, 2)), np.asarray(D)]))
         for d, D in g1]
for _ in range(20):
    A = rng.normal(size=(5, 5)); L = np.linalg.cholesky(A @ A.T + 0.1 * np.eye(5))
    for d, D in gens7:
        S = D @ np.linalg.inv(L.T)
        leak7 = max(leak7, np.linalg.norm(S - Qu @ (Qu.T @ S)))
ok &= report(f"7. linear + Stein-Fojo markers: k = {Qu.shape[1]} (span{{1, age, arm}}), "
             f"Lemma 1 leak {leak7:.1e}",
             Qu.shape[1] == 3 and same_span(Qu, expect) and leak7 < 1e-10)

# 8. Random-effect SDs that differ by subject group (jmpost: by arm). The
#    standardized shift of subject i is delta_i' L_g(i)^{-T}: Lemma 1 holds
#    for span(Q) when the group indicators lie in it (groups = arm), and for
#    the basis extended by the indicators otherwise (groups = study).
study = rng.integers(0, 3, N)
def leak_g(Q, groups, gens):
    w = 0.0
    for _ in range(20):
        Ls = {g: np.linalg.cholesky((lambda A: A @ A.T + 0.1 * np.eye(3))(rng.normal(size=(3, 3))))
              for g in np.unique(groups)}
        for d, D in gens:
            S = np.array([np.asarray(D)[i] @ np.linalg.inv(Ls[groups[i]].T) for i in range(N)])
            w = max(w, np.linalg.norm(S - Q @ (Q.T @ S)))
    return w
l_arm = leak_g(Q1, arm.astype(int), g1)
l_study = leak_g(Q1, study, g1)
Qx = union_basis([Q1[:, [j]] * (study == g)[:, None] for j in range(Q1.shape[1]) for g in range(3)])
l_ext = leak_g(Qx, study, g1)
ok &= report(f"8. SDs by group: by arm leak {l_arm:.1e}; by study {l_study:.1e} with span(Q), "
             f"{l_ext:.1e} with the extended basis (k = {Qx.shape[1]})",
             l_arm < 1e-10 and l_study > 1e-3 and l_ext < 1e-10 and Qx.shape[1] == 6)

# 9. Note v2, checks 6a-6c, on the package's extension (both bases).
def rand_L(qd):
    A = rng.normal(size=(qd, qd))
    return np.linalg.cholesky(A @ A.T + 0.1 * np.eye(qd))

def leak_fixed(Q, gens, groups, Ls):
    worst = 0.0
    for d, D in gens:
        S = np.vstack([np.asarray(D)[i] @ np.linalg.inv(Ls[groups[i]].T) for i in range(N)])
        worst = max(worst, np.linalg.norm(S - Q @ (Q.T @ S)))
    return worst

def one_group_per_column(Q, groups, cg):
    return all(np.abs(Q[groups != cg[c], c]).max(initial=0.0) < 1e-12 for c in range(Q.shape[1]))

g_arm = arm.astype(int)
L_arm = [rand_L(3), rand_L(3)]
res9 = []
for blocked in (False, True):
    Qa, cga = extend_by_groups(Q1, g_arm, blocked=blocked)              # 6a
    X6 = np.array([np.kron(np.eye(3), np.array([[1.0, arm[i], age[i]]])) for i in range(N)])
    Q6, g6, _ = pkg(X6, Z1)
    Q6e, cg6 = extend_by_groups(Q6, g_arm, blocked=blocked)              # 6b
    site = rng.integers(0, 3, N)
    L_site = [rand_L(3) for _ in range(3)]
    X6c = np.array([np.kron(np.eye(3), np.array([[1.0, w[i]]])) for i in range(N)])
    Q6c, g6c, _ = pkg(X6c, Z1)
    Q6ce, cg6c = extend_by_groups(Q6c, site, blocked=blocked)            # 6c
    c_a = Qa.shape[1] == 2 and same_span(Qa, Q1) and leak_fixed(Qa, g1, g_arm, L_arm) < 1e-10
    l6, l6e = leak_fixed(Q6, g6, g_arm, L_arm), leak_fixed(Q6e, g6, g_arm, L_arm)
    c_b = Q6.shape[1] == 3 and Q6e.shape[1] == 4 and l6 > 1e-3 and l6e < 1e-10
    l6c, l6ce = leak_fixed(Q6c, g6c, site, L_site), leak_fixed(Q6ce, g6c, site, L_site)
    c_c = Q6c.shape[1] == 2 and Q6ce.shape[1] == 6 and l6c > 1e-3 and l6ce < 1e-10
    c_blk = (not blocked) or (one_group_per_column(Qa, g_arm, cga)
                              and one_group_per_column(Q6e, g_arm, cg6)
                              and one_group_per_column(Q6ce, site, cg6c))
    ok &= report(f"9. note v2 6a-6c ({'blocked' if blocked else 'SVD'} basis): 6a k = {Qa.shape[1]}; "
                 f"6b k {Q6.shape[1]} -> {Q6e.shape[1]}, leak {l6:.2f} -> {l6e:.1e}; "
                 f"6c k {Q6c.shape[1]} -> {Q6ce.shape[1]}, leak {l6c:.2f} -> {l6ce:.1e}",
                 c_a and c_b and c_c and c_blk)

print("ALL PASS" if ok else "SOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
