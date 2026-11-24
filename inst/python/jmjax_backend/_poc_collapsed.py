"""PROOF OF CONCEPT, NOT A PACKAGE FEATURE (Milestone 2 stress test, arm K).

The collapsed parameterization of the theory note v2, for ONE nonlinear
marker whose r subject parameters all have random effects (Zsel = I),
DIAGONAL random effects (SDs possibly by group: L_g = diag(S_g)), and a
Weibull baseline.

With a diagonal L the columns of the random effects are independent, so a
separate basis per parameter is exact and still localizes (JSS draft,
Proposition 1(ii), column by column). Parameter j has its own design X_j
(N x k_j, e.g. (1, arm) for ks and kg, (1) for bsld), Q_j = orth(X_j),
X_j = Q_j R_j, Householder completion H_j = [Q_j, Q_j_perp], and its own
groups: the SD groups when its SD differs by group, a single group
otherwise (then no closure condition arises). When span(Q_j) is closed
under that column's group indicators D_g,

    psi_j = Q_j C_j + sum_g D_g Q_j_perp v_j S_gj          (N)
    C_j   = R_j B_j + sum_g (Q_j' D_g Q_j) u_j S_gj         (k_j)
    C_j | S ~ N(R_j m_j, R_j diag(s_j^2) R_j' + sum_g S_gj^2 Q_j' D_g Q_j)

with m_j, s_j the prior means and SDs of parameter j's coefficients. The
sampler sees every C_j, v_j, the SDs and the other parameters; only the
fixed-effect directions of each column are collapsed (bsld collapses its
intercept direction only; its arm direction stays a non-centred coordinate
in v). The likelihood depends on (B, b) only through psi, so this is the
unrotated model with each column's beta / u split integrated out; B is
drawn afterwards from its Gaussian conditional given C and the SDs.
Exactness check in the benchmark: B from this arm agrees with the
unrotated arm within MCSE.
"""
import time

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

from .absorbable import _householder_reflectors, _apply_reflectors
from . import nonlinear as _nl
from .multi_model import _prep_nl, _map_init


def _setup(bd):
    bd = dict(bd)
    ctl = dict(bd.get("control") or {})
    N = int(np.asarray(bd["T_surv"]).shape[0])
    t_quad = np.asarray(bd["t_quad"], float).reshape(N, -1)
    specs, data = _prep_nl(bd.get("nl_specs"), bd.get("nl_data"), bd["T_surv"], t_quad)
    if len(specs) != 1 or (bd.get("X") is not None and np.asarray(bd["X"]).size > 0):
        raise ValueError("collapsed PoC: exactly one nonlinear marker and no linear ones")
    sp, d = specs[0], data[0]
    if str(ctl.get("baseline_hazard")) != "weibull":
        raise ValueError("collapsed PoC: Weibull baseline only")
    if str(ctl.get("re_structure")) != "diagonal":
        raise ValueError("collapsed PoC: re_structure = 'diagonal' only")
    Xpsi, Zsel = d["Xpsi"], d["Zsel"]
    r, p = Xpsi.shape[1], Xpsi.shape[2]
    if Zsel.shape != (r, r) or not np.allclose(Zsel, np.eye(r)):
        raise ValueError("collapsed PoC: a random effect on every parameter (Zsel = I)")
    grp = (np.asarray(bd["re_group"], int).reshape(-1) if bd.get("re_group") is not None
           else np.zeros(N, int))
    G = int(grp.max()) + 1
    gcols = [int(v) for v in np.atleast_1d(bd["re_group_cols"])] if G > 1 else []
    bm = np.asarray(ctl["beta_prior_mean"], float).reshape(-1)
    bs = np.asarray(ctl["beta_prior_sd"], float).reshape(-1)
    cols = []
    worst = 0.0
    for j in range(r):
        idx = [pi for pi in range(p) if np.abs(Xpsi[:, j, pi]).max() > 0]
        for pi in idx:
            if any(np.abs(Xpsi[:, jj, pi]).max() > 0 for jj in range(r) if jj != j):
                raise ValueError("collapsed PoC: each coefficient on exactly one parameter")
        Xj = Xpsi[:, j, idx]
        kj = Xj.shape[1]
        if kj == 0 or np.linalg.matrix_rank(Xj) < kj:
            raise ValueError("collapsed PoC: parameter %d's design is empty or rank deficient" % j)
        Qr, _ = np.linalg.qr(Xj)
        Vh = _householder_reflectors(Qr)
        Qh = _apply_reflectors(Vh, np.vstack([np.eye(kj), np.zeros((N - kj, kj))]))
        Rj = Qh.T @ Xj
        gj = grp if j in gcols else np.zeros(N, int)          # this column's SD groups
        Gj = int(gj.max()) + 1
        M = np.zeros((G, kj, kj))                              # indexed by the SD-table row
        if Gj == 1:
            M[0] = np.eye(kj)
        else:
            for g in range(G):
                M[g] = Qh.T @ (Qh * (gj == g)[:, None])
                worst = max(worst, float(np.abs(Qh * (gj == g)[:, None] - Qh @ M[g]).max()))
        cols.append(dict(idx=idx, k=kj, Qh=Qh, Vh=Vh, R=Rj, M=M, m=bm[idx], v=bs[idx] ** 2,
                         grouped=(Gj > 1)))
    if worst > 1e-8:
        raise ValueError("collapsed PoC: a column's span(Q_j) is not closed under its group "
                         "indicators (residual %.1e)" % worst)
    W_surv = bd.get("W_surv")
    return dict(N=N, r=r, p=p, sp=sp, d=d, t_quad=t_quad, cols=cols, grp=grp, G=G,
                gcols=gcols, closure=worst,
                T=np.asarray(bd["T_surv"], float).reshape(-1),
                event=np.asarray(bd["event"], float).reshape(-1),
                gk=np.asarray(bd["gk_weights"], float).reshape(-1),
                W_surv=None if W_surv is None else np.asarray(W_surv, float),
                se_hn=np.atleast_1d(np.asarray(ctl["sigma_e_hn_scale"], float)),
                sb_hn=np.atleast_1d(np.asarray(ctl["sigma_b_hn_scale"], float)),
                a_sd=float(ctl.get("alpha_prior_sd", 2.0)),
                g_sd=float(ctl.get("gamma_prior_sd", 2.0)))


def _model_factory(S_):
    r, N, G = S_["r"], S_["N"], S_["G"]
    sp, d = S_["sp"], S_["d"]
    cols = [{kk: (jnp.asarray(v) if isinstance(v, np.ndarray) else v) for kk, v in c.items()}
            for c in S_["cols"]]
    grp = jnp.asarray(S_["grp"]); gcols = jnp.asarray(S_["gcols"], dtype=int)
    T, ev, tq, gk = (jnp.asarray(S_[n]) for n in ("T", "event", "t_quad", "gk"))
    Ws = None if S_["W_surv"] is None else jnp.asarray(S_["W_surv"])
    dj = {kk: jnp.asarray(v) for kk, v in d.items()}
    C_n = len(sp["forms"])

    def model():
        sigma_e = numpyro.sample("sigma_e", dist.HalfNormal(jnp.asarray(S_["se_hn"])))
        alpha = numpyro.sample("alpha", dist.Normal(0.0, S_["a_sd"]).expand([C_n]))
        gterm = 0.0
        if Ws is not None:
            gamma = numpyro.sample("gamma", dist.Normal(0.0, S_["g_sd"]).expand([Ws.shape[-1]]))
            gterm = Ws @ gamma
        log_lambda0 = numpyro.sample("log_lambda0", dist.Normal(-2.0, 2.0))
        log_shape = numpyro.sample("log_shape", dist.Normal(0.0, 1.0))
        shape = jnp.exp(log_shape)
        sigma_b = numpyro.sample("sigma_b", dist.HalfNormal(jnp.asarray(S_["sb_hn"])))
        Sg = jnp.tile(sigma_b[None, :], (G, 1))
        if G > 1:
            sb_g = numpyro.sample("sigma_b_grp", dist.HalfNormal(jnp.asarray(S_["sb_hn"])[gcols])
                                  .expand([G - 1, len(S_["gcols"])]).to_event(2))
            Sg = Sg.at[1:, gcols].set(sb_g)
        psi_cols = []
        for j, c in enumerate(cols):
            kj = c["k"]
            cov = c["R"] @ jnp.diag(c["v"]) @ c["R"].T
            cov = cov + (jnp.einsum("g,gab->ab", Sg[:, j] ** 2, c["M"]) if c["grouped"]
                         else Sg[0, j] ** 2 * c["M"][0])
            Cj = numpyro.sample("C_%d" % j, dist.MultivariateNormal(c["R"] @ c["m"],
                                                                     covariance_matrix=cov))
            vj = numpyro.sample("V_%d" % j, dist.Normal(0.0, 1.0).expand([N - kj]).to_event(1))
            Yj = _apply_reflectors(c["Vh"], jnp.concatenate([jnp.zeros(kj), vj])[:, None])[:, 0]
            psi_cols.append(c["Qh"] @ Cj + Yj * Sg[grp, j])
        psi = jnp.stack(psi_cols, axis=1)                                 # [N, r]
        th = _nl.transform(psi, sp["transforms"])
        m_obs, _ = _nl.trajectory(sp["kind"], dj["t"], th[dj["subj"]])
        numpyro.factor("nl_obs", _nl.obs_loglik(sp["error"], dj["y"], m_obs,
                                                sigma_e[sp["sigma_index"]]))
        chT = jnp.stack([_nl.channel(sp["kind"], f, T, th, psi) for f in sp["forms"]])
        chQ = jnp.stack([_nl.channel(sp["kind"], f, tq, th[:, None, :], psi[:, None, :])
                         for f in sp["forms"]])
        eta_T = gterm + jnp.einsum("c,cn->n", alpha, chT)
        eta_Q = (gterm[:, None] if Ws is not None else 0.0) + jnp.einsum("c,cnk->nk", alpha, chQ)
        log_h0_T = jnp.log(shape) + (shape - 1.0) * jnp.log(T) + log_lambda0
        log_h0_Q = jnp.log(shape) + (shape - 1.0) * jnp.log(tq) + log_lambda0
        cumh = T * jnp.sum(jnp.exp(log_h0_Q + eta_Q) * gk[None, :], axis=1)
        numpyro.factor("surv", jnp.sum(ev * (log_h0_T + eta_T) - cumh))
    return model


def _draw_B(S_, raw, Sg, rng):
    """B_j | C_j, SDs: B_j ~ N(m_j, diag v_j) a priori, C_j = R_j B_j + e_j,
    e_j ~ N(0, sum_g S_gj^2 M_gj)."""
    nd = Sg.shape[0]
    beta = np.zeros((nd, S_["p"]))
    for j, c in enumerate(S_["cols"]):
        R, M, m, v = c["R"], c["M"], c["m"], c["v"]
        Sb = np.diag(v)
        Cj = np.asarray(raw["C_%d" % j], float).reshape(nd, -1)
        for s in range(nd):
            E = (np.einsum("g,gab->ab", Sg[s, :, j] ** 2, M) if c["grouped"]
                 else Sg[s, 0, j] ** 2 * M[0])
            K = Sb @ R.T @ np.linalg.inv(R @ Sb @ R.T + E)
            mean = m + K @ (Cj[s] - R @ m)
            cov = Sb - K @ R @ Sb
            cov = 0.5 * (cov + cov.T)
            w, U = np.linalg.eigh(cov)
            beta[s, c["idx"]] = mean + U @ (np.sqrt(np.maximum(w, 0.0)) * rng.standard_normal(c["k"]))
    return beta


def fit_collapsed(backend_data, num_warmup=2000, num_samples=4000, num_chains=4, seed=1,
                  target_accept_prob=None, dense_C=True):
    S_ = _setup(backend_data)
    model = _model_factory(S_)
    init, init_rep = _map_init(model, {}, int(seed), int(num_chains))
    csites = tuple("C_%d" % j for j in range(S_["r"]))
    kw = {"dense_mass": [csites]} if dense_C else {}
    if target_accept_prob is not None:
        kw["target_accept_prob"] = float(target_accept_prob)
    mcmc = MCMC(NUTS(model, **kw), num_warmup=int(num_warmup), num_samples=int(num_samples),
                num_chains=int(num_chains), progress_bar=False)
    t0 = time.perf_counter()
    mcmc.warmup(jax.random.PRNGKey(int(seed)), extra_fields=("num_steps", "diverging"),
                collect_warmup=True, init_params=init)
    xw = mcmc.get_extra_fields(group_by_chain=True)
    mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("num_steps", "diverging"))
    jax.block_until_ready(mcmc.get_samples())
    elapsed = time.perf_counter() - t0
    xs = mcmc.get_extra_fields(group_by_chain=True)
    raw = {kk: np.asarray(v) for kk, v in mcmc.get_samples(group_by_chain=False).items()}
    nd = raw["sigma_b"].shape[0]
    G, gcols = S_["G"], S_["gcols"]
    Sg = np.repeat(raw["sigma_b"][:, None, :], G, axis=1)
    if G > 1:
        Sg[:, 1:, gcols] = raw["sigma_b_grp"]
    beta = _draw_B(S_, raw, Sg, np.random.default_rng(int(seed) + 1))
    ss = np.atleast_1d(np.asarray(mcmc.last_state.adapt_state.step_size)).reshape(-1)
    out = {"beta": beta, "sigma_b": raw["sigma_b"], "sigma_e": raw["sigma_e"],
           "alpha": raw["alpha"],
           "num_steps": np.asarray(xs["num_steps"]).reshape(-1),
           "diverging": np.asarray(xs["diverging"]).reshape(-1).astype(bool),
           "n_grad_warmup": int(np.asarray(xw["num_steps"]).sum()),
           "n_grad_sampling": int(np.asarray(xs["num_steps"]).sum()),
           "n_div_warmup": int(np.asarray(xw["diverging"]).sum()),
           "step_size": [float(v) for v in ss], "sampling_time_sec": elapsed,
           "closure_residual": S_["closure"], "k": [int(c["k"]) for c in S_["cols"]],
           "init": init_rep}
    if G > 1:
        out["sigma_b_grp"] = raw["sigma_b_grp"].reshape(nd, -1)
    return out
