"""Joint models with several longitudinal markers (jmjax 0.5.0, MCMC only).

Model, for markers k = 1..K and subjects i = 1..N:

    y_ijk = x_ijk' beta_k + z_ijk' b_ik + e_ijk,   e_ijk ~ N(0, sigma_e[k]^2)
    b_i = (b_i1, ..., b_iK) ~ N(0, Sigma),          Sigma = diag(s) R diag(s)
    h_i(t) = h0(t) exp{gamma' w_i + sum_c alpha_c m_ic(t)}

Each hazard channel c belongs to one marker and carries one functional form
of its trajectory (value, delta, area, area_avg): m_ic(t) = x_c(t)' beta +
z_c(t)' b_i, with x_c, z_c nonzero only in that marker's block. The default
covariance is full (an LKJ prior on the Q x Q correlation, which is what links
the markers); control$re_structure = "block" makes it block-diagonal over
markers (independent markers).

DATA LAYOUT. The longitudinal data are flat (one row per observation of any
marker): y [n], X [n, P] and Z [n, Q] with each row nonzero only in its
marker's block of columns, subj [n] and marker [n] indices. The hazard
channels are stacked: XS [C, N, P], ZS [C, N, Q] at the event times and
XQ [C, N, n_quad, P], ZQ [C, N, n_quad, Q] at the quadrature nodes.

ROTATION. The fixed and random effects are block-diagonal over markers with
beta stacked, so the joint absorbable construction (absorbable.py) applies
unchanged: M stacks the rows of every marker, and (T) is imposed on every
hazard channel. ONE Q spans the union over markers. With a full cross-marker
covariance the standardization (L')^{-1} mixes the columns of different
markers, so a shift only marker k can absorb appears in the other markers'
standardized columns too; Lemma 1 needs it in span(Q) there, which holds
only for the union. (Per-marker Q_k would also be valid for the
block-diagonal covariance, with a smaller dense block; the union is used in
both cases, which is valid for any L.)

SCALES. R fits the model on rescaled data (time / c, standardized
covariates) and passes the exact linear maps back to the user's scale:
beta_orig = A beta (A = beta_transform, P x P) and b_orig = B b
(B = re_transform, Q x Q, block-diagonal), so Sigma_orig = B Sigma B'. Every
reported draw is transformed before summaries and diagnostics.

PARTIAL CENTERING (control$center_absorbable = TRUE; experimental, 0.5.1).
The rotated model samples b_std = H [U; V] with U [k, Q], V [N - k, Q] iid
N(0, 1) and b = b_std L'. In (beta, U) a shift d of the fixed effects is
offset by U -> U + Q' Delta(d) (L')^{-1}, which moves with the sampled L,
so a dense metric adapted at one L mismatches as L moves. Centering only
the absorbable block samples W = U L' instead (rows ~ N(0, L L')), keeping
V non-centred: b = H [W; V L'] = Q W + Q_perp V L'. The ridge in
(beta, W) is W -> W + Q' Delta(d), free of L, so one fixed dense block over
(beta, W) fits it at every L. The prior is written on W directly (a
multivariate normal with scale_tril L), so no Jacobian term is needed; the
funnel this brings back involves only the k rows of W. Same model, same
posterior of every model quantity; only the coordinates NUTS moves in
change. Sample site: b_gen_W; dense block ("beta", "b_gen_W").
"""
import time
import warnings

import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_median
from numpyro.diagnostics import summary as numpyro_summary

from .absorbable import (_absorbable_basis_multi, _householder_reflectors,
                         _apply_reflectors, _absorbable_basis_param, _union_basis)
from . import nonlinear as _nl

RHAT_CONVERGED_THRESHOLD = 1.05


def _blockdiag_corr(L_blocks, sizes):
    """Assemble a block-diagonal Cholesky factor from per-block factors."""
    Q = int(sum(sizes))
    L = jnp.zeros((Q, Q))
    start = 0
    for Lb, s in zip(L_blocks, sizes):
        L = L.at[start:start + s, start:start + s].set(Lb)
        start += s
    return L


def build_model_multi(P, Q, n_splines, block_sizes, baseline_hazard="spline",
                      spline_prior="independent", re_structure="full",
                      beta_prior_mean=None, beta_prior_sd=None,
                      sigma_e_prior_mean=None, sigma_e_prior_shape=5.0,
                      sigma_b_prior_mean=None, sigma_b_prior_shape=5.0,
                      lkj_concentration=3.0, alpha_prior_sd=2.0,
                      gamma_prior_sd=2.0, spline_penalty_shape=5.0,
                      spline_penalty_rate=0.5, gen_reflectors=None,
                      center_absorbable=False, nl_specs=None, n_markers=None,
                      sigma_e_hn_scale=None, sigma_b_hn_scale=None, n_sigma_p=0,
                      n_groups=1, group_cols=None):
    """Return the NumPyro model for the markers: linear ones through the flat
    arrays (X, Z, ...), nonlinear ones (jmjax 0.6.0) through nl_specs
    (static, one dict per marker) and the model argument nl_data."""
    nl_specs = list(nl_specs or [])
    K = int(n_markers) if n_markers is not None else len(block_sizes)
    C_nl = int(sum(len(sp["forms"]) for sp in nl_specs))

    gcols = [int(v) for v in (group_cols or [])]
    G = int(n_groups)

    def model(y, X, Z, subj, marker, XS, ZS, XQ, ZQ, T_surv, event, t_quad,
              gk_weights, B_T, B_quad, N_sub, W_surv=None, nl_data=None, re_group=None):
        C_lin = XS.shape[0]
        C = C_lin + C_nl
        # ---- fixed effects, residual SDs, association -----------------
        if beta_prior_mean is not None:
            beta = numpyro.sample("beta", dist.Normal(jnp.asarray(beta_prior_mean),
                                                      jnp.asarray(beta_prior_sd)))
        else:
            beta = numpyro.sample("beta", dist.Normal(0.0, 5.0).expand([P]))
        if sigma_e_hn_scale is not None:
            sigma_e = numpyro.sample("sigma_e", dist.HalfNormal(jnp.asarray(sigma_e_hn_scale)))
        elif sigma_e_prior_mean is not None:
            _m = jnp.maximum(jnp.asarray(sigma_e_prior_mean), 1e-8)
            sigma_e = numpyro.sample("sigma_e", dist.Gamma(sigma_e_prior_shape,
                                                           sigma_e_prior_shape / _m))
        else:
            sigma_e = numpyro.sample("sigma_e", dist.HalfNormal(2.0).expand([K]))
        sigma_p = (numpyro.sample("sigma_p", dist.HalfNormal(0.5).expand([n_sigma_p]))
                   if n_sigma_p > 0 else None)
        alpha = numpyro.sample("alpha", dist.Normal(0.0, alpha_prior_sd).expand([C]))

        gamma_term = 0.0
        if W_surv is not None:
            gamma = numpyro.sample("gamma", dist.Normal(0.0, gamma_prior_sd)
                                   .expand([W_surv.shape[-1]]))
            gamma_term = W_surv @ gamma

        # ---- baseline hazard (same parameterizations as mcmc_model) ---
        if baseline_hazard == "weibull":
            log_lambda0 = numpyro.sample("log_lambda0", dist.Normal(-2.0, 2.0))
            log_shape = numpyro.sample("log_shape", dist.Normal(0.0, 1.0))
            shape = numpyro.deterministic("shape", jnp.exp(log_shape))
            log_h0_T = jnp.log(shape) + (shape - 1.0) * jnp.log(T_surv) + log_lambda0
            log_h0_quad = jnp.log(shape) + (shape - 1.0) * jnp.log(t_quad) + log_lambda0
        else:
            if spline_prior == "penalized":
                tau_w = numpyro.sample("tau_w", dist.Gamma(spline_penalty_shape,
                                                           spline_penalty_rate))
                sigma_w = 1.0 / jnp.sqrt(tau_w)
                W01 = numpyro.sample("W01", dist.Normal(0.0, 10.0).expand([2]))
                n_rest = n_splines - 2
                z_step = numpyro.sample("z_step", dist.Normal(0.0, 1.0).expand([n_rest]))
                s2 = jnp.cumsum(jnp.cumsum(z_step))
                k_off = jnp.arange(1, n_rest + 1)
                w_rest = W01[1] + k_off * (W01[1] - W01[0]) + sigma_w * s2
                W = numpyro.deterministic("W", jnp.concatenate([W01, w_rest]))
            else:
                W = numpyro.sample("W", dist.Normal(0.0, 3.0).expand([n_splines]))
            log_h0_T = B_T @ W
            log_h0_quad = jnp.einsum("nks,s->nk", B_quad, W)

        # ---- random effects -------------------------------------------
        if sigma_b_hn_scale is not None:
            sigma_b = numpyro.sample("sigma_b", dist.HalfNormal(jnp.asarray(sigma_b_hn_scale)))
        elif sigma_b_prior_mean is not None:
            _sm = jnp.maximum(jnp.asarray(sigma_b_prior_mean), 1e-8)
            sigma_b = numpyro.sample("sigma_b", dist.Gamma(sigma_b_prior_shape,
                                                           sigma_b_prior_shape / _sm))
        else:
            sigma_b = numpyro.sample("sigma_b", dist.HalfNormal(2.0).expand([Q]))
        if re_structure == "block":
            L_blocks = []
            sizes_nz = []
            for k, s in enumerate(block_sizes):
                if s >= 2:
                    L_blocks.append(numpyro.sample(
                        "L_corr_%d" % k, dist.LKJCholesky(s, concentration=lkj_concentration)))
                    sizes_nz.append(s)
                elif s == 1:
                    L_blocks.append(jnp.ones((1, 1)))
                    sizes_nz.append(s)
            L_corr = numpyro.deterministic("L_corr", _blockdiag_corr(L_blocks, sizes_nz))
        elif re_structure == "diagonal":
            L_corr = numpyro.deterministic("L_corr", jnp.eye(Q))
        else:
            L_corr = numpyro.sample("L_corr", dist.LKJCholesky(Q, concentration=lkj_concentration))
        L = sigma_b[:, None] * L_corr
        S_rows = None
        if G > 1:
            # Random-effect SDs that differ between subject groups (jmpost's
            # per-arm omegas): sigma_b is group 0's; sigma_b_grp holds the
            # other groups' SDs of the grouped columns. b_i = diag(S_g(i))
            # L_corr b_std_i, a common correlation. Exact under the rotation
            # (b_std rows stay iid N(0, I)); Lemma 1 needs the basis
            # extended by the group indicators (fit_nuts_multi does that).
            hn = 2.0 if sigma_b_hn_scale is None else jnp.asarray(sigma_b_hn_scale)[jnp.asarray(gcols)]
            sb_g = numpyro.sample("sigma_b_grp", dist.HalfNormal(hn).expand([G - 1, len(gcols)])
                                  .to_event(2))
            S = jnp.tile(sigma_b[None, :], (G, 1))
            S = S.at[1:, jnp.asarray(gcols)].set(sb_g)
            S_rows = S[re_group]                                  # [N, Q]
        if gen_reflectors is not None and center_absorbable:
            # b = H [W; V L'], W rows ~ N(0, L L') (centred), V iid N(0, 1)
            Vh = jnp.asarray(gen_reflectors)
            kg = int(gen_reflectors.shape[1])
            Wc = numpyro.sample("b_gen_W", dist.MultivariateNormal(
                jnp.zeros(Q), scale_tril=L).expand([kg]).to_event(1))
            Vr = numpyro.sample("b_gen_V", dist.Normal(0.0, 1.0)
                                .expand([int(gen_reflectors.shape[0]) - kg, Q]).to_event(2))
            b = numpyro.deterministic("b", _apply_reflectors(
                Vh, jnp.concatenate([Wc, Vr @ L.T], axis=0)))
        elif gen_reflectors is not None:
            Vh = jnp.asarray(gen_reflectors)
            kg = int(gen_reflectors.shape[1])
            U = numpyro.sample("b_gen_U", dist.Normal(0.0, 1.0).expand([kg, Q]).to_event(2))
            Vr = numpyro.sample("b_gen_V", dist.Normal(0.0, 1.0)
                                .expand([int(gen_reflectors.shape[0]) - kg, Q]).to_event(2))
            b_std = _apply_reflectors(Vh, jnp.concatenate([U, Vr], axis=0))
            b = numpyro.deterministic("b", b_std @ L.T if S_rows is None
                                      else (b_std @ L_corr.T) * S_rows)
        else:
            b_std = numpyro.sample("b_std", dist.Normal(0.0, 1.0).expand([N_sub, Q]).to_event(2))
            b = numpyro.deterministic("b", b_std @ L.T if S_rows is None
                                      else (b_std @ L_corr.T) * S_rows)

        # ---- longitudinal likelihood (flat over linear markers) -------
        if X.shape[0] > 0:
            mu = X @ beta + jnp.sum(Z * b[subj], axis=-1)
            numpyro.factor("y_obs", jnp.sum(dist.Normal(mu, sigma_e[marker]).log_prob(y)))

        # ---- survival likelihood --------------------------------------
        eta_T = gamma_term + 0.0 * T_surv
        eta_Q = (gamma_term[:, None] if W_surv is not None else 0.0) + 0.0 * t_quad
        if C_lin > 0:
            m_T = jnp.einsum("cnp,p->cn", XS, beta) + jnp.einsum("cnq,nq->cn", ZS, b)
            m_Q = jnp.einsum("cnkp,p->cnk", XQ, beta) + jnp.einsum("cnkq,nq->cnk", ZQ, b)
            eta_T = eta_T + jnp.einsum("c,cn->n", alpha[:C_lin], m_T)
            eta_Q = eta_Q + jnp.einsum("c,cnk->nk", alpha[:C_lin], m_Q)

        # ---- nonlinear markers ----------------------------------------
        c0 = C_lin
        Lambda_T = None
        for j, sp in enumerate(nl_specs):
            d = dict(nl_data[j])
            d["sigma"] = sigma_e[sp["sigma_index"]]
            if sp["error"] == "combined":
                d["sigma_p"] = sigma_p[sp["sigma_p_index"]]
            d["T_surv"] = T_surv; d["t_quad"] = t_quad
            nc_ = len(sp["forms"])
            hz = None
            if sp.get("cumhaz") == "ode":
                # the cumulative hazard as an extra ODE state (Weibull
                # baseline, this marker the only one; checked in fit_nuts_multi)
                hz = {"log_lambda0": log_lambda0, "shape": shape,
                      "alpha": alpha[c0:c0 + nc_],
                      "lin": gamma_term + 0.0 * T_surv}
            ll, chT, chQ, _, info = _nl.marker_terms(sp, d, beta, b, hz)
            numpyro.factor("nl_obs_%d" % j, ll)
            if info is not None:
                numpyro.deterministic("ode_fail_%d" % j, info["n_fail"])
                if "Lambda_T" in info:
                    Lambda_T = info["Lambda_T"]
            eta_T = eta_T + jnp.einsum("c,cn->n", alpha[c0:c0 + nc_], chT)
            eta_Q = eta_Q + jnp.einsum("c,cnk->nk", alpha[c0:c0 + nc_], chQ)
            c0 += nc_
        log_hazard = log_h0_T + eta_T
        if Lambda_T is not None:
            cum_hazard = Lambda_T
        else:
            cum_hazard = T_surv * jnp.sum(jnp.exp(log_h0_quad + eta_Q) * gk_weights[None, :], axis=1)
        numpyro.factor("surv_log_prob", jnp.sum(event * log_hazard - cum_hazard))

    return model


def _transform_draws(samples, A, B, block_mode, block_sizes):
    """Map internal-scale draws to the user's scale and derive rho_i_j."""
    out = {}
    beta = np.asarray(samples["beta"]) @ A.T                       # [S, P]
    b = np.einsum("snq,rq->snr", np.asarray(samples["b"]), B)      # [S, N, Q]
    s = np.asarray(samples["sigma_b"]); Lc = np.asarray(samples["L_corr"])
    L = s[:, :, None] * Lc
    Sig = np.einsum("ij,sjk,slk,ml->sim", B, L, L, B)              # B L L' B'
    sd = np.sqrt(np.einsum("sii->si", Sig))
    R = Sig / (sd[:, :, None] * sd[:, None, :])
    out["beta"] = beta; out["b"] = b; out["sigma_b"] = sd; out["R"] = R
    Q = sd.shape[1]
    block_of = np.repeat(np.arange(len(block_sizes)), block_sizes)
    pairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)
             if not block_mode or block_of[i] == block_of[j]]
    out["pairs"] = pairs
    return out


def center_absorbable_requested(control):
    return bool(control.get("center_absorbable", False))


def _prep_nl(nl_specs, nl_data, T_surv=None, t_quad=None):
    """Normalize the nonlinear-marker specs and data passed from R; for ODE
    markers also build each subject's save-time grid (ode.time_grid)."""
    from . import ode as _ode
    specs, data = [], []
    for sp, d in zip(list(nl_specs or []), list(nl_data or [])):
        sp = dict(sp)
        out = {"name": str(sp["name"]), "kind": str(sp["kind"]),
               "transforms": [str(v) for v in np.atleast_1d(sp["transforms"])],
               "params": [str(v) for v in np.atleast_1d(sp["params"])],
               "error": str(sp["error"]),
               "beta_start": int(sp["beta_start"]), "p": int(sp["p"]),
               "b_start": int(sp["b_start"]), "q": int(sp["q"]),
               "sigma_index": int(sp["sigma_index"]),
               "sigma_p_index": int(sp.get("sigma_p_index", -1)),
               "forms": [str(v) for v in np.atleast_1d(sp["forms"])],
               "ode_file": None if sp.get("ode_file") is None else str(sp["ode_file"]),
               "solver": str(sp.get("solver", "tsit5")), "rtol": float(sp.get("rtol", 1e-6)),
               "atol": float(sp.get("atol", 1e-8)), "max_steps": int(sp.get("max_steps", 4096)),
               "cumhaz": str(sp.get("cumhaz", "quadrature"))}
        d = dict(d)
        N = np.asarray(d["Xpsi"]).shape[0]
        r = len(out["params"])
        dd = {"Xpsi": np.asarray(d["Xpsi"], float).reshape(N, r, out["p"]),
              "Zsel": np.asarray(d["Zsel"], float).reshape(r, out["q"]),
              "y": np.asarray(d["y"], float).reshape(-1),
              "t": np.asarray(d["t"], float).reshape(-1),
              "subj": np.asarray(d["subj"], int).reshape(-1)}
        if d.get("u") is not None:
            dd["u"] = np.asarray(d["u"], float).reshape(N, -1, np.asarray(d["u"]).shape[-1])
        if _ode.is_ode(out["kind"]):
            if T_surv is None or t_quad is None:
                raise ValueError("ODE markers need the survival arrays")
            ts, po, pT, pQ = _ode.time_grid(dd["t"], dd["subj"], np.asarray(T_surv, float),
                                            np.asarray(t_quad, float).reshape(N, -1))
            dd.update(ts=ts, pos_obs=po, pos_T=pT, pos_Q=pQ)
        specs.append(out); data.append(dd)
    return specs, data


def _prep_linear(y, X, Z, subj, marker, XS, ZS, XQ, ZQ, N, P, Q, nq):
    """Linear-marker arrays, or empty ones when every marker is nonlinear."""
    if X is None or np.size(X) == 0:
        return (np.zeros(0), np.zeros((0, P)), np.zeros((0, Q)), np.zeros(0, int),
                np.zeros(0, int), np.zeros((0, N, P)), np.zeros((0, N, Q)),
                np.zeros((0, N, nq, P)), np.zeros((0, N, nq, Q)))
    X = np.asarray(X, float).reshape(-1, P); Z = np.asarray(Z, float).reshape(-1, Q)
    XS = np.asarray(XS, float); C = XS.shape[0] if XS.size else 0
    return (np.asarray(y, float).reshape(-1), X, Z,
            np.asarray(subj, int).reshape(-1), np.asarray(marker, int).reshape(-1),
            XS.reshape(C, N, P), np.asarray(ZS, float).reshape(C, N, Q),
            np.asarray(XQ, float).reshape(C, N, nq, P), np.asarray(ZQ, float).reshape(C, N, nq, Q))


def _map_init(model, model_kwargs, seed, num_chains, jitter=0.05, maxiter=2000):
    """Posterior mode by L-BFGS in NumPyro's unconstrained space, as the
    starting point of every chain (plus a small jitter per chain, so R-hat
    keeps its power). Nonlinear and ODE markers usually need it: a prior draw
    can start an exponential trajectory far outside the data."""
    import scipy.optimize
    from jax.flatten_util import ravel_pytree
    from numpyro.infer.util import initialize_model
    info = initialize_model(jax.random.PRNGKey(seed), model, model_kwargs=model_kwargs,
                            init_strategy=init_to_median(num_samples=15))
    flat0, unravel = ravel_pytree(info.param_info.z)
    vg = jax.jit(jax.value_and_grad(lambda f: info.potential_fn(unravel(f))))

    def fun(x):
        v, g = vg(jnp.asarray(x))
        v = float(v); g = np.asarray(g, dtype=float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e300, np.zeros_like(g)
        return v, g
    x0 = np.asarray(flat0, dtype=float)
    res = scipy.optimize.minimize(fun, x0, jac=True, method="L-BFGS-B",
                                  options={"maxiter": int(maxiter)})
    ok = bool(np.isfinite(res.fun) and res.fun < 1e299)
    x = np.asarray(res.x, float) if ok else x0
    rng = np.random.default_rng(seed)
    pts = [x + jitter * rng.standard_normal(x.shape) for _ in range(max(1, num_chains))]
    init = (jax.vmap(unravel)(jnp.asarray(np.stack(pts))) if num_chains > 1
            else unravel(jnp.asarray(pts[0])))
    return init, {"used": ok, "converged": bool(res.success), "n_iter": int(res.nit),
                  "neg_log_density": float(res.fun) if ok else None}


def _nl_param_corr(raw, specs, data):
    """Posterior correlations among each subject's parameters psi_i, per
    nonlinear marker: median and 10%/90% points over subjects, per pair.
    A strong correlation (in Stein-Fojo often ks with kg under short
    follow-up) is a ridge INSIDE the trajectory model, which the rotation
    does not touch."""
    beta = np.asarray(raw["beta"]); b = np.asarray(raw["b"])
    out = {}
    for sp, d in zip(specs, data):
        bs, p, qs, q = sp["beta_start"], sp["p"], sp["b_start"], sp["q"]
        psi = np.einsum("nrp,sp->snr", d["Xpsi"], beta[:, bs:bs + p])
        if q > 0:
            psi = psi + np.einsum("snq,rq->snr", b[:, :, qs:qs + q], d["Zsel"])
        r = psi.shape[2]
        zc = psi - psi.mean(axis=0, keepdims=True)
        sd = zc.std(axis=0)
        pairs = {}
        for i in range(r):
            for j in range(i + 1, r):
                ok = (sd[:, i] > 0) & (sd[:, j] > 0)
                if not ok.any():
                    continue
                c = (zc[:, ok, i] * zc[:, ok, j]).mean(axis=0) / (sd[ok, i] * sd[ok, j])
                pairs["%s~%s" % (sp["params"][i], sp["params"][j])] = {
                    "median": float(np.median(c)), "q10": float(np.quantile(c, 0.1)),
                    "q90": float(np.quantile(c, 0.9))}
        out[sp["name"]] = pairs
    return out


def fit_nuts_multi(y, X, Z, subj, marker, XS, ZS, XQ, ZQ, T_surv, event,
                   t_quad, gk_weights, B_T, B_quad, n_splines, block_sizes,
                   beta_names, sigma_e_names, alpha_names,
                   beta_transform=None, re_transform=None, W_surv=None,
                   control=None, nl_specs=None, nl_data=None, n_beta=None,
                   sigma_p_names=None, re_group=None, re_group_cols=None,
                   re_group_levels=None):
    """Fit the multi-marker joint model by NUTS; same result layout as
    mcmc_model.fit_nuts() (estimates, se, diagnostics, posterior_samples,
    random_effects, convergence), with every population parameter also
    stored under its own name in posterior_samples. Nonlinear markers
    (jmjax 0.6.0) come in through nl_specs / nl_data (see nonlinear.py);
    n_beta is the total number of fixed effects (needed when every marker
    is nonlinear and X is NULL)."""
    control = control or {}
    block_sizes = [int(v) for v in np.atleast_1d(block_sizes)]
    N_sub = int(np.asarray(T_surv).shape[0])
    nq = int(np.asarray(t_quad).reshape(N_sub, -1).shape[1])
    nl_specs, nl_data = _prep_nl(nl_specs, nl_data, T_surv, np.asarray(t_quad).reshape(N_sub, -1))
    P_all = int(n_beta) if n_beta is not None else int(np.asarray(X).shape[1])
    Q_all = int(sum(block_sizes))
    y, X, Z, subj, marker, XS, ZS, XQ, ZQ = _prep_linear(
        y, X, Z, subj, marker, XS, ZS, XQ, ZQ, N_sub, P_all, Q_all, nq)
    sigma_p_names = [str(v) for v in np.atleast_1d(sigma_p_names)] if sigma_p_names is not None else []
    # str(): numpy string scalars as dict keys do not convert back to R names
    beta_names = [str(v) for v in np.atleast_1d(beta_names)]
    sigma_e_names = [str(v) for v in np.atleast_1d(sigma_e_names)]
    alpha_names = [str(v) for v in np.atleast_1d(alpha_names)]
    P, Q, C = X.shape[1], Z.shape[1], XS.shape[0]
    K = len(sigma_e_names)
    G = 1; gcols = []; grp = None
    if re_group is not None:
        grp = np.asarray(re_group, int).reshape(-1)
        G = int(grp.max()) + 1
        gcols = [int(v) for v in np.atleast_1d(re_group_cols)]
        levels = [str(v) for v in np.atleast_1d(re_group_levels)]
        if center_absorbable_requested(control) and G > 1:
            raise ValueError("center_absorbable is not available with group-specific "
                             "random-effect SDs")
    if any(sp["cumhaz"] == "ode" for sp in nl_specs):
        if not (len(nl_specs) == 1 and X.shape[0] == 0
                and str(control.get("baseline_hazard", "spline")) == "weibull"):
            raise ValueError("cumhaz = 'ode' (the cumulative hazard as an ODE state) needs a "
                             "single ODE marker and the Weibull baseline")
    if sum(block_sizes) != Q:
        raise ValueError("block_sizes must sum to ncol(Z)")
    A = np.eye(P) if beta_transform is None else np.asarray(beta_transform, float).reshape(P, P)
    B = np.eye(Q) if re_transform is None else np.asarray(re_transform, float).reshape(Q, Q)
    re_structure = str(control.get("re_structure", "full"))
    if re_structure not in ("full", "block", "diagonal"):
        raise ValueError("control$re_structure must be 'full', 'block' or 'diagonal'")
    baseline_hazard = str(control.get("baseline_hazard", "spline"))
    spline_prior = str(control.get("spline_prior", "independent"))
    center_absorbable = bool(control.get("center_absorbable", False))
    if center_absorbable and control.get("rotate_absorbable", True) is False:
        raise ValueError("control$center_absorbable = TRUE needs the rotation "
                         "(rotate_absorbable = FALSE was given)")

    # ---- rotation: one Q for the union over markers ------------------
    gen_reflectors = None
    rot_report = None
    if control.get("rotate_absorbable", True) is not False:
        # Linear markers: the joint construction on their own columns (time
        # grid, Condition (S)). Nonlinear markers: the parameter-level
        # construction (no grid, no (S)). Stacked marker-specific beta and b
        # make the absorbable subspace the SUM of the markers' subspaces.
        nl_cols = set(); nl_qcols = set()
        for sp in nl_specs:
            nl_cols |= set(range(sp["beta_start"], sp["beta_start"] + sp["p"]))
            nl_qcols |= set(range(sp["b_start"], sp["b_start"] + sp["q"]))
        lc = [j for j in range(P) if j not in nl_cols]
        lq = [j for j in range(Q) if j not in nl_qcols]
        info = {"condition_s_residual": 0.0, "n_rejected_s": 0, "dim_ker_M": 0}
        Qb = None
        if X.shape[0] > 0 and lc and lq:
            Qb, info = _absorbable_basis_multi(X[:, lc], Z[:, lq], subj, N_sub,
                                               XS[..., lc], ZS[..., lq], XQ[..., lc], ZQ[..., lq])
        nl_k = []
        for sp, d in zip(nl_specs, nl_data):
            if sp["q"] == 0:
                nl_k.append(0); continue
            Qm, im = _absorbable_basis_param(d["Xpsi"], d["Zsel"])
            nl_k.append(0 if Qm is None else int(Qm.shape[1]))
            info["dim_ker_M"] = int(info["dim_ker_M"]) + int(im.get("dim_ker_M", 0))
            Qb = Qm if Qb is None else (_union_basis([Qb, Qm]) if Qm is not None else Qb)
        if Qb is not None and G > 1:
            # Lemma 1 with group-specific SDs: the standardized shift of
            # subject i is delta_i' L_g(i)^{-T}, so its columns lie in the
            # span of (column of Q) x (group indicator). Unchanged when the
            # indicators are already in span(Q) (e.g. SDs by arm, with arm a
            # covariate of the parameters).
            Qb = _union_basis([Qb[:, [j]] * (grp == g)[:, None]
                               for j in range(Qb.shape[1]) for g in range(G)])
        if info["condition_s_residual"] > 1e-6:
            warnings.warn(
                "rotate_absorbable: Condition (S) fails for %d of the %d "
                "candidate direction(s) (worst relative residual %.2e); they "
                "were left out of the rotation. The fit is exact either way."
                % (info["n_rejected_s"], info["dim_ker_M"],
                   info["condition_s_residual"]), RuntimeWarning, stacklevel=2)
        if Qb is not None:
            gen_reflectors = _householder_reflectors(Qb)
        rot_report = {
            "mode": "all_columns_no_sweep",
            "construction": ("joint_multi_marker" if not nl_specs else
                             ("parameter_level" if not lc else "joint_multi_marker+parameter_level")),
            "k_nonlinear": nl_k,
            "applied": gen_reflectors is not None,
            "k": 0 if gen_reflectors is None else int(gen_reflectors.shape[1]),
            "dim_ker_M": int(info["dim_ker_M"]),
            "condition_s_residual": float(info["condition_s_residual"]),
            "n_rejected_condition_s": int(info["n_rejected_s"]),
            "dense_block_size": None,
            "center_absorbable": bool(center_absorbable and gen_reflectors is not None),
        }

    def _opt(name):
        v = control.get(name)
        return None if v is None else np.atleast_1d(np.asarray(v, dtype=float))

    model = build_model_multi(
        P, Q, int(n_splines), block_sizes, baseline_hazard=baseline_hazard,
        spline_prior=spline_prior, re_structure=re_structure,
        beta_prior_mean=_opt("beta_prior_mean"), beta_prior_sd=_opt("beta_prior_sd"),
        sigma_e_prior_mean=_opt("sigma_e_prior_mean"),
        sigma_e_prior_shape=float(control.get("sigma_e_prior_shape", 5.0)),
        sigma_b_prior_mean=_opt("sigma_b_prior_mean"),
        sigma_b_prior_shape=float(control.get("sigma_b_prior_shape", 5.0)),
        lkj_concentration=float(control.get("lkj_concentration", 3.0)),
        alpha_prior_sd=float(control.get("alpha_prior_sd", 2.0)),
        gamma_prior_sd=float(control.get("gamma_prior_sd", 2.0)),
        spline_penalty_shape=float(control.get("spline_penalty_shape", 5.0)),
        spline_penalty_rate=float(control.get("spline_penalty_rate", 0.5)),
        gen_reflectors=gen_reflectors, center_absorbable=center_absorbable,
        nl_specs=nl_specs, n_markers=K,
        sigma_e_hn_scale=_opt("sigma_e_hn_scale"), sigma_b_hn_scale=_opt("sigma_b_hn_scale"),
        n_sigma_p=len(sigma_p_names), n_groups=G, group_cols=gcols)

    dense_blocks = []
    if gen_reflectors is not None and control.get("dense_mass_generator_beta", True) is not False:
        dense_blocks.append(("beta", "b_gen_W" if center_absorbable else "b_gen_U"))
        if rot_report is not None:
            rot_report["dense_block_size"] = int(P + gen_reflectors.shape[1] * Q)
    if baseline_hazard == "spline" and spline_prior == "penalized" and \
            control.get("dense_mass_spline", True) is not False:
        dense_blocks.append(("W01", "z_step"))
    nuts_kwargs = {"init_strategy": init_to_median(num_samples=15)}
    if dense_blocks:
        nuts_kwargs["dense_mass"] = dense_blocks
    if control.get("target_accept_prob") is not None:
        nuts_kwargs["target_accept_prob"] = float(control["target_accept_prob"])
    if control.get("max_tree_depth") is not None:
        nuts_kwargs["max_tree_depth"] = int(control["max_tree_depth"])

    model_kwargs = dict(
        y=jnp.asarray(y), X=jnp.asarray(X), Z=jnp.asarray(Z),
        subj=jnp.asarray(subj), marker=jnp.asarray(marker),
        XS=jnp.asarray(XS), ZS=jnp.asarray(ZS), XQ=jnp.asarray(XQ), ZQ=jnp.asarray(ZQ),
        T_surv=jnp.asarray(np.asarray(T_surv, float)), event=jnp.asarray(np.asarray(event, float)),
        t_quad=jnp.asarray(np.asarray(t_quad, float)),
        gk_weights=jnp.asarray(np.asarray(gk_weights, float).reshape(-1)),
        B_T=jnp.asarray(np.asarray(B_T, float)), B_quad=jnp.asarray(np.asarray(B_quad, float)),
        N_sub=N_sub,
        W_surv=None if W_surv is None else jnp.asarray(np.asarray(W_surv, float)),
        nl_data=[{k: jnp.asarray(v) for k, v in d.items()} for d in nl_data] or None,
        re_group=None if grp is None else jnp.asarray(grp))

    seed = int(control.get("seed", 2026))
    nc = int(control.get("num_chains", 1))
    init_mode = str(control.get("init", "map" if nl_specs else "median"))
    init_params, init_report = None, None
    if init_mode == "map":
        try:
            init_params, init_report = _map_init(model, model_kwargs, seed, nc,
                                                 jitter=float(control.get("init_jitter", 0.05)))
        except Exception as e:                      # fall back to the default start
            init_params, init_report = None, {"used": False, "error": str(e)}

    mcmc = MCMC(NUTS(model, **nuts_kwargs),
                num_warmup=int(control.get("num_warmup", 500)),
                num_samples=int(control.get("num_samples", 1000)),
                num_chains=int(control.get("num_chains", 1)),
                progress_bar=bool(control.get("progress_bar", False)))
    start = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("num_steps", "diverging"),
             init_params=init_params, **model_kwargs)
    jax.block_until_ready(mcmc.get_samples())
    elapsed = time.perf_counter() - start

    try:
        xf = mcmc.get_extra_fields()
        steps = np.asarray(xf["num_steps"]); div = np.asarray(xf["diverging"])
        mean_steps, max_steps = float(steps.mean()), float(steps.max())
        n_div, div_rate = int(div.sum()), float(div.mean())
    except Exception:
        mean_steps = max_steps = None
        n_div = div_rate = None

    raw = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}
    block_mode = re_structure == "block"
    tr = _transform_draws(raw, A, B, block_mode, block_sizes)
    if re_structure == "diagonal":
        tr["pairs"] = []

    # ---- every population parameter under its own name ---------------
    named = {}
    for j, nm in enumerate(beta_names):
        named[nm] = tr["beta"][:, j]
    se_arr = np.asarray(raw["sigma_e"]).reshape(len(raw["sigma_e"]), -1)
    for k, nm in enumerate(sigma_e_names):
        named[nm] = se_arr[:, k]
    if "sigma_p" in raw:
        sp_arr = np.asarray(raw["sigma_p"]).reshape(len(raw["sigma_p"]), -1)
        for k, nm in enumerate(sigma_p_names):
            named[nm] = sp_arr[:, k]
    al = np.asarray(raw["alpha"]).reshape(len(raw["alpha"]), -1)
    for c, nm in enumerate(alpha_names):
        named[nm] = al[:, c]
    if "gamma" in raw:
        g = np.asarray(raw["gamma"]).reshape(len(raw["gamma"]), -1)
        for j in range(g.shape[1]):
            named["gamma_%d" % j] = g[:, j]
    if "W" in raw:
        Wd = np.asarray(raw["W"]).reshape(len(raw["W"]), -1)
        for j in range(Wd.shape[1]):
            named["W%d" % j] = Wd[:, j]
    for nm in ("tau_w", "log_lambda0", "shape"):
        if nm in raw:
            named[nm] = np.asarray(raw[nm]).reshape(-1)
    for i in range(Q):
        named["sigma_b%d" % i] = tr["sigma_b"][:, i]
    if G > 1 and "sigma_b_grp" in raw:
        sg = np.asarray(raw["sigma_b_grp"])                      # [S, G-1, n_gc]
        for gi in range(1, G):
            for c, col in enumerate(gcols):
                named["sigma_b%d_%s" % (col, levels[gi])] = sg[:, gi - 1, c]
    for (i, j) in tr["pairs"]:
        named["rho_%d_%d" % (i, j)] = tr["R"][:, i, j]

    estimates, se, rhat, ess = {}, {}, {}, {}
    for nm, d in named.items():
        d = np.asarray(d, dtype=float)
        estimates[nm] = float(d.mean()); se[nm] = float(d.std())
        n_total = d.shape[0]
        ncu = nc if n_total % max(nc, 1) == 0 else 1
        try:
            sm = numpyro_summary({"x": d.reshape(ncu, n_total // ncu)}, group_by_chain=True)["x"]
            rhat[nm] = float(np.asarray(sm["r_hat"]).reshape(-1)[0])
            ess[nm] = float(np.asarray(sm["n_eff"]).reshape(-1)[0])
        except Exception:
            rhat[nm] = ess[nm] = float("nan")

    random_effects = {"subject_index": list(range(1, N_sub + 1))}
    bm, bs = tr["b"].mean(axis=0), tr["b"].std(axis=0)
    for j in range(Q):
        random_effects["b%d_mean" % j] = bm[:, j].tolist()
        random_effects["b%d_sd" % j] = bs[:, j].tolist()

    vals = [v for v in rhat.values() if np.isfinite(v)]
    max_rhat = max(vals) if vals else float("nan")
    converged = bool(max_rhat < RHAT_CONVERGED_THRESHOLD) if vals else True
    message = ("NUTS completed in %.2fs; max split R-hat across population "
               "parameters = %.4f" % (elapsed, max_rhat))
    if not converged:
        message += (" (>= %.2f threshold - consider more warmup/samples)"
                    % RHAT_CONVERGED_THRESHOLD)

    posterior_samples = {nm: np.asarray(v).tolist() for nm, v in named.items()}
    posterior_samples["beta"] = tr["beta"].tolist()
    posterior_samples["sigma_b"] = tr["sigma_b"].tolist()
    # The per-subject draws [S, N, Q] are the bulk of the result; long
    # benchmark runs drop them (control$return_b_draws = FALSE).
    if control.get("return_b_draws", True) is not False:
        posterior_samples["b"] = tr["b"].tolist()
    posterior_samples["corr"] = tr["R"].tolist()
    for _g in ("b_gen_U", "b_gen_W"):
        if _g in raw:
            posterior_samples[_g] = np.asarray(raw[_g]).tolist()

    return {
        "estimates": estimates, "se": se, "vcov": None, "loglik": None,
        "convergence": {"converged": converged, "message": message, "n_iter": None,
                        "sampling_time_sec": elapsed, "mean_num_steps": mean_steps,
                        "max_num_steps": max_steps, "n_divergences": n_div,
                        "divergence_rate": div_rate, "warm_start": None,
                        "init": init_report,
                        "ode_failures_at_draws": {sp["name"]: int(np.asarray(raw["ode_fail_%d" % j]).sum())
                                                  for j, sp in enumerate(nl_specs)
                                                  if "ode_fail_%d" % j in raw} or None,
                        "nl_param_corr": _nl_param_corr(raw, nl_specs, nl_data) if nl_specs else None,
                        "num_devices": int(jax.local_device_count()),
                        "chain_method": ("parallel" if jax.local_device_count() >= nc
                                         else "sequential"),
                        "orthogonalize": None if rot_report is None else
                        {"requested": "none", "columns": [], "any_applied": False,
                         "rotation": rot_report}},
        "diagnostics": {"rhat": rhat, "ess": ess},
        "random_effects": random_effects,
        "posterior_samples": posterior_samples,
    }


def evaluate_log_density_multi(y, X, Z, subj, marker, XS, ZS, XQ, ZQ, T_surv,
                               event, t_quad, gk_weights, B_T, B_quad,
                               n_splines, block_sizes, beta, sigma_e, alpha, W,
                               sigma_b, L_corr, b_std, gen_reflectors=None,
                               re_structure="full", center_absorbable=False):
    """Joint log density of the multi-marker model at one point: unrotated,
    rotated (gen_reflectors given; b_std mapped to H' b_std), or partially
    centred (also center_absorbable=True; W = U L', so b is the same).
    For the exactness tests the unrotated and rotated values must agree; the
    partially centred one is a density in (W, V) rather than (U, V), so it
    differs from them by exactly -k log|det L| (the Jacobian of U -> U L'),
    and nothing else. Default (data-free) priors."""
    from numpyro.infer.util import log_density
    block_sizes = [int(v) for v in np.atleast_1d(block_sizes)]
    X = np.asarray(X, float); Z = np.asarray(Z, float)
    P, Q = X.shape[1], Z.shape[1]
    N_sub = int(np.asarray(T_surv).shape[0])
    model = build_model_multi(P, Q, int(n_splines), block_sizes,
                              re_structure=re_structure, gen_reflectors=gen_reflectors,
                              center_absorbable=bool(center_absorbable))
    params = {"beta": jnp.asarray(beta, dtype=float),
              "sigma_e": jnp.atleast_1d(jnp.asarray(sigma_e, dtype=float)),
              "alpha": jnp.atleast_1d(jnp.asarray(alpha, dtype=float)),
              "W": jnp.asarray(W, dtype=float),
              "sigma_b": jnp.asarray(sigma_b, dtype=float)}
    Lc = np.asarray(L_corr, float)
    if re_structure == "block":
        start = 0
        for k, s in enumerate(block_sizes):
            if s >= 2:
                params["L_corr_%d" % k] = jnp.asarray(Lc[start:start + s, start:start + s])
            start += s
    else:
        params["L_corr"] = jnp.asarray(Lc)
    Bs = np.asarray(b_std, float).reshape(N_sub, Q)
    if gen_reflectors is None:
        params["b_std"] = jnp.asarray(Bs)
    else:
        Vg = np.asarray(gen_reflectors, float)
        kg = int(Vg.shape[1])
        UV = _apply_reflectors(Vg, Bs, transpose=True)
        if center_absorbable:
            Lfull = np.asarray(sigma_b, float)[:, None] * Lc
            params["b_gen_W"] = jnp.asarray(UV[:kg] @ Lfull.T)
        else:
            params["b_gen_U"] = jnp.asarray(UV[:kg])
        params["b_gen_V"] = jnp.asarray(UV[kg:])
    kw = dict(y=jnp.asarray(np.asarray(y, float)), X=jnp.asarray(X), Z=jnp.asarray(Z),
              subj=jnp.asarray(np.asarray(subj, int).reshape(-1)),
              marker=jnp.asarray(np.asarray(marker, int).reshape(-1)),
              XS=jnp.asarray(np.asarray(XS, float)), ZS=jnp.asarray(np.asarray(ZS, float)),
              XQ=jnp.asarray(np.asarray(XQ, float)), ZQ=jnp.asarray(np.asarray(ZQ, float)),
              T_surv=jnp.asarray(np.asarray(T_surv, float)),
              event=jnp.asarray(np.asarray(event, float)),
              t_quad=jnp.asarray(np.asarray(t_quad, float)),
              gk_weights=jnp.asarray(np.asarray(gk_weights, float).reshape(-1)),
              B_T=jnp.asarray(np.asarray(B_T, float)),
              B_quad=jnp.asarray(np.asarray(B_quad, float)), N_sub=N_sub)
    ld, _ = log_density(model, (), kw, params)
    return float(ld)


def evaluate_backend(backend_data, params, gen_reflectors=None, center_absorbable=False,
                     likelihood_only=False, grad_wrt=None):
    """Log density of the model fit_nuts_multi() builds from backend_data
    (fit$backend_data with control$return_backend_data = TRUE), at one point.

    params: beta, sigma_e, alpha, sigma_b, L_corr (full Q x Q factor;
    block structure is taken from control$re_structure), b_std [N, Q], and
    as the model needs them W (spline) or log_lambda0 / log_shape (Weibull),
    gamma, sigma_p. With gen_reflectors, b_std is mapped to the rotated
    coordinates (and to W = U L' with center_absorbable). likelihood_only
    sums only the likelihood factors (longitudinal and survival), leaving
    out every prior: the quantity that must be exactly invariant along the
    absorbable directions. grad_wrt names one parameter (e.g. "beta"); then
    the result is (log density, its gradient with respect to that parameter
    by JAX autodiff, through the ODE solver for ODE markers).
    """
    from numpyro import handlers
    from numpyro.infer.util import log_density
    bd = dict(backend_data)
    control = dict(bd.get("control") or {})
    block_sizes = [int(v) for v in np.atleast_1d(bd["block_sizes"])]
    N = int(np.asarray(bd["T_surv"]).shape[0])
    t_quad = np.asarray(bd["t_quad"], float).reshape(N, -1)
    nl_specs, nl_data = _prep_nl(bd.get("nl_specs"), bd.get("nl_data"), bd["T_surv"], t_quad)
    nq = t_quad.shape[1]
    P = int(bd["n_beta"]) if bd.get("n_beta") is not None else int(np.asarray(bd["X"]).shape[1])
    Q = int(sum(block_sizes))
    y, X, Z, subj, marker, XS, ZS, XQ, ZQ = _prep_linear(
        bd.get("y"), bd.get("X"), bd.get("Z"), bd.get("subj"), bd.get("marker"),
        bd.get("XS"), bd.get("ZS"), bd.get("XQ"), bd.get("ZQ"), N, P, Q, nq)
    sigma_e_names = [str(v) for v in np.atleast_1d(bd["sigma_e_names"])]
    sp_names = bd.get("sigma_p_names")
    n_sp = 0 if sp_names is None else len(np.atleast_1d(sp_names))
    re_structure = str(control.get("re_structure", "full"))
    grp_ = None if bd.get("re_group") is None else np.asarray(bd["re_group"], int).reshape(-1)
    G_ = 1 if grp_ is None else int(grp_.max()) + 1
    gcols_ = [] if grp_ is None else [int(v) for v in np.atleast_1d(bd["re_group_cols"])]
    model = build_model_multi(
        P, Q, int(bd["n_splines"]), block_sizes,
        baseline_hazard=str(control.get("baseline_hazard", "spline")),
        spline_prior="independent", re_structure=re_structure,
        gen_reflectors=gen_reflectors, center_absorbable=bool(center_absorbable),
        nl_specs=nl_specs, n_markers=len(sigma_e_names), n_sigma_p=n_sp,
        n_groups=G_, group_cols=gcols_)
    pr = {k: jnp.asarray(np.asarray(v, float)) for k, v in dict(params).items()
          if k not in ("b_std", "L_corr")}
    Lc = np.asarray(params["L_corr"], float).reshape(Q, Q)
    if re_structure == "block":
        start = 0
        for k, s_ in enumerate(block_sizes):
            if s_ >= 2:
                pr["L_corr_%d" % k] = jnp.asarray(Lc[start:start + s_, start:start + s_])
            start += s_
    elif re_structure != "diagonal":
        pr["L_corr"] = jnp.asarray(Lc)
    for k in ("sigma_e", "alpha", "sigma_b", "sigma_p", "gamma"):
        if k in pr:
            pr[k] = jnp.atleast_1d(pr[k])
    Bs = np.asarray(params["b_std"], float).reshape(N, Q)
    if gen_reflectors is None:
        pr["b_std"] = jnp.asarray(Bs)
    else:
        Vg = np.asarray(gen_reflectors, float); kg = int(Vg.shape[1])
        UV = _apply_reflectors(Vg, Bs, transpose=True)
        if center_absorbable:
            Lfull = np.asarray(params["sigma_b"], float).reshape(-1)[:, None] * Lc
            pr["b_gen_W"] = jnp.asarray(UV[:kg] @ Lfull.T)
        else:
            pr["b_gen_U"] = jnp.asarray(UV[:kg])
        pr["b_gen_V"] = jnp.asarray(UV[kg:])
    W_surv = bd.get("W_surv")
    kw = dict(y=jnp.asarray(y), X=jnp.asarray(X), Z=jnp.asarray(Z), subj=jnp.asarray(subj),
              marker=jnp.asarray(marker), XS=jnp.asarray(XS), ZS=jnp.asarray(ZS),
              XQ=jnp.asarray(XQ), ZQ=jnp.asarray(ZQ),
              T_surv=jnp.asarray(np.asarray(bd["T_surv"], float)),
              event=jnp.asarray(np.asarray(bd["event"], float)),
              t_quad=jnp.asarray(t_quad),
              gk_weights=jnp.asarray(np.asarray(bd["gk_weights"], float).reshape(-1)),
              B_T=jnp.asarray(np.asarray(bd["B_T"], float)),
              B_quad=jnp.asarray(np.asarray(bd["B_quad"], float)), N_sub=N,
              W_surv=None if W_surv is None else jnp.asarray(np.asarray(W_surv, float)),
              nl_data=[{k: jnp.asarray(v) for k, v in d.items()} for d in nl_data] or None,
              re_group=None if grp_ is None else jnp.asarray(grp_))

    def total(prm):
        if not likelihood_only:
            return log_density(model, (), kw, prm)[0]
        tr = handlers.trace(handlers.seed(handlers.substitute(model, data=prm),
                                          rng_seed=0)).get_trace(**kw)
        tot = 0.0
        for name, site in tr.items():
            if site["type"] == "sample" and (name in ("y_obs", "surv_log_prob")
                                             or name.startswith("nl_obs_")):
                tot = tot + jnp.sum(site["fn"].log_prob(site["value"]))
        return tot
    if grad_wrt is None:
        return float(total(pr))
    key = str(grad_wrt)
    v, g = jax.value_and_grad(lambda x: total({**pr, key: x}))(pr[key])
    return float(v), np.asarray(g, dtype=float)


def absorbable_generators(backend_data):
    """The absorbable generators (d, Delta) of a fit's design, in the stacked
    (beta, b) coordinates: linear markers from the joint construction,
    nonlinear markers from the parameter-level one. For the invariance
    tests."""
    bd = dict(backend_data)
    N0 = int(np.asarray(bd["T_surv"]).shape[0])
    nl_specs, nl_data = _prep_nl(bd.get("nl_specs"), bd.get("nl_data"), bd["T_surv"],
                                 np.asarray(bd["t_quad"], float).reshape(N0, -1))
    P = int(bd["n_beta"]); Q = int(sum(int(v) for v in np.atleast_1d(bd["block_sizes"])))
    N = int(np.asarray(bd["T_surv"]).shape[0])
    gens = []
    for sp, d in zip(nl_specs, nl_data):
        if sp["q"] == 0:
            continue
        _, info = _absorbable_basis_param(d["Xpsi"], d["Zsel"])
        for dd, Dl in info["generators"]:
            dfull = np.zeros(P); dfull[sp["beta_start"]:sp["beta_start"] + sp["p"]] = np.asarray(dd)
            Dfull = np.zeros((N, Q)); Dfull[:, sp["b_start"]:sp["b_start"] + sp["q"]] = np.asarray(Dl)
            gens.append({"d": dfull, "Delta": Dfull})
    return gens
