"""Nonlinear longitudinal markers (jmjax 0.6.0, Milestone 2).

A nonlinear marker has r subject parameters that are linear BEFORE the
nonlinearity,
    psi_i = X_i beta + Z b_i            (X_i [r, p], Z [r, q] a selection matrix)
    theta_i = g(psi_i)                  (per parameter: exp, identity or expit)
    m_i(t) = f(t; theta_i)              (closed form here; ODEs in ode.py)
so the likelihood depends on (beta, b) only through psi (Assumption P of the
Milestone 2 theory note) and is exactly invariant along the parameter-level
absorbable directions (absorbable._absorbable_basis_param), whatever f, g or
the association. The rotation of multi_model applies unchanged.

This module holds what is specific to nonlinear markers: the trajectory
library, the observation models and the association terms. multi_model.py
stacks nonlinear markers with linear ones (one beta, one stacked b, one
survival model).

Trajectories (t >= 0 is time since the start of treatment):
  sf        Stein-Fojo            theta = (bsld, ks, kg)
            m(t) = bsld (exp(-ks t) + exp(kg t) - 1)
  gsf       generalized SF        theta = (bsld, ks, kg, phi)
            m(t) = bsld (phi exp(-ks t) + (1 - phi) exp(kg t))
  expdecay  exponential decay     theta = (bsld, ks)
            m(t) = bsld exp(-ks t)
Association terms a(t): "value" m(t); "log_value" log m(t); "slope" dm/dt;
"ttg" the time to growth (time-constant; sf and gsf only); "psi:<k>" the
parameter psi_k itself (on its model scale, e.g. log kg), time-constant.
Observation models: "additive" y ~ N(m, sigma); "proportional"
y ~ N(m, sigma m); "combined" y ~ N(m, sqrt(sigma^2 + sigma_p^2 m^2));
"log" log y ~ N(log m, sigma).
"""
import jax.numpy as jnp
import numpyro.distributions as dist

from . import ode as _ode

TRAJECTORIES = {
    "sf": ("bsld", "ks", "kg"),
    "gsf": ("bsld", "ks", "kg", "phi"),
    "expdecay": ("bsld", "ks"),
}
DEFAULT_TRANSFORMS = {"bsld": "exp", "ks": "exp", "kg": "exp", "phi": "expit"}
_EXP_CAP = 60.0          # exp() arguments are capped here: far outside any fitted range,
                         # but keeps the sampler's early excursions finite
_M_FLOOR = 1e-10


def _exp(x):
    return jnp.exp(jnp.minimum(x, _EXP_CAP))


def transform(psi, transforms):
    """theta = g(psi), column by column; psi [..., r]."""
    cols = []
    for k, tr in enumerate(transforms):
        x = psi[..., k]
        if tr == "exp":
            cols.append(_exp(x))
        elif tr == "expit":
            cols.append(1.0 / (1.0 + jnp.exp(-x)))
        elif tr == "identity":
            cols.append(x)
        else:
            raise ValueError("unknown transform '%s'" % tr)
    return jnp.stack(cols, axis=-1)


def trajectory(kind, t, th):
    """m(t; theta) and dm/dt; th [..., r] broadcasts against t [...]."""
    if kind == "sf":
        b, s, g = th[..., 0], th[..., 1], th[..., 2]
        es, eg = _exp(-s * t), _exp(g * t)
        return b * (es + eg - 1.0), b * (-s * es + g * eg)
    if kind == "gsf":
        b, s, g, phi = th[..., 0], th[..., 1], th[..., 2], th[..., 3]
        es, eg = _exp(-s * t), _exp(g * t)
        return b * (phi * es + (1.0 - phi) * eg), b * (-phi * s * es + (1.0 - phi) * g * eg)
    if kind == "expdecay":
        b, s = th[..., 0], th[..., 1]
        m = b * _exp(-s * t)
        return m, -s * m
    raise ValueError("unknown trajectory '%s'" % kind)


def time_to_growth(kind, th):
    """t at which dm/dt = 0 (may be negative: growth from the start)."""
    if kind == "sf":
        s, g = th[..., 1], th[..., 2]
        return (jnp.log(s) - jnp.log(g)) / (s + g)
    if kind == "gsf":
        s, g, phi = th[..., 1], th[..., 2], th[..., 3]
        return (jnp.log(phi * s) - jnp.log((1.0 - phi) * g)) / (s + g)
    raise ValueError("time to growth is defined for 'sf' and 'gsf' only")


def obs_loglik(error, y, m, sigma, sigma_p=None):
    """Sum of the observation log densities."""
    mm = jnp.maximum(m, _M_FLOOR)
    if error == "additive":
        return jnp.sum(dist.Normal(m, sigma).log_prob(y))
    if error == "proportional":
        return jnp.sum(dist.Normal(m, sigma * mm).log_prob(y))
    if error == "combined":
        return jnp.sum(dist.Normal(m, jnp.sqrt(sigma ** 2 + (sigma_p * mm) ** 2)).log_prob(y))
    if error == "log":
        return jnp.sum(dist.Normal(jnp.log(mm), sigma).log_prob(jnp.log(y)))
    raise ValueError("unknown error model '%s'" % error)


def channel(kind, form, t, th, psi):
    """Association term a(t) for one form; t [...] broadcasting against th."""
    if form in ("value", "log_value", "slope"):
        m, dm = trajectory(kind, t, th)
        if form == "value":
            return m
        if form == "log_value":
            return jnp.log(jnp.maximum(m, _M_FLOOR))
        return dm
    if form == "ttg":
        return jnp.broadcast_to(time_to_growth(kind, th), jnp.shape(t))
    if form.startswith("psi:"):
        k = int(form.split(":", 1)[1])
        return jnp.broadcast_to(psi[..., k], jnp.shape(t))
    raise ValueError("unknown association '%s'" % form)


def marker_terms(spec, data, beta, b, hazard=None):
    """One nonlinear marker: (log likelihood of its observations, channel
    values at the event times [C_m, N], at the quadrature nodes [C_m, N, nq],
    psi [N, r], and for an ODE marker a dict with the solver's failure count
    and, with the cumulative hazard as a state, Lambda at the event times).

    spec (static): kind, transforms, error, beta_start, p, b_start, q, forms;
    data: Xpsi [N, r, p], Zsel [r, q], y [n], t [n], subj [n], T_surv [N],
    t_quad [N, nq], and the marker's sigma (and sigma_p for "combined").
    """
    bs, p = spec["beta_start"], spec["p"]
    qs, q = spec["b_start"], spec["q"]
    psi = jnp.einsum("nrp,p->nr", data["Xpsi"], beta[bs:bs + p])
    if q > 0:
        psi = psi + b[:, qs:qs + q] @ data["Zsel"].T
    th = transform(psi, spec["transforms"])
    if _ode.is_ode(spec["kind"]):
        return _ode_marker_terms(spec, data, th, psi, hazard)
    m_obs, _ = trajectory(spec["kind"], data["t"], th[data["subj"]])
    ll = obs_loglik(spec["error"], data["y"], m_obs, data["sigma"], data.get("sigma_p"))
    chT = [channel(spec["kind"], f, data["T_surv"], th, psi) for f in spec["forms"]]
    chQ = [channel(spec["kind"], f, data["t_quad"], th[:, None, :], psi[:, None, :])
           for f in spec["forms"]]
    return ll, jnp.stack(chT), jnp.stack(chQ), psi, None


def _ode_channels(spec, data, ys, th, psi):
    """Association terms at every saved time [C_m, N, L]."""
    kind, f_ = spec["kind"], spec.get("ode_file")
    u = data.get("u")
    m_all = _ode.observe(kind, ys, th, u, f_)
    out = []
    for f in spec["forms"]:
        if f == "value":
            out.append(m_all)
        elif f == "log_value":
            out.append(jnp.log(jnp.maximum(m_all, _M_FLOOR)))
        elif f == "slope":
            out.append(_ode.slope(kind, ys, data["ts"], th, u, f_))
        elif f.startswith("psi:"):
            k = int(f.split(":", 1)[1])
            out.append(jnp.broadcast_to(psi[:, k][:, None], m_all.shape))
        else:
            raise ValueError("association '%s' is not available for ODE markers" % f)
    return m_all, (jnp.stack(out) if out else jnp.zeros((0,) + m_all.shape))


def _ode_marker_terms(spec, data, th, psi, hazard=None):
    """ODE marker: solve once per subject (saving at observations, event
    time and quadrature nodes) and read everything off the saved states.

    hazard (optional; the cumulative hazard as an extra ODE state): dict with
    log_lambda0, shape (Weibull), alpha [C_m] and lin [N] (gamma'w_i); then
    Lambda_i(T_i) is returned in the dict as "Lambda_T"."""
    kind, f_ = spec["kind"], spec.get("ode_file")
    u = data.get("u")
    kw = dict(ode_file=f_, rtol=spec.get("rtol", 1e-6), atol=spec.get("atol", 1e-8),
              solver=spec.get("solver", "tsit5"), max_steps=spec.get("max_steps", 4096))
    N = th.shape[0]
    if hazard is None:
        ys, ok = _ode.solve(kind, th, u, data["ts"], **kw)
        ys_m = ys
    else:
        rhs, _, obs = _ode.model_functions(kind, f_)
        import jax

        def extra(t, y, thi, ui, lin_i):
            a = []
            for f in spec["forms"]:
                m = obs(y, thi, ui)
                if f == "value":
                    a.append(m)
                elif f == "log_value":
                    a.append(jnp.log(jnp.maximum(m, _M_FLOOR)))
                elif f == "slope":
                    a.append(jnp.dot(jax.grad(lambda yy: obs(yy, thi, ui))(y), rhs(t, y, thi, ui)))
                else:
                    raise ValueError("cumhaz = 'ode' supports value, log_value and slope")
            eta = lin_i + jnp.dot(hazard["alpha"], jnp.stack(a))
            sh = hazard["shape"]
            return sh * jnp.exp(hazard["log_lambda0"] + eta) * jnp.maximum(t, 1e-12) ** (sh - 1.0)
        ys, ok = _ode.solve(kind, th, u, data["ts"], extra_state=extra,
                            extra_args=hazard["lin"], **kw)
        ys_m = ys[..., :-1]
    m_all, ch = _ode_channels(spec, data, ys_m, th, psi)
    m_obs = m_all[data["subj"], data["pos_obs"]]
    ll = obs_loglik(spec["error"], data["y"], m_obs, data["sigma"], data.get("sigma_p"))
    all_ok = jnp.all(ok)
    ll = jnp.where(all_ok & jnp.isfinite(ll), ll, -jnp.inf)
    rows = jnp.arange(N)
    chT = ch[:, rows, data["pos_T"]]
    chQ = ch[:, rows[:, None], data["pos_Q"]]
    info = {"n_fail": N - jnp.sum(ok)}
    if hazard is not None:
        info["Lambda_T"] = ys[rows, data["pos_T"], -1]
    return ll, chT, chQ, psi, info
