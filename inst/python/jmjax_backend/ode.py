"""ODE markers (jmjax 0.6.0, Milestone 2): trajectories m_i(t) = h(y_i(t), theta_i)
where dy/dt = rhs(t, y, theta_i, u_i), y(0) = y0(theta_i, u_i), solved with
diffrax, vectorized over subjects.

Built-in models
  claret   theta = (bsld, kg, kd, lambda): dy/dt = kg y - kd exp(-lambda t) y,
           y(0) = bsld (the Claret tumor-growth-inhibition model).
  sf_ode   theta = (bsld, ks, kg): the Stein-Fojo model as two states,
           dy1/dt = -ks y1, dy2/dt = kg y2, y(0) = (bsld, bsld), m = y1 + y2 - bsld
           (the same model as the closed form 'sf'; used to check the ODE path
           and to measure its cost).
User models: a Python file defining rhs(t, y, theta, u) and y0(theta, u)
(both JAX-traceable), and optionally observe(y, theta, u) (default: y[0]).
theta is the vector of natural parameters; u the subject's known inputs, a
[rows, cols] array (padded with zero rows; nl_marker(inputs = ...)).

Every subject is solved once per log-density evaluation, saving at its
observation times, its event time and its quadrature nodes. Defaults: Tsit5
with a PID controller (rtol 1e-6, atol 1e-8), diffrax's checkpointed
adjoint for gradients, at most 4096 steps; Kvaerno5 for stiff systems
(control$ode_solver = "kvaerno5"). A failed solve makes the log density
-inf (NUTS rejects the proposal) and is counted.
"""
import importlib.util
import os

import numpy as np
import jax
import jax.numpy as jnp

try:
    import diffrax
except ImportError:          # only ODE markers need it; R checks before fitting
    diffrax = None

BUILTIN = {
    "claret": ("bsld", "kg", "kd", "lambda"),
    "sf_ode": ("bsld", "ks", "kg"),
}


def _claret():
    def rhs(t, y, th, u):
        return (th[1] - th[2] * jnp.exp(-th[3] * t)) * y

    def y0(th, u):
        return jnp.atleast_1d(th[0])

    def observe(y, th, u):
        return y[0]
    return rhs, y0, observe


def _sf_ode():
    def rhs(t, y, th, u):
        return jnp.stack([-th[1] * y[0], th[2] * y[1]])

    def y0(th, u):
        return jnp.stack([th[0], th[0]])

    def observe(y, th, u):
        return y[0] + y[1] - th[0]
    return rhs, y0, observe


_USER = {}


def load_user(path):
    """Functions of a user ODE file, loaded once per path."""
    path = os.path.abspath(path)
    if path not in _USER:
        spec = importlib.util.spec_from_file_location("jmjax_user_ode_%d" % len(_USER), path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for f in ("rhs", "y0"):
            if not hasattr(mod, f):
                raise ValueError("ODE file %s must define %s(...)" % (path, f))
        obs = getattr(mod, "observe", None) or (lambda y, th, u: y[0])
        _USER[path] = (mod.rhs, mod.y0, obs)
    return _USER[path]


def model_functions(kind, ode_file=None):
    if kind == "claret":
        return _claret()
    if kind == "sf_ode":
        return _sf_ode()
    if kind == "ode":
        return load_user(ode_file)
    raise ValueError("unknown ODE model '%s'" % kind)


def is_ode(kind):
    return kind in ("claret", "sf_ode", "ode")


def time_grid(t_obs, subj, T_surv, t_quad):
    """Per subject, the sorted save times (observations padded with T_i,
    then T_i, then the quadrature nodes) and where each quantity sits in it.
    Returns ts [N, L], pos_obs [n] (flat observations, row = subj),
    pos_T [N], pos_Q [N, nq]."""
    t_obs = np.asarray(t_obs, float); subj = np.asarray(subj, int)
    T = np.asarray(T_surv, float); tq = np.asarray(t_quad, float)
    N, nq = tq.shape
    counts = np.bincount(subj, minlength=N)
    mo = int(max(1, counts.max()))
    L = mo + 1 + nq
    ts = np.zeros((N, L)); pos_obs = np.zeros(len(t_obs), int)
    pos_T = np.zeros(N, int); pos_Q = np.zeros((N, nq), int)
    order_in_subj = np.zeros(len(t_obs), int)
    seen = np.zeros(N, int)
    for j, i in enumerate(subj):
        order_in_subj[j] = seen[i]; seen[i] += 1
    for i in range(N):
        obs_i = t_obs[subj == i]
        raw = np.concatenate([obs_i, np.full(mo - len(obs_i), T[i]), [T[i]], tq[i]])
        o = np.argsort(raw, kind="stable")
        inv = np.empty(L, int); inv[o] = np.arange(L)
        ts[i] = raw[o]
        pos_T[i] = inv[mo]
        pos_Q[i] = inv[mo + 1:]
        idx = np.where(subj == i)[0]
        pos_obs[idx] = inv[order_in_subj[idx]]
    return ts, pos_obs, pos_T, pos_Q


def solve(kind, theta, u, ts, ode_file=None, rtol=1e-6, atol=1e-8, solver="tsit5",
          max_steps=4096, extra_state=None, extra_args=None):
    """Solve every subject's ODE, saving at ts [N, L].

    theta [N, r]; u [N, a, b] or None. extra_state, if given, is a function
    (t, y, th, u, xa) -> d/dt of one more state started at 0 (the cumulative
    hazard), appended after the model's states; xa is that subject's slice of
    extra_args (a pytree with a leading subject axis). Returns
    (ys [N, L, n_state (+1)], ok [N])."""
    if diffrax is None:
        raise ImportError("ODE markers need the Python package diffrax")
    rhs, y0, _ = model_functions(kind, ode_file)
    slv = diffrax.Kvaerno5() if solver == "kvaerno5" else diffrax.Tsit5()
    ctrl = diffrax.PIDController(rtol=rtol, atol=atol)
    N = theta.shape[0]
    uu = jnp.zeros((N, 1, 1)) if u is None else u
    xx = jnp.zeros(N) if extra_args is None else extra_args

    def one(th, ui, tsi, xa):
        if extra_state is None:
            f = lambda t, y, a: rhs(t, y, a[0], a[1])
            y_init = y0(th, ui)
        else:
            def f(t, y, a):
                dy = rhs(t, y[:-1], a[0], a[1])
                return jnp.concatenate([dy, jnp.atleast_1d(extra_state(t, y[:-1], a[0], a[1], a[2]))])
            y_init = jnp.concatenate([y0(th, ui), jnp.zeros(1)])
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(f), slv, t0=0.0, t1=tsi[-1], dt0=None, y0=y_init,
            args=(th, ui, xa), saveat=diffrax.SaveAt(ts=tsi), stepsize_controller=ctrl,
            max_steps=int(max_steps), throw=False)
        return sol.ys, sol.result == diffrax.RESULTS.successful

    return jax.vmap(one)(theta, uu, ts, xx)


def observe(kind, ys, theta, u, ode_file=None):
    """m at every saved time: ys [N, L, n_state] -> [N, L]."""
    _, _, obs = model_functions(kind, ode_file)
    N = theta.shape[0]
    uu = jnp.zeros((N, 1, 1)) if u is None else u
    return jax.vmap(lambda y, th, ui: jax.vmap(lambda yy: obs(yy, th, ui))(y))(ys, theta, uu)


def slope(kind, ys, ts, theta, u, ode_file=None):
    """dm/dt at every saved time, by the chain rule through observe():
    d obs/dy . rhs."""
    rhs, _, obs = model_functions(kind, ode_file)
    N = theta.shape[0]
    uu = jnp.zeros((N, 1, 1)) if u is None else u

    def at(t, y, th, ui):
        return jnp.dot(jax.grad(lambda yy: obs(yy, th, ui))(y), rhs(t, y, th, ui))
    return jax.vmap(lambda tt, y, th, ui: jax.vmap(lambda t1, yy: at(t1, yy, th, ui))(tt, y))(
        ts, ys, theta, uu)
