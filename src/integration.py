import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx


def integrate_vector_field(ts, vector_field, rtol=1e-4, atol=1e-6, max_steps=4096,
                           integrator="tsit5", throw=True):
    """
    Build ``run_batch(model, params, y0s, per_sample_params=None)`` integrating a batch
    of initial conditions on the grid ``ts`` with diffrax.

    ``throw`` (default True): a trajectory whose solve fails (``max_steps`` reached, the
    field too stiff, non-finite values) raises a runtime error, which aborts the whole
    batched computation. With ``throw=False`` the solve never raises: ``run_batch``
    then returns ``(ys, ok)`` where ``ok`` is a boolean (N,) array, True for the
    trajectories that integrated successfully (``sol.result == RESULTS.successful``
    and all saved values finite); the failed trajectories' unreached steps hold
    non-finite values and must be masked out by the caller. This is diffrax's
    recommended way to find out WHICH batch elements failed under ``jax.vmap``
    (see the ``throw`` note in the diffeqsolve docs); the training loop uses it to
    drop failed rollouts from the loss instead of crashing the run.
    """
    ts_host = jnp.asarray(ts)
    t0 = float(ts_host[0])
    t1 = float(ts_host[-1])

    term = dfx.ODETerm(vector_field)

    # Choose the diffrax solver. Default "tsit5" (explicit RK, cheap, non-stiff).
    # "kvaerno5" is implicit (better for stiff fields); backprop through its root
    # find is handled by diffrax's adjoint (implicit function theorem).
    name = str(integrator).lower()
    if name == "tsit5":
        solver = dfx.Tsit5()
    elif name == "kvaerno5":
        solver = dfx.Kvaerno5()
    else:
        raise ValueError(
            f"Unknown integrator '{integrator}'; expected one of: 'tsit5', 'kvaerno5'."
        )

    saveat = dfx.SaveAt(ts=ts_host)
    controller = dfx.PIDController(rtol=rtol, atol=atol)

    def run_batch(model, params, y0s, per_sample_params=None):
        """
        Integrate a batch of initial conditions.

        If ``per_sample_params`` is None, every trajectory uses the same ``params``
        (original behaviour). Otherwise it is a dict ``{field_name: array}`` of
        per-trajectory overrides of ``params`` fields, each array of shape
        (N, ...) aligned with ``y0s`` — e.g. ``{"masses": (N, n_nodes)}`` for
        heterogeneous masses, or ``{"masses": ..., "lengths": ...}`` for the
        pendulum. Trajectory ``i`` is integrated with every listed field replaced
        by its row ``i``; ``params`` provides everything that is not overridden
        (connectivity, rest lengths, spring constants, gravity, ...).
        """
        def solve(y0, sample_params):
            sol = dfx.diffeqsolve(term, solver,
                                  t0=t0, t1=t1, dt0=None,
                                  y0=y0,
                                  args=(model, sample_params),
                                  saveat=saveat,
                                  stepsize_controller=controller,
                                  max_steps=max_steps,
                                  throw=throw)
            if throw:
                return sol.ys
            ok = (sol.result == dfx.RESULTS.successful) & jnp.all(jnp.isfinite(sol.ys))
            return sol.ys, ok

        if per_sample_params is None:
            return jax.vmap(lambda y0: solve(y0, params))(y0s)

        def solve_one(y0, overrides):
            # ``overrides`` is this trajectory's row of every per-sample field,
            # e.g. {"masses": (n_nodes,), "lengths": (n_nodes,)}; swap each into
            # a copy of the shared params.
            sample_params = params
            for name, value in overrides.items():
                sample_params = eqx.tree_at(lambda sp: getattr(sp, name), sample_params, value)
            return solve(y0, sample_params)
        return jax.vmap(solve_one)(y0s, per_sample_params)   # vmap over the dict's leading axis
    return run_batch


def nhgnn_vector_field(t: float, y: jnp.ndarray, args) -> jnp.ndarray:
    """
    Hamilton's equations for a learned Hamiltonian called as ``model(y, params)``.

    Takes the gradient of the learned scalar H w.r.t. the full flattened state
    y = [q, p] and returns the symplectic field
        dq/dt =  dH/dp   (gradient w.r.t. the momentum half of y)
        dp/dt = -dH/dq   (gradient w.r.t. the position half of y)
    so energy is conserved by construction. Works for every Hamiltonian graph model
    that reads its physical parameters from ``params`` (GraphHNNGeneralTransferable
    for the mass-spring systems, GraphHNNPendulum for the pendulum); non-separable
    coupling of q and p inside H is handled by the autodiff automatically.

    Args:
        t:    Time (unused; autonomous).
        y:    Full flattened state [q, p].
        args: Tuple (model, params).

    Returns:
        dy/dt, same shape and [q_dot, p_dot] layout as y.
    """
    model, params = args
    split = y.shape[0] // 2     # y.shape[0] = n_nodes * dim * 2
    dHdy = jax.grad(lambda y: model(y, params))(y)
    dqdt =  dHdy[split:]
    dpdt = -dHdy[:split]
    return jnp.concatenate([dqdt, dpdt])


# Former per-system names (identical bodies); kept as aliases so older notebooks
# and the archived chain/grid scripts still import. New code: nhgnn_vector_field.
nhgnn_vector_field_transferable = nhgnn_vector_field
nhgnn_vector_field_pendulum     = nhgnn_vector_field


def nhgnn_vector_field_mass_spring(t: float, y: jnp.ndarray, args) -> jnp.ndarray:
    """
    Hamilton's equations for the ORIGINAL chain/grid models (GraphHNNGeneral,
    GraphHNNSeparable), which are called as ``model(y, params.connectivity)``
    rather than ``model(y, params)``. Only those two (archived) models need it;
    every current model uses ``nhgnn_vector_field`` above.
    """
    model, params = args
    split = y.shape[0] // 2
    dHdy = jax.grad(lambda y: model(y, params.connectivity))(y)
    dqdt =  dHdy[split:]
    dpdt = -dHdy[:split]
    return jnp.concatenate([dqdt, dpdt])


def direct_vector_field(t: float, y: jnp.ndarray, args) -> jnp.ndarray:
    """
    Learned vector field WITHOUT Hamiltonian structure (baselines).

    The model is called as ``model(y, params)`` and its output IS dy/dt, flattened
    in the same [q, p] layout as the state — no scalar energy, no symplectic
    gradient, so nothing is conserved by construction. Used by the graph neural
    ODE baselines (GraphODEPendulum, GraphODETransferable: the Hamiltonian graph
    models with a per-node vector-field readout; GCDE: the graph-convolutional
    neural ODE of Poli et al. 2019). Same (t, y, args) signature as the
    Hamiltonian fields above, so integrate_vector_field and the training loop
    are unchanged.
    """
    model, params = args
    return model(y, params)
