import jax
import jax.numpy as jnp

def split_train_val(key: jax.Array, data: jnp.ndarray, frac: float = 0.85, aux: jnp.ndarray = None):
    """
    Randomly split data into training and validation sets.

    If ``aux`` is given — an array, or any pytree of arrays such as the
    per-trajectory parameter dict ``{"masses": (N, n), "lengths": (N, n)}``, each
    leaf aligned with ``data`` along axis 0 — it is split with the *same*
    permutation so everything stays aligned, and the function returns
    ``(train, val, aux_train, aux_val)``. Otherwise it returns ``(train, val)``
    as before.
    """
    N = data.shape[0]
    perm_idx = jax.random.permutation(key, N)
    n_train = int(frac * N)
    train, val = data[perm_idx[:n_train]], data[perm_idx[n_train:]]
    if aux is None:
        return train, val
    take = lambda idx: jax.tree_util.tree_map(lambda a: a[idx], aux)   # works for an array or a dict
    return train, val, take(perm_idx[:n_train]), take(perm_idx[n_train:])


def sample_node_parameter(key: jax.Array, n_nodes: int, N_ic: int, lo: float, hi: float,
                          sampling: str = "uniform") -> jnp.ndarray:
    """
    Draw one independent positive scalar per node for each trajectory.

    Shared helper behind ``sample_masses`` / ``sample_lengths``: each of the N_ic
    trajectories gets its own (n_nodes,) row drawn from [lo, hi] — uniformly, or
    log-uniformly if ``sampling == "log_uniform"`` (recommended when hi/lo is ~3
    or more, so small and large values are equally represented).

    Args:
        key:      JAX random key.
        n_nodes:  Number of nodes (fixed across the dataset).
        N_ic:     Number of trajectories / initial conditions.
        lo, hi:   Lower and upper end of the sampling range (hi > lo > 0 for log-uniform).
        sampling: "uniform" or "log_uniform".

    Returns:
        values: (N_ic, n_nodes) array in [lo, hi].
    """
    lo, hi = float(lo), float(hi)
    if hi < lo:
        raise ValueError(f"sample_node_parameter: need lo <= hi, got lo={lo}, hi={hi}.")
    sampling = str(sampling)
    if sampling == "log_uniform":
        if lo <= 0:
            raise ValueError(f"log_uniform sampling needs lo > 0, got lo={lo}.")
        log_v = jax.random.uniform(key, (N_ic, n_nodes), minval=jnp.log(lo), maxval=jnp.log(hi))
        return jnp.exp(log_v)
    if sampling == "uniform":
        return jax.random.uniform(key, (N_ic, n_nodes), minval=lo, maxval=hi)
    raise ValueError(f"Unknown sampling '{sampling}'; expected 'uniform' or 'log_uniform'.")


def sample_masses(key: jax.Array, n_nodes: int, N_ic: int, cfg) -> jnp.ndarray:
    """
    Sample per-trajectory node masses for a fixed-size graph (Phase 1: heterogeneity).

    Thin wrapper over ``sample_node_parameter`` reading ``cfg.mass_min``,
    ``cfg.mass_max`` and (optionally, default "uniform") ``cfg.mass_sampling``.

    Returns:
        masses: (N_ic, n_nodes) array of positive masses.
    """
    return sample_node_parameter(
        key, n_nodes, N_ic, cfg.mass_min, cfg.mass_max, getattr(cfg, "mass_sampling", "uniform")
    )


def sample_lengths(key: jax.Array, n_nodes: int, N_ic: int, cfg) -> jnp.ndarray:
    """
    Sample per-trajectory rod lengths (pendulum: one rod per joint), mirroring
    ``sample_masses``: reads ``cfg.length_min``, ``cfg.length_max`` and (optionally,
    default "uniform") ``cfg.length_sampling``. Every rod gets its own independent
    draw, so geometry varies along the chain as well as between trajectories.

    Returns:
        lengths: (N_ic, n_nodes) array of positive rod lengths.
    """
    return sample_node_parameter(
        key, n_nodes, N_ic, cfg.length_min, cfg.length_max, getattr(cfg, "length_sampling", "uniform")
    )


def select_observed_masses(key: jax.Array, n: int, hide_fraction: float, keep_endpoints: bool = False) -> jnp.ndarray:
    """
    Choose which of ``n`` nodes are observed, for a partially observed loss.

    Hides ``round(hide_fraction * n)`` nodes (their q AND p are dropped from the
    loss), always keeping at least 2 nodes observed. The choice is size-independent,
    so the same policy applies across differently sized buckets.

    Args:
        key:            JAX random key (make it deterministic per bucket for reproducibility).
        n:              Number of nodes (masses) in this system.
        hide_fraction:  Fraction of nodes to hide. 0 (or n < 3) => all nodes observed.
        keep_endpoints: If True (chains), nodes 0 and n-1 are always observed and
                        hidden nodes are drawn from the interior, so every hidden
                        node keeps an observed neighbour (helps identifiability).

    Returns:
        observed: sorted (n_observed,) int array of observed node (mass) indices.
    """
    n = int(n)
    n_hidden = min(int(round(float(hide_fraction) * n)), max(0, n - 2))
    if n_hidden <= 0:
        return jnp.arange(n)

    candidates = jnp.arange(1, n - 1) if (keep_endpoints and n >= 3) else jnp.arange(n)
    n_hidden = min(n_hidden, int(candidates.shape[0]))
    hidden = jax.random.choice(key, candidates, shape=(n_hidden,), replace=False)
    return jnp.setdiff1d(jnp.arange(n), hidden)


# Initial-condition samplers live with their experiment, not here:
#   sample_initial_conditions_pendulum -> experiments/pendulum/sample_ic.py
#   sample_initial_conditions_lattice  -> experiments/mass_spring_lattice/sample_ic.py
# (chain / grid samplers: experiments/_archive). This module keeps only the
# system-agnostic helpers (split, per-node parameters, observed set, windows).


def extract_random_windows(key, ys, window_steps, n_windows_per_traj=1,
                           offset_min=0, allow_overlap=False):
    """
    Cut fixed-length sub-windows out of longer trajectories, each starting at a
    random offset in time. System-agnostic (pure array bookkeeping).

    Why this is valid: the dynamics here are AUTONOMOUS (the vector field does not
    depend on t), so any sub-window is itself a legitimate trajectory starting at
    t=0. Seeding training on random-offset windows therefore samples the
    on-trajectory (time-average / invariant) distribution of states the model
    actually visits during rollout, instead of only the sampled release states.

    Args:
        ys:                 (N, T_gen, D) full generated trajectories.
        window_steps (W):   length of each extracted window (>= 2, <= T_gen - offset_min).
        n_windows_per_traj: how many windows to cut from each trajectory.
        offset_min:         earliest allowed window start (a burn-in floor; 0 = none).
        allow_overlap:      When n_windows_per_traj > 1: False (default) places the
                            windows in DISJOINT slots (one per equal time-bin, each
                            randomly displaced inside its bin) so they never overlap;
                            requires each bin to be at least W wide. True draws every
                            start independently in [offset_min, T_gen - W], so windows
                            may overlap. Ignored when n_windows_per_traj == 1.

    Returns:
        windows: (N * n_windows_per_traj, W, D). Window w of trajectory i is at row
                 i * n_windows_per_traj + w, aligned with src_idx.
        src_idx: (N * n_windows_per_traj,) int — the original trajectory index each
                 window came from (for aligning per-trajectory masses / energy labels).
    """
    N, T_gen, D = ys.shape
    W = int(window_steps)
    n_win = int(n_windows_per_traj)
    offset_min = int(offset_min)

    usable = T_gen - offset_min                       # steps available for placing a window
    if W < 2:
        raise ValueError(f"window_steps must be >= 2, got {W}.")
    if W > usable:
        raise ValueError(
            f"window_steps ({W}) must be <= T_gen - offset_min ({usable}); "
            f"reduce window_steps/offset_min or generate longer trajectories "
            f"(T_gen={T_gen})."
        )

    if allow_overlap or n_win == 1:
        # Independent random starts in [offset_min, T_gen - W]; may overlap (n_win>1).
        starts = offset_min + jax.random.randint(key, (N, n_win), 0, usable - W + 1)
    else:
        # Non-overlapping: one window per equal time-bin, randomly placed inside it.
        bin_width = usable // n_win
        if bin_width < W:
            raise ValueError(
                f"non-overlapping windows need (T_gen - offset_min)//n_windows_per_traj "
                f">= window_steps: got bin_width={bin_width} < W={W}. Reduce "
                f"n_windows_per_traj/window_steps, generate longer trajectories, or set "
                f"allow_overlap=True."
            )
        window_displacement = jax.random.randint(key, (N, n_win), 0, bin_width - W + 1)
        bin_starts = offset_min + jnp.arange(n_win) * bin_width        # (n_win,)
        starts = bin_starts[None, :] + window_displacement            # (N, n_win)

    def _one_traj(traj, starts_row):                  # traj (T_gen, D), starts_row (n_win,)
        return jax.vmap(
            lambda s: jax.lax.dynamic_slice_in_dim(traj, s, W, axis=0)
        )(starts_row)                                 # (n_win, W, D)

    windows = jax.vmap(_one_traj)(ys, starts)         # (N, n_win, W, D)
    windows = windows.reshape(N * n_win, W, D)
    src_idx = jnp.repeat(jnp.arange(N), n_win)
    return windows, src_idx
