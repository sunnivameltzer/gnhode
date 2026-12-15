import jax
import jax.numpy as jnp
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from experiments.pendulum.vector_fields import mass_matrix


def sample_initial_conditions_pendulum(
    key: jax.Array,
    cfg: dict,
    n_nodes: int = None,
    masses: jnp.ndarray = None,
    lengths: jnp.ndarray = None,
    N_ic: int = None,
) -> jnp.ndarray:
    """
    Sample N_ic initial conditions for an N-pendulum (a chain of rigid rods).

    Each joint gets a release ANGLE θ_i and an angular VELOCITY θ̇_i, drawn
    uniformly from configurable ranges. The angles are measured from the DOWNWARD
    vertical, so θ = 0 is hanging straight down (the stable equilibrium); starting
    near there with little or no velocity keeps the early dynamics mild before the
    system is pushed into full chaos.

    The state the rest of the pipeline expects stores CONJUGATE MOMENTA, not
    angular velocities, so each sample is converted with p = M(θ) θ̇ using the true
    mass matrix (``vector_fields.mass_matrix``). Released from rest (θ̇ = 0) this
    gives p = 0. There is NO zero-total-momentum shift here (unlike the chain): a
    pendulum hangs from a fixed pivot, so total momentum is not conserved and there
    is no centre-of-mass frame to move into.

    Config knobs (read from ``cfg``; all optional, with mild defaults so a minimal
    config still runs — widen them later to make the data more energetic/chaotic):
        angle_min, angle_max       : uniform range for release angles θ_i [rad]
                                     (default -0.5 .. 0.5).
        thetadot_min, thetadot_max : uniform range for angular velocities θ̇_i
                                     [rad/s] (default 0 .. 0 → released from rest).
        masses, lengths            : per-joint bob masses / rod lengths (length
                                     n_nodes). Fixed across the dataset when read
                                     from the config; pass them explicitly to
                                     override (size buckets, or per-trajectory
                                     values — see below).
        n_nodes_train[0], N_ic     : system size and number of trajectories, as in
                                     the chain sampler.

    ``n_nodes``, ``masses``, ``lengths`` and ``N_ic`` may be passed explicitly to
    override the config (e.g. to build per-size buckets). When left as None they
    fall back to the config.

    Per-trajectory parameters (``vary_masses`` / ``vary_lengths``): ``masses`` and
    ``lengths`` may also be (N_ic, n_nodes) arrays, one row per trajectory (as
    returned by ``src.sampling.sample_masses`` / ``sample_lengths``). Each sample's
    momenta are then computed with ITS OWN mass matrix, so p = M(θ; m_i, l_i) θ̇ is
    consistent with the parameters that trajectory is later integrated with. A 1-D
    array (or the config values) is shared by every trajectory, as before.

    Args:
        key:     JAX random key.
        cfg:     Config exposing the knobs above (typically ``cfg.data``).
        n_nodes: Optional override for the number of joints.
        masses:  Optional (n_nodes,) or (N_ic, n_nodes) override for the bob masses.
        lengths: Optional (n_nodes,) or (N_ic, n_nodes) override for the rod lengths.
        N_ic:    Optional override for the number of trajectories.

    Returns:
        y0s: (N_ic, 2*n_nodes) array
             [θ_0, ..., θ_{n_nodes-1}, p_0, ..., p_{n_nodes-1}]
             matching the [q, p] layout of true_hamiltonian / true_vector_field.
    """
    n_nodes = int(n_nodes if n_nodes is not None else cfg.n_nodes_train[0])
    N_ic = int(cfg.N_ic if N_ic is None else N_ic)

    masses  = jnp.asarray(masses  if masses  is not None else cfg.masses)
    lengths = jnp.asarray(lengths if lengths is not None else cfg.lengths)
    # Broadcast shared (n_nodes,) parameters to one row per trajectory, so the
    # momentum conversion below can always vmap over (theta, thetadot, m, l).
    if masses.ndim == 1:
        masses = jnp.broadcast_to(masses, (N_ic, n_nodes))
    if lengths.ndim == 1:
        lengths = jnp.broadcast_to(lengths, (N_ic, n_nodes))
    if masses.shape != (N_ic, n_nodes) or lengths.shape != (N_ic, n_nodes):
        raise ValueError(
            f"masses/lengths must have shape ({n_nodes},) or ({N_ic}, {n_nodes}); "
            f"got masses {masses.shape}, lengths {lengths.shape}."
        )

    # Sampling ranges (defaults keep the pendulum near the stable, mild regime).
    angle_min    = float(getattr(cfg, "angle_min", -0.5))
    angle_max    = float(getattr(cfg, "angle_max",  0.5))
    thetadot_min = float(getattr(cfg, "thetadot_min", 0.0))
    thetadot_max = float(getattr(cfg, "thetadot_max", 0.0))

    key_theta, key_thetadot = jax.random.split(key, 2)

    theta    = jax.random.uniform(key_theta,    (N_ic, n_nodes), minval=angle_min,    maxval=angle_max)
    thetadot = jax.random.uniform(key_thetadot, (N_ic, n_nodes), minval=thetadot_min, maxval=thetadot_max)

    # Conjugate momenta p = M(θ) θ̇, per sample (M depends on that sample's angles
    # and, when they vary, on its own masses and rod lengths).
    to_momentum = lambda th, thd, m, l: mass_matrix(th, m, l) @ thd
    momenta = jax.vmap(to_momentum)(theta, thetadot, masses, lengths)   # (N_ic, n_nodes)

    return jnp.concatenate([theta, momenta], axis=-1)                   # (N_ic, 2*n_nodes)
