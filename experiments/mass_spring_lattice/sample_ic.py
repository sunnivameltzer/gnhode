import jax
import jax.numpy as jnp
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)



def sample_initial_conditions_lattice(
    key: jax.Array,
    cfg,
    rest_positions,
    N_ic: int = None,
) -> jnp.ndarray:
    """
    Sample N_ic initial conditions for a mass-spring graph with the given
    stress-free node positions (any geometry: regular lattice or irregular graph).

    Each node starts at its rest position plus independent Gaussian noise with
    standard deviation cfg.noise_std, so every sample is unique. Momenta are drawn
    uniformly from [cfg.momentum_min, cfg.momentum_max] in every component, then
    shifted so the total momentum of each sample is zero (centre-of-mass frame).

    Args:
        key:            JAX random key.
        cfg:            data config (cfg.data) providing N_ic, noise_std,
                        momentum_min, momentum_max.
        rest_positions: (n_nodes, dim) stress-free positions (geometry.rest_positions
                        / LatticeSystemParams.rest_positions).
        N_ic:           override of cfg.N_ic (e.g. N_per_size on the bucket path).

    Returns:
        y0s: (N_ic, 2 * dim * n_nodes) array
             [q_0 (dim comps), ..., q_{n-1} (dim comps), p_0 (dim comps), ..., p_{n-1}]
    """
    N_ic         = int(cfg.N_ic if N_ic is None else N_ic)
    noise_std    = float(cfg.noise_std)
    momentum_min = float(cfg.momentum_min)
    momentum_max = float(cfg.momentum_max)

    base_positions = jnp.asarray(rest_positions, dtype=jnp.float32)          # (n_nodes, dim)
    n_nodes, dim = base_positions.shape

    key_pos, key_mom = jax.random.split(key, 2)

    # Rest positions plus per-sample noise
    pos_noise = jax.random.normal(key_pos, (N_ic, n_nodes, dim)) * noise_std
    positions = base_positions[None, :, :] + pos_noise                        # (N_ic, n_nodes, dim)

    # Momenta — zero total momentum per sample
    momenta = jax.random.uniform(key_mom, (N_ic, n_nodes, dim), minval=momentum_min, maxval=momentum_max)
    momenta = momenta - jnp.mean(momenta, axis=1, keepdims=True)             # enforce sum_i p_i = 0

    return jnp.concatenate(                                                   # (N_ic, 2*dim*n_nodes)
        [positions.reshape(N_ic, dim * n_nodes), momenta.reshape(N_ic, dim * n_nodes)],
        axis=-1,
    )
