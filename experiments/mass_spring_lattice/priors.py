"""
Hidden-IC priors for the mass-spring lattice (mode B).

The chain's prior (src.utils.make_position_interp_prior) interpolates hidden
POSITIONS along the node index. That works on a 1D chain because the rest
positions are evenly spaced on a line, but it has no meaning in 2D/3D and fails
at a lattice boundary: a corner node's neighbours all lie on its inward side, so
the mean of their positions sits ~0.6 spacing inside the corner.

The lattice prior therefore interpolates DISPLACEMENTS, using the known rest
geometry (rest positions + connectivity of any geometry, regular or irregular):

    prior_q(h) = q_rest(h) + mean_{j in N(h), j observed} [ q(j) - q_rest(j) ]
    prior_p(h) = 0

where N(h) are the lattice neighbours of hidden node h. For an interior chain
node this equals the chain's position interpolation (evenly spaced rest
positions); for boundary nodes it averages whichever neighbours exist and are
observed; a hidden node with NO observed neighbour gets its rest position (zero
displacement). Momenta are seeded by zero, as in the chain.
"""
import jax.numpy as jnp
import numpy as np
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)



def make_lattice_displacement_prior(cfg, geometry, hidden_indices, observed_nodes):
    """
    Build the hidden-IC prior function for the given geometry (regular lattice or
    irregular graph: only rest_positions and connectivity are used).

    Args:
        cfg:            full Hydra config (reads cfg.training.use_ic_prior).
        geometry:       geometry.Geometry (rest_positions (n_nodes, dim),
                        connectivity (n_springs, 2)).
        hidden_indices: (n_hidden,) flat STATE indices that are hidden (sorted
                        ascending, as train.py builds them).
        observed_nodes: list of observed NODE (flat) indices, already resolved by
                        train.py from data.observed_masses (list or "surface").

    Returns:
        prior(y0) -> (n_hidden,) aligned with hidden_indices, suitable as
        train_curriculum's hidden_prior_fn; or None when
        cfg.training.use_ic_prior is false (ablation: the encoder predicts the
        hidden IC from scratch). Training and the eval notebook both build the
        prior through this function, so the flag controls both consistently.
    """
    if not bool(cfg.training.get("use_ic_prior", True)):
        return None

    n_nodes   = int(geometry.n_nodes)
    dim       = int(geometry.dim)
    state_dim = 2 * n_nodes * dim

    observed_nodes = sorted(int(m) for m in observed_nodes)
    observed_set   = set(observed_nodes)
    hidden_nodes   = [m for m in range(n_nodes) if m not in observed_set]

    # Rest positions (n_nodes, dim) and the undirected neighbour lists.
    q_rest = jnp.asarray(geometry.rest_positions, dtype=jnp.float32)
    edges  = np.asarray(geometry.connectivity)
    neighbours = {i: [] for i in range(n_nodes)}
    for a, b in edges:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))

    # For every hidden node: its observed neighbours (may be empty).
    obs_nbrs = {h: [j for j in neighbours[h] if j in observed_set] for h in hidden_nodes}
    n_isolated = sum(1 for h in hidden_nodes if len(obs_nbrs[h]) == 0)
    if n_isolated:
        print(f"[lattice prior] {n_isolated} hidden node(s) have no observed neighbour; "
              "their prior is the rest position (zero displacement).")

    # Averaging matrix W (n_hidden_nodes, n_nodes): row h averages its observed neighbours.
    W = np.zeros((len(hidden_nodes), n_nodes), dtype=np.float32)
    for r, h in enumerate(hidden_nodes):
        if obs_nbrs[h]:
            W[r, obs_nbrs[h]] = 1.0 / len(obs_nbrs[h])
    W = jnp.asarray(W)
    hidden_nodes_arr = jnp.asarray(hidden_nodes, dtype=jnp.int32)
    hidden_indices   = jnp.asarray(hidden_indices)

    def hidden_prior_fn(y0):                                   # y0: (state,) -> prior: (n_hidden,)
        q = y0[:n_nodes * dim].reshape(n_nodes, dim)
        disp = q - q_rest                                      # (n_nodes, dim); hidden rows unused
        q_hidden = q_rest[hidden_nodes_arr] + W @ disp         # (n_hidden_nodes, dim)
        # Assemble a full-state prior, then read the hidden slots in hidden_indices order.
        full = jnp.zeros((state_dim,))
        full = full.at[:n_nodes * dim].set(
            jnp.zeros((n_nodes, dim)).at[hidden_nodes_arr].set(q_hidden).reshape(-1)
        )                                                      # momenta stay 0
        return full[hidden_indices]

    return hidden_prior_fn
