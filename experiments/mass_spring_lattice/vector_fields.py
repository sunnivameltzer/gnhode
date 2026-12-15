import jax
import jax.numpy as jnp
import numpy as np
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from experiments.mass_spring_lattice.systemparams import LatticeSystemParams

# ── Geometry helpers ───────────────────────────────────────────────────────────
#
# Indexing convention (single source of truth for the whole experiment):
#   shape = (n_x, n_y[, n_z]); node with integer coordinates (ix, iy, iz) has
#   flat index  ix + n_x * (iy + n_y * iz)   -- x fastest, then y, then z.
#   For dim = 2 this is exactly the old grid layout (flat = col + n_cols * row).


def lattice_node_coords(shape) -> np.ndarray:
    """
    Integer lattice coordinates of every node, in flat-index order.

    Returns:
        coords: (n_nodes, dim) int array; coords[i] = (ix, iy[, iz]) of node i.
    """
    shape = [int(s) for s in shape]
    n_nodes = int(np.prod(shape))
    idx = np.arange(n_nodes)
    coords, rem = [], idx
    for n_axis in shape:                 # peel off x first (fastest), then y, then z
        coords.append(rem % n_axis)
        rem = rem // n_axis
    return np.stack(coords, axis=-1)


def build_lattice_connectivity(shape) -> jnp.ndarray:
    """
    Edge list of the nearest-neighbour lattice with the given shape.

    Each undirected spring appears exactly once. Loop order: for each node in
    flat-index order, the spring to its +x neighbour, then +y, then +z (each only
    if that neighbour exists). This generalises the grid's "horizontal, then
    vertical" order and matches build_lattice_rest_lengths exactly.

    Args:
        shape: (n_x, n_y[, n_z]) nodes per axis (len(shape) = spatial dimension).

    Returns:
        connectivity: (n_springs, 2) int array of [node_i, node_j] pairs.
    """
    shape = [int(s) for s in shape]
    coords = lattice_node_coords(shape)
    strides = np.cumprod([1] + shape[:-1])          # flat-index step per axis: [1, n_x, n_x*n_y]
    edges = []
    for i, c in enumerate(coords):
        for axis, n_axis in enumerate(shape):
            if c[axis] + 1 < n_axis:
                edges.append([i, i + int(strides[axis])])
    return jnp.array(edges, dtype=jnp.int32)


def build_lattice_rest_lengths(shape, spacing: float) -> jnp.ndarray:
    """
    Natural rest length of every spring: the neighbour spacing, identical on all
    axes. Loop order matches build_lattice_connectivity, so entry k belongs to
    edge k.

    Args:
        shape:   (n_x, n_y[, n_z]) nodes per axis.
        spacing: neighbour distance [m] (= rest length of every spring).

    Returns:
        rest_lengths: (n_springs,) float array.
    """
    n_springs = int(build_lattice_connectivity(shape).shape[0])
    return jnp.full((n_springs,), float(spacing))


def lattice_extent(shape, spacing: float) -> np.ndarray:
    """Physical extent of the lattice per axis: spacing * (n_axis - 1)."""
    return np.array([float(spacing) * (int(s) - 1) for s in shape])


# ── Hamiltonian ────────────────────────────────────────────────────────────────

def true_hamiltonian(
    q: jnp.ndarray,
    p: jnp.ndarray,
    params: LatticeSystemParams,
) -> jnp.ndarray:
    """
    H = T + V for the mass-spring lattice (any spatial dimension).

    Kinetic energy (always):
        T = Σ_i  |p_i|² / (2 m_i)

    Potential energy (chosen by params.spring_type):
        linear    → V = Σ_e  (k_e / 2) (l_e − l0_e)²
        nonlinear → V = Σ_e  (k_e / 2) (l_e − l0_e)²  +  (β / 4) (l_e − l0_e)⁴

    Args:
        q:      (n_nodes, dim) positions.
        p:      (n_nodes, dim) momenta.
        params: LatticeSystemParams.

    Returns:
        Scalar H(q, p).
    """
    # Kinetic energy
    T = jnp.sum(jnp.sum(p ** 2, axis=-1) / (2.0 * params.masses))

    # Pairwise spring extensions
    i_nodes    = params.connectivity[:, 0]
    j_nodes    = params.connectivity[:, 1]
    diff       = q[j_nodes] - q[i_nodes]                    # (n_springs, dim)
    lengths    = jnp.linalg.norm(diff, axis=-1)             # (n_springs,)
    extensions = lengths - params.rest_lengths              # (n_springs,)

    # Potential energy
    if params.spring_type == "linear":
        # Hookean spring:  V = 1/2 k δ²   (force F = -k δ)
        V = jnp.sum(0.5 * params.spring_constants * extensions ** 2)
    else:
        # Anharmonic "hardening" spring (Duffing / FPUT-β type):
        #   V = 1/2 k δ² + 1/4 β δ⁴        (force F = -k δ - β δ³)
        V = jnp.sum(
            0.5 * params.spring_constants * extensions ** 2
            + 0.25 * params.nonlinear_coeff * extensions ** 4
        )

    return T + V


# ── Vector fields ──────────────────────────────────────────────────────────────

def true_vector_field(t: float, y: jnp.ndarray, args) -> jnp.ndarray:
    """
    Hamilton's equations for the true lattice mass-spring system.

        dq/dt =  ∂H/∂p
        dp/dt = −∂H/∂q

    Args:
        t:    Current time (unused; required by the ODE solver interface).
        y:    Full flattened state [q, p], shape (2 * dim * n_nodes,).
              Positions occupy the first half, momenta the second half; each
              node's dim components are contiguous.
        args: Tuple (model, params). model is None for the true system.

    Returns:
        dy/dt, same shape as y.
    """
    _, params = args

    n_nodes = params.masses.shape[0]
    dim     = y.shape[0] // (2 * n_nodes)
    q = y[:n_nodes * dim].reshape(n_nodes, dim)
    p = y[n_nodes * dim:].reshape(n_nodes, dim)

    dHdq, dHdp = jax.grad(true_hamiltonian, argnums=(0, 1))(q, p, params)
    dqdt =  dHdp
    dpdt = -dHdq

    return jnp.concatenate([dqdt.reshape(-1), dpdt.reshape(-1)])
