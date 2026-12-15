import jax
import jax.numpy as jnp
import rootutils


rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from experiments.pendulum.systemparams import PendulumSystemParams

# ── Geometry helpers ─────────────────────────────────────────────────────────

def build_pendulum_connectivity(n_nodes: int) -> jnp.ndarray:
    """
    Build the edge list for an N-pendulum (an open chain of joints).

    Joint i is the rod/bob hanging from joint i-1, so the *structural* graph is a
    chain: 0—1—2—…—(n-1). Each undirected edge appears exactly once, in the order
    (0,1), (1,2), …, matching build_chain_connectivity.

    NOTE: this chain is only the *skeleton*. The pendulum's kinetic coupling
    M(θ)⁻¹ is dense — every joint interacts with every other through the mass
    matrix — so a learned model may need message passing (or a denser graph) to
    capture couplings the chain edges don't spell out. The connectivity is used
    by the learned graph model, not by the true dynamics below (which are global).

    Args:
        n_nodes: Number of pendulum links/bobs.

    Returns:
        edges: (n_nodes - 1, 2) int array of undirected joint-to-joint edges.
    """
    edges = [[i, i + 1] for i in range(n_nodes - 1)]
    return jnp.array(edges, dtype=jnp.int32)


# ── Physics helpers ──────────────────────────────────────────────────────────

def cumulative_hanging_mass(masses: jnp.ndarray) -> jnp.ndarray:
    """
    m_cumul[j] = Σ_{i ≥ j} m_i — the total mass hanging at joint j and everything
    below it. This "how much weight is downstream of me" factor appears in both the
    mass matrix and the gravitational potential. Implemented as a reverse cumulative
    sum (cumsum on the reversed masses, reversed back).
    """
    return jnp.cumsum(masses[::-1])[::-1]


def mass_matrix(theta: jnp.ndarray, masses: jnp.ndarray, lengths: jnp.ndarray) -> jnp.ndarray:
    """
    Configuration-dependent mass matrix M(θ) of the N-pendulum.

    The kinetic energy is ½ θ̇ᵀ M(θ) θ̇, so the conjugate momenta are p = M(θ) θ̇
    (this is exactly the relation the IC sampler uses to turn sampled angular
    velocities into the momenta the state vector stores).

        M[j,k] = ( Σ_{i ≥ max(j,k)} m_i ) · l_j · l_k · cos(θ_j − θ_k).

    Symmetric, and positive-definite for physical parameters.

    Args:
        theta:   (n_nodes,) joint angles [rad].
        masses:  (n_nodes,) bob masses.
        lengths: (n_nodes,) rod lengths.

    Returns:
        M: (n_nodes, n_nodes) mass matrix.
    """
    n = theta.shape[0]
    m_cumul = cumulative_hanging_mass(masses)               # (n,) Σ_{i≥j} m_i
    jj, kk = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing="ij")
    shared_mass = m_cumul[jnp.maximum(jj, kk)]              # (n,n) Σ_{i≥max(j,k)} m_i
    ll          = lengths[:, None] * lengths[None, :]       # (n,n) l_j l_k
    cos_diff    = jnp.cos(theta[:, None] - theta[None, :])  # (n,n) cos(θ_j − θ_k)
    return shared_mass * ll * cos_diff                      # (n,n) symmetric SPD


# ── True Hamiltonian ─────────────────────────────────────────────────────────

def true_hamiltonian(
    q: jnp.ndarray,
    p: jnp.ndarray,
    params: PendulumSystemParams,
) -> jnp.ndarray:
    """
    Compute the true Hamiltonian for an N-pendulum (N point bobs on rigid,
    massless rods swinging in a vertical plane under gravity).

    Coordinates
    -----------
    q holds the joint ANGLES θ_i, each measured from the DOWNWARD vertical, so
    θ_i = 0 is link i hanging straight down (the stable equilibrium). p holds the
    CONJUGATE MOMENTA — NOT mass·velocity. For this system p = M(θ) θ̇, so the two
    are related through the configuration-dependent mass matrix and only coincide
    with the usual "momentum" when the pendulum is a single link.

    Physics
    -------
    Writing the bob positions as cumulative sums along the chain
        x_i =  Σ_{j≤i} l_j sin θ_j ,   y_i = − Σ_{j≤i} l_j cos θ_j
    and forming the kinetic energy ½ Σ_i m_i (ẋ_i² + ẏ_i²) gives a quadratic form
    ½ θ̇ᵀ M(θ) θ̇ with the symmetric, configuration-dependent mass matrix

        M[j,k] = ( Σ_{i ≥ max(j,k)} m_i ) · l_j · l_k · cos(θ_j − θ_k).

    The factor Σ_{i ≥ max(j,k)} m_i is the total mass hanging at or below the
    lower of the two joints — the inertia they share. The gravitational potential
    is

        V(θ) = − g · Σ_j ( Σ_{i ≥ j} m_i ) · l_j · cos θ_j.

    In Hamiltonian form (p = M θ̇, so θ̇ = M⁻¹ p) the kinetic energy becomes
    ½ pᵀ M(θ)⁻¹ p, and

        H(θ, p) = ½ pᵀ M(θ)⁻¹ p + V(θ).

    This is NON-separable: M depends on θ, so the kinetic term couples q and p —
    the whole point of moving to the pendulum. Taking jax.grad of H for Hamilton's
    equations differentiates through the matrix solve automatically.

    Args:
        q:      (n_nodes, dim) array of joint angles [rad]. Pendulum angles are
                scalar, so dim must be 1.
        p:      (n_nodes, dim) array of conjugate momenta.
        params: PendulumSystemParams with masses (n_nodes,), lengths (n_nodes,),
                gravity (scalar), connectivity (unused by the true dynamics).

    Returns:
        H: scalar Hamiltonian value.
    """
    # A planar pendulum angle is a single scalar per joint. A spherical pendulum
    # (angles on a sphere) is a different model with its own kinetic structure —
    # fail loudly rather than silently using only the first component.
    dim = q.shape[1]
    if dim != 1:
        raise ValueError(
            f"pendulum is a planar system with scalar angles, but got dim={dim}. "
            "Each joint has a single angle; use dim=1."
        )

    theta = q[:, 0]                      # (n_nodes,) joint angles
    mom   = p[:, 0]                      # (n_nodes,) conjugate momenta
    m     = params.masses               # (n_nodes,)
    l     = params.lengths              # (n_nodes,)
    g     = params.gravity              # scalar

    m_cumul = cumulative_hanging_mass(m)               # (n,) Σ_{i≥j} m_i (for V)
    M       = mass_matrix(theta, m, l)                 # (n,n) same m_cumul rule

    # Kinetic energy ½ pᵀ M⁻¹ p — solve rather than invert (cheaper, better
    # conditioned); jax.grad differentiates through the linear solve.
    kinetic = 0.5 * mom @ jnp.linalg.solve(M, mom)

    # Potential V = − g Σ_j m_cumul[j] l_j cos θ_j  (zero level at the pivots).
    potential = -g * jnp.sum(m_cumul * l * jnp.cos(theta))

    return kinetic + potential


# ── True vector field ────────────────────────────────────────────────────────

def true_vector_field(
    t: float,
    y: jnp.ndarray,
    args,
) -> jnp.ndarray:
    """
    Compute the true vector field (Hamilton's equations) for an N-pendulum.

    Identical structure to the mass-spring chain: the field is the symplectic
    gradient of the Hamiltonian, obtained by autodiff, so no equations of motion
    are hand-derived. Because H is non-separable, dq/dt = ∂H/∂p depends on θ
    (through M⁻¹) — that coupling falls out of jax.grad for free.

    Args:
        t:    Time (unused; the system is autonomous).
        y:    (2 * n_nodes * dim,) flattened state [θ_0..θ_{n-1}, p_0..p_{n-1}].
        args: Tuple (model, params); model is None for the true system, params is
              a PendulumSystemParams object.

    Returns:
        dydt: (2 * n_nodes * dim,) time derivatives [θ̇, ṗ].
    """
    _, params = args
    n_nodes = params.masses.shape[0]
    dim = y.shape[0] // (2 * n_nodes)

    q = y[:n_nodes * dim].reshape((n_nodes, dim))
    p = y[n_nodes * dim:].reshape((n_nodes, dim))

    dHdq, dHdp = jax.grad(true_hamiltonian, argnums=(0, 1))(q, p, params)
    dqdt =  dHdp     #  ∂H/∂p
    dpdt = -dHdq     # −∂H/∂q

    return jnp.concatenate([dqdt.reshape(-1), dpdt.reshape(-1)])
