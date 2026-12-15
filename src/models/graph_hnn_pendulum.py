import jax
import jax.numpy as jnp
import equinox as eqx


class GraphHNNPendulum(eqx.Module):
    """
    Graph Hamiltonian Neural Network for the planar N-pendulum.

    Same encode → process (message passing) → decode-then-sum block as
    ``GraphHNNGeneralTransferable``, so the learned Hamiltonian is extensive (a sum
    of per-node and per-edge energies) and therefore size-transferable. What differs
    is the *features*, which are chosen for a pendulum rather than a spring chain:

    1. Absolute angle at the nodes (NOT translation-invariant).
       A spring chain only cares about relative displacements, so the transferable
       model deliberately hides absolute position from its node encoder. A pendulum
       is different: gravity fixes a "down" direction, so the absolute angle θ_i
       carries real potential energy. The node encoder therefore sees θ_i, embedded
       as (sin θ_i, cos θ_i) so the 2π periodicity is built in — the network never
       sees a wrap discontinuity, and ±π are represented as the same point.

    2. Per-node physical parameters as inputs: mass m_i, rod length l_i, gravity g.
       A single shared node network can then represent heterogeneous pendulums
       (different masses / lengths), exactly like the transferable spring model
       feeds mass and stiffness as inputs.

    3. Relative angle at the edges.
       The true kinetic coupling between joints goes through cos(θ_i − θ_j) (it is
       what the mass matrix M(θ) is built from), so each edge sees the relative
       angle embedded as (sin(θ_i − θ_j), cos(θ_i − θ_j)) together with the two rod
       lengths.

    Why message passing is REQUIRED here (n_passes >= 1)
    ----------------------------------------------------
    The pendulum Hamiltonian is NON-separable: the kinetic term ½ pᵀ M(θ)⁻¹ p
    couples q and p through the configuration-dependent mass matrix. With
    ``n_passes = 0`` this model collapses to a sum of independent per-joint and
    per-edge energies, which cannot represent that coupling. Each message-passing
    round lets a joint feel one hop further along the chain, so a joint d hops away
    is only reachable with n_passes >= d. Because M(θ)⁻¹ couples *every* pair, use
    ``n_passes >= n_nodes - 1`` to give the model a chance to represent the full,
    dense coupling of an N-pendulum.

    Pipeline
    --------
    ENCODE (once):
        v_i  = node_encoder([sin θ_i, cos θ_i, p_i, m_i, l_i, g])
        e_ij = edge_encoder([sin(θ_i−θ_j), cos(θ_i−θ_j), l_i, l_j])
    PROCESS (n_passes rounds of a GN block, shared weights, residual):
        e_ij ← e_ij + edge_net([e_ij, v_i, v_j])
        ē_i  = Σ_{j→i} e_ji                          (sum; energy is extensive)
        v_i  ← v_i  + node_net([v_i, ē_i])
    DECODE (per element, then sum → extensive, size-transferable):
        H = Σ_i node_readout(v_i) + Σ_e edge_readout(e_e)

    Each undirected edge generates directed edges in both directions internally; the
    per-edge energy is read out once per *undirected* edge by symmetrically combining
    the two directed latents, so orientation does not matter.

    Notes
    -----
    * softplus (not ReLU) everywhere: the dynamics come from differentiating H, and
      ReLU's zero second derivative destroys the gradients of the learned field.
    * The readout output layers are linear, so H is unconstrained and may be
      negative — as it must be (the gravitational potential is negative).
    """

    node_encoder: eqx.nn.MLP   # [sinθ, cosθ, p, m, l, g]      → v_i  ∈ ℝ^hidden_dim
    edge_encoder: eqx.nn.MLP   # [sinΔθ, cosΔθ, l_i, l_j]       → e_ij ∈ ℝ^hidden_dim
    edge_net:     eqx.nn.MLP   # [e_ij, v_i, v_j]               → edge residual
    node_net:     eqx.nn.MLP   # [v_i, ē_i]                     → node residual
    node_readout: eqx.nn.MLP   # v_i                            → scalar node energy
    edge_readout: eqx.nn.MLP   # e_e                            → scalar edge energy
    n_passes:     int
    input_dim:    int
    hidden_dim:   int
    p_scale:      jnp.ndarray   # fixed momentum input scale (see __init__); NOT trained
    # Static: part of the tree STRUCTURE, not a leaf -> never (de)serialised, so old
    # checkpoints without this field still load. A plain `bool` field would be a
    # leaf that tree_deserialise_leaves tries to READ from the file (EOFError).
    use_cumulative_mass: bool = eqx.field(static=True)

    def __init__(
        self,
        key: jax.Array,
        input_dim: int = 1,
        hidden_dim: int = 64,
        depth: int = 2,
        n_passes: int = 2,
        p_scale: float = 1.0,
        use_cumulative_mass: bool = True,
    ):
        """
        Args:
            key:        JAX random key.
            input_dim:  Number of angle components per joint. A planar pendulum has
                        one scalar angle, so input_dim = 1.
            hidden_dim: Width of the hidden layers and latent size in all MLPs.
            depth:      Number of hidden layers in all MLPs.
            n_passes:   Message-passing rounds. Must be >= 1 (non-separable H); use
                        >= n_nodes-1 to reach the full dense coupling.
            p_scale:    Fixed scale the conjugate momenta are DIVIDED by before they
                        enter the node encoder (e.g. the training-set std of p, which
                        for a triple pendulum is ~2 while sin/cos are O(1)). Puts the
                        momentum input on the O(1) footing the default MLP init
                        assumes. It is a constant, not a learned parameter: stored as
                        an array leaf (so it is serialised with the checkpoint and
                        loaded back by the eval notebook's skeleton) with its gradient
                        stopped in __call__. 1.0 = unchanged behaviour. Note that H is
                        still differentiated w.r.t. the UNscaled p, so Hamilton's
                        equations are unaffected by this choice.
            use_cumulative_mass:
                        If True (default), every node also receives the CUMULATIVE
                        HANGING MASS m_cumul_i = sum_{j >= i} m_j (the total mass at or
                        below joint i), and every edge receives m_cumul of its LOWER
                        joint. Why this is needed: with homogeneous masses/lengths the
                        node and edge features are otherwise identical along the chain,
                        so the whole network is invariant under REVERSING the chain
                        (joint 0 <-> joint n-1). The pendulum is not: joint 0 carries
                        every bob below it, joint n-1 only itself, and m_cumul is
                        exactly the coefficient that appears in both the potential
                        V = -g sum_j m_cumul_j l_j cos(theta_j) and the mass matrix
                        M_jk = m_cumul_max(j,k) l_j l_k cos(theta_j - theta_k). Without
                        it the best the model can learn is the chain-reversal-
                        SYMMETRISED Hamiltonian (a floor that no data/optimiser can
                        remove; diagnosed 2026-09-22). m_cumul is computed from the
                        known masses, so it stays valid for heterogeneous masses and
                        transfers across sizes. False = old features (for loading
                        checkpoints trained before this change).
        """
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.n_passes   = n_passes
        self.p_scale    = jnp.asarray(float(p_scale))
        self.use_cumulative_mass = bool(use_cumulative_mass)
        n_extra = 1 if use_cumulative_mass else 0   # one extra scalar feature per node and per edge

        k_nenc, k_eenc, k_edge, k_node, k_nrd, k_erd = jax.random.split(key, 6)

        # ── ENCODERS ──────────────────────────────────────────────────────────
        # Node: angle embedded as (sin, cos) per component (2*input_dim), momentum
        # (input_dim), plus per-node physical params mass, length, gravity (3).
        self.node_encoder = eqx.nn.MLP(
            in_size=3 * input_dim + 3 + n_extra, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nenc,
        )
        # Edge: relative angle embedded as (sin, cos) per component (2*input_dim),
        # plus the two rod lengths (2).
        self.edge_encoder = eqx.nn.MLP(
            in_size=2 * input_dim + 2 + n_extra, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_eenc,
        )

        # ── PROCESSOR ─────────────────────────────────────────────────────────
        self.edge_net = eqx.nn.MLP(
            in_size=3 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_edge,
        )
        self.node_net = eqx.nn.MLP(
            in_size=2 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_node,
        )

        # ── PER-ELEMENT READOUTS (decode-then-sum → extensive) ────────────────
        self.node_readout = eqx.nn.MLP(
            in_size=hidden_dim, out_size=1,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nrd,
        )
        self.edge_readout = eqx.nn.MLP(
            in_size=hidden_dim, out_size=1,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_erd,
        )

    def __call__(self, y: jnp.ndarray, params) -> jnp.ndarray:
        """
        Evaluate the learned Hamiltonian H(θ, p).

        Args:
            y:      Full flattened state [θ, p], shape (n_nodes * input_dim * 2,).
            params: PendulumSystemParams exposing per-element physical parameters
                    used as input features:
                      params.masses       (n_nodes,)   bob mass per joint
                      params.lengths      (n_nodes,)   rod length per joint
                      params.gravity      scalar       gravitational acceleration
                      params.connectivity (n_edges, 2) undirected joint edge list
                    These are constants w.r.t. y, so jax.grad of H w.r.t. y for
                    Hamilton's equations is unaffected.

        Returns:
            Scalar Hamiltonian H(θ, p).
        """
        n_nodes = y.shape[0] // (2 * self.input_dim)
        q = y[:n_nodes * self.input_dim].reshape(n_nodes, self.input_dim)   # angles θ
        p = y[n_nodes * self.input_dim:].reshape(n_nodes, self.input_dim)   # momenta p

        masses  = jnp.asarray(params.masses).reshape(n_nodes, 1)            # (n_nodes, 1)
        lengths = jnp.asarray(params.lengths).reshape(n_nodes, 1)           # (n_nodes, 1)
        gravity = jnp.broadcast_to(
            jnp.asarray(params.gravity), (n_nodes, 1)
        )                                                                   # (n_nodes, 1)
        edges   = jnp.asarray(params.connectivity)                          # (n_edges, 2)
        n_edges = edges.shape[0]

        # Directed edges: each undirected [i, j] becomes i→j and j→i.
        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)        # (2*n_edges, 2)
        senders   = directed[:, 0]
        receivers = directed[:, 1]

        # ── ENCODE ────────────────────────────────────────────────────────────
        # Absolute angle embedded as (sin, cos) → periodicity built in.
        p_in = p / jax.lax.stop_gradient(self.p_scale)                      # O(1) momentum input; p itself untouched
        node_cumul, edge_cumul = [], []
        if self.use_cumulative_mass:
            # Cumulative hanging mass m_cumul_i = sum_{j>=i} m_j. Assumes joints are
            # indexed top (0) to bottom (n-1), as in vector_fields.mass_matrix and
            # build_pendulum_connectivity. Breaks the (unphysical) chain-reversal
            # symmetry of the features; see __init__.
            m_cumul = jnp.cumsum(masses[::-1, 0])[::-1].reshape(n_nodes, 1)   # (n_nodes, 1)
            node_cumul = [m_cumul]
            # Per directed edge: m_cumul of the LOWER joint = the coefficient of that
            # rod's entry in the mass matrix, M_ij = m_cumul_max(i,j) l_i l_j cos(dtheta).
            edge_cumul = [m_cumul[jnp.maximum(senders, receivers)]]         # (2*n_edges, 1)
        node_inputs = jnp.concatenate(
            [jnp.sin(q), jnp.cos(q), p_in, masses, lengths, gravity] + node_cumul, axis=-1
        )                                                                   # (n_nodes, 3*input_dim+3[+1])
        node_feats = jax.vmap(self.node_encoder)(node_inputs)               # (n_nodes, hidden_dim)

        # Relative angle embedded + both rod lengths [+ m_cumul of the lower joint].
        dq = q[senders] - q[receivers]                                      # (2*n_edges, input_dim)
        edge_inputs = jnp.concatenate(
            [jnp.sin(dq), jnp.cos(dq), lengths[senders], lengths[receivers]] + edge_cumul, axis=-1
        )                                                                   # (2*n_edges, 2*input_dim+2[+1])
        edge_feats = jax.vmap(self.edge_encoder)(edge_inputs)               # (2*n_edges, hidden_dim)

        # ── PROCESS ───────────────────────────────────────────────────────────
        for _ in range(self.n_passes):
            edge_update_inputs = jnp.concatenate(
                [edge_feats, node_feats[senders], node_feats[receivers]], axis=-1
            )                                                               # (2*n_edges, 3*hidden_dim)
            edge_feats = edge_feats + jax.vmap(self.edge_net)(edge_update_inputs)  # (2*n_edges, hidden_dim)

            agg = jax.ops.segment_sum(edge_feats, receivers, num_segments=n_nodes)  # (n_nodes, hidden_dim)

            node_update_inputs = jnp.concatenate([node_feats, agg], axis=-1)  # (n_nodes, 2*hidden_dim)
            node_feats = node_feats + jax.vmap(self.node_net)(node_update_inputs)  # (n_nodes, hidden_dim)

        # ── DECODE (per element, then sum → extensive) ────────────────────────
        node_energy = jnp.sum(jax.vmap(self.node_readout)(node_feats)[:, 0])  # scalar

        # One energy per *undirected* edge: symmetrically combine the two directed
        # latents so orientation does not matter and each rod counts once.
        edge_undirected = edge_feats[:n_edges] + edge_feats[n_edges:]       # (n_edges, hidden_dim)
        edge_energy  = jnp.sum(jax.vmap(self.edge_readout)(edge_undirected)[:, 0])  # scalar

        return node_energy + edge_energy
