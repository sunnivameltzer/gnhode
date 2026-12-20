import jax
import jax.numpy as jnp
import equinox as eqx


class GraphHNNGeneralTransferable(eqx.Module):
    """
    Graph neural network that learns the Hamiltonian of a mass-spring lattice
    (the GNHODE model for the lattice experiments; config name
    ``graph_hnn_transferable``).

    The model is an encode-process-decode graph network (Battaglia et al. 2018;
    Sanchez-Gonzalez et al. 2019) that returns a scalar energy H(q, p). The
    dynamics are obtained by differentiating H (Hamilton's equations), so the
    learned energy is conserved along exact solutions. Two design choices make
    one set of weights usable for different lattices:

    1. Physical parameters are input features.
         node encoder receives  [p_i, m_i]                    (mass per node)
         edge encoder receives  [Δq_ij, ‖Δq_ij‖, k_e, l0_e]   (stiffness, rest length per edge)
       The node and edge functions are shared across the graph, and the
       parameters that distinguish one node or spring from another are inputs,
       not part of the weights. The same model can therefore represent systems
       with different masses, spring constants and rest lengths.

    2. The energy is decoded per element and then summed.
         H = Σ_i node_readout(v_i)  +  Σ_e edge_readout(e_e)
       H is a plain sum of per-node and per-edge energies, so adding nodes or
       edges adds more terms of the same kind. This is what lets the model be
       applied to lattices of other sizes and geometries than it was trained on.

    Translation invariance: the node encoder sees only momenta and masses, and
    positions enter only through the relative vectors Δq_ij in the edge encoder.
    Shifting all nodes by the same vector therefore leaves H unchanged, which
    implies conservation of the total linear momentum.

    Message passing: with ``n_passes = 0`` the model is separable, a per-node
    energy of [p, m] plus a per-edge energy of [Δq, ‖Δq‖, k, l0]. This is the
    setting used for the lattice experiments in the paper, where the true
    Hamiltonian is separable. With ``n_passes >= 1`` the processor mixes the
    node and edge latents, so H can depend on positions and momenta jointly.

    Pipeline
    --------
    ENCODE (once):
        v_i  = node_encoder([p_i, m_i])
        e_ij = edge_encoder([Δq_ij, ‖Δq_ij‖, k_ij, l0_ij])
    PROCESS (n_passes rounds, shared weights, residual updates):
        e_ij ← e_ij + edge_net([e_ij, v_i, v_j])
        ē_i  = Σ_{j→i} e_ji
        v_i  ← v_i  + node_net([v_i, ē_i])
    DECODE (per element, then sum):
        H = Σ_i node_readout(v_i) + Σ_e edge_readout(e_e)

    Each undirected edge in the input edge list generates directed edges in both
    directions internally (for message passing). The per-edge energy is read out
    once per undirected edge, by symmetrically combining the two directed edge
    latents, so each spring contributes exactly one energy term regardless of
    orientation.

    Notes
    -----
    * softplus (not ReLU) everywhere: the dynamics come from differentiating H, and
      ReLU's zero second derivative destroys the gradients of the learned field.
    * The readout output layers are linear, so H is unconstrained and may be
      negative.
    * The input features are not normalised here. Masses, spring constants, rest
      lengths, distances and momenta are of order 1 in the current configs.
    """

    node_encoder: eqx.nn.MLP   # [p_i, m_i]                 → v_i  ∈ ℝ^hidden_dim
    edge_encoder: eqx.nn.MLP   # [Δq, ‖Δq‖, k, l0]          → e_ij ∈ ℝ^hidden_dim
    edge_net:     eqx.nn.MLP   # [e_ij, v_i, v_j]           → edge residual ∈ ℝ^hidden_dim
    node_net:     eqx.nn.MLP   # [v_i, ē_i]                 → node residual ∈ ℝ^hidden_dim
    node_readout: eqx.nn.MLP   # v_i                        → scalar node energy
    edge_readout: eqx.nn.MLP   # e_e                        → scalar edge energy
    n_passes:     int
    input_dim:    int
    hidden_dim:   int

    def __init__(
        self,
        key: jax.Array,
        input_dim: int = 2,
        hidden_dim: int = 64,
        depth: int = 2,
        n_passes: int = 2,
    ):
        """
        Args:
            key:        JAX random key.
            input_dim:  Spatial dimension of positions and momenta (1 chain, 2 grid/ring).
            hidden_dim: Width of the hidden layers and latent size in all MLPs.
            depth:      Number of hidden layers in all MLPs.
            n_passes:   Number of message-passing rounds. 0 → featurized separable
                        baseline; >= 1 → non-separable with multi-hop coupling.
        """
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.n_passes   = n_passes

        keys = jax.random.split(key, 6)
        k_nenc, k_eenc, k_edge, k_node, k_nrd, k_erd = keys

        # ── ENCODERS ──────────────────────────────────────────────────────────
        # Node encoder: momentum + mass (no absolute position → translation invariant)
        self.node_encoder = eqx.nn.MLP(
            in_size=input_dim + 1,                    # [p_i (input_dim), m_i (1)]
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_nenc,
        )
        # Edge encoder: relative geometry + spring parameters
        self.edge_encoder = eqx.nn.MLP(
            in_size=input_dim + 3,                # [Δq (input_dim), ‖Δq‖ (1), k (1), l0 (1)]
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_eenc,
        )

        # ── PROCESSOR ─────────────────────────────────────────────────────────
        self.edge_net = eqx.nn.MLP(
            in_size=3 * hidden_dim,                   # [e_ij, v_sender, v_receiver]
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_edge,
        )
        self.node_net = eqx.nn.MLP(
            in_size=2 * hidden_dim,                   # [v_i, aggregated edges]
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_node,
        )

        # ── PER-ELEMENT READOUTS (decode-then-sum → extensive) ────────────────
        self.node_readout = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_nrd,
        )
        self.edge_readout = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=depth,
            activation=jax.nn.softplus,
            key=k_erd,
        )

    def __call__(self, y: jnp.ndarray, params) -> jnp.ndarray:
        """
        Evaluate the learned Hamiltonian H(q, p).

        Args:
            y:      Full state vector [q, p] flattened, shape (n_nodes * input_dim * 2,).
            params: System-parameter object exposing per-element physical parameters
                    used as input features:
                      params.connectivity     (n_edges, 2) undirected edge list
                      params.masses           (n_nodes,)   mass per node
                      params.spring_constants (n_edges,)   stiffness per edge
                      params.rest_lengths     (n_edges,)   rest length per edge
                    (Both ChainSystemParams and GridSystemParams provide these.)
                    The parameters are constants w.r.t. y, so taking jax.grad of H
                    w.r.t. y for Hamilton's equations is unaffected.

        Returns:
            Scalar Hamiltonian H(q, p).
        """
        n_nodes = y.shape[0] // (2 * self.input_dim)
        q = y[:n_nodes * self.input_dim].reshape(n_nodes, self.input_dim)   # (n_nodes, input_dim)
        p = y[n_nodes * self.input_dim:].reshape(n_nodes, self.input_dim)   # (n_nodes, input_dim)

        masses = jnp.asarray(params.masses).reshape(n_nodes, 1)             # (n_nodes, 1)
        edges  = jnp.asarray(params.connectivity)                          # (n_edges, 2)
        k      = jnp.asarray(params.spring_constants).reshape(-1, 1)        # (n_edges, 1)
        l0     = jnp.asarray(params.rest_lengths).reshape(-1, 1)            # (n_edges, 1)
        n_edges = edges.shape[0]

        # Directed edges: each undirected [i, j] → i→j and j→i. The first n_edges
        # rows keep the original orientation, the last n_edges are reversed.
        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)       # (2*n_edges, 2)
        senders   = directed[:, 0]
        receivers = directed[:, 1]
        k_dir  = jnp.concatenate([k, k],   axis=0)                         # (2*n_edges, 1)
        l0_dir = jnp.concatenate([l0, l0], axis=0)                         # (2*n_edges, 1)

        # ── ENCODE ────────────────────────────────────────────────────────────
        node_inputs = jnp.concatenate([p, masses], axis=-1)                # (n_nodes, input_dim+1)
        v = jax.vmap(self.node_encoder)(node_inputs)                       # (n_nodes, hidden_dim)

        q_rel     = q[senders] - q[receivers]                              # (2*n_edges, input_dim)
        distances = jnp.linalg.norm(q_rel, axis=-1, keepdims=True)         # (2*n_edges, 1)
        edge_inputs = jnp.concatenate([q_rel, distances, k_dir, l0_dir], axis=-1)  # (2*n_edges, input_dim+3)
        e = jax.vmap(self.edge_encoder)(edge_inputs)                       # (2*n_edges, hidden_dim)

        # ── PROCESS ───────────────────────────────────────────────────────────
        for _ in range(self.n_passes):
            edge_update_inputs = jnp.concatenate(
                [e, v[senders], v[receivers]], axis=-1
            )                                                              # (2*n_edges, 3*hidden_dim)
            e = e + jax.vmap(self.edge_net)(edge_update_inputs)            # (2*n_edges, hidden_dim)

            agg = jax.ops.segment_sum(e, receivers, num_segments=n_nodes)  # (n_nodes, hidden_dim)

            node_update_inputs = jnp.concatenate([v, agg], axis=-1)        # (n_nodes, 2*hidden_dim)
            v = v + jax.vmap(self.node_net)(node_update_inputs)            # (n_nodes, hidden_dim)

        # ── DECODE (per element, then sum → extensive) ────────────────────────
        node_energy = jnp.sum(jax.vmap(self.node_readout)(v)[:, 0])        # scalar

        # One energy per *undirected* edge: symmetrically combine the two directed
        # latents so orientation does not matter and each spring counts once.
        e_undirected = e[:n_edges] + e[n_edges:]                           # (n_edges, hidden_dim)
        edge_energy  = jnp.sum(jax.vmap(self.edge_readout)(e_undirected)[:, 0])  # scalar

        return node_energy + edge_energy
