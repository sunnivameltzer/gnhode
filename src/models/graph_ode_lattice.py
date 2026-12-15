"""
GraphODETransferable: the non-Hamiltonian counterpart of GraphHNNGeneralTransferable
(baseline for the mass-spring chain / grid / lattice experiments).

Selected by ``model=graph_ode_transferable``; integrated by ``direct_vector_field``
(src/integration.py). One class per file.
"""
import jax
import jax.numpy as jnp
import equinox as eqx


class GraphODETransferable(eqx.Module):
    """
    Graph neural ODE for mass-spring systems: GraphHNNGeneralTransferable with the
    scalar energy readout replaced by a per-node VECTOR-FIELD readout.

    Everything up to the readout is identical to ``GraphHNNGeneralTransferable``:
    node features [p_i, m_i] (no absolute position -> translation invariant), edge
    features [dq_ij, |dq_ij|, k_e, l0_e], same encode -> n_passes of residual
    message passing. The DECODE step differs:

        HNN:   H = sum_i node_readout(v_i) + sum_e edge_readout(e_e)   (scalar),
               dy/dt = symplectic gradient of H               (conserves H).
        here:  (q_dot_i, p_dot_i) = node_readout(v_i)         per node,
               dy/dt = [q_dot, p_dot] flattened               (free; nothing conserved).

    Weight-tied across nodes, so it runs on any size / shape (bucket path, size
    transfer) and in mode B unchanged. Translation invariance is inherited from the
    features: the field depends on positions only through relative displacements.
    Same free-field design choice as GraphODEPendulum (q_dot is not tied to p).
    """

    node_encoder: eqx.nn.MLP
    edge_encoder: eqx.nn.MLP
    edge_net:     eqx.nn.MLP
    node_net:     eqx.nn.MLP
    node_readout: eqx.nn.MLP   # v_i -> (q_dot_i, p_dot_i)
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
        """Same arguments and meaning as GraphHNNGeneralTransferable.__init__."""
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.n_passes   = n_passes
        k_nenc, k_eenc, k_edge, k_node, k_nrd = jax.random.split(key, 5)

        self.node_encoder = eqx.nn.MLP(
            in_size=input_dim + 1, out_size=hidden_dim,                      # [p_i, m_i]
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nenc,
        )
        self.edge_encoder = eqx.nn.MLP(
            in_size=input_dim + 3, out_size=hidden_dim,                      # [dq, |dq|, k, l0]
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_eenc,
        )
        self.edge_net = eqx.nn.MLP(
            in_size=3 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_edge,
        )
        self.node_net = eqx.nn.MLP(
            in_size=2 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_node,
        )
        # Per-node vector-field readout: (q_dot, p_dot) = 2 * input_dim outputs.
        self.node_readout = eqx.nn.MLP(
            in_size=hidden_dim, out_size=2 * input_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nrd,
        )

    def __call__(self, y: jnp.ndarray, params) -> jnp.ndarray:
        """
        Evaluate the learned vector field dy/dt at state y.

        Args:
            y:      Full state [q, p] flattened, shape (n_nodes * input_dim * 2,).
            params: System params exposing connectivity, masses, spring_constants,
                    rest_lengths (chain / grid / lattice).

        Returns:
            dy/dt, same shape and [q_dot, p_dot] layout as y.
        """
        n_nodes = y.shape[0] // (2 * self.input_dim)
        q = y[:n_nodes * self.input_dim].reshape(n_nodes, self.input_dim)
        p = y[n_nodes * self.input_dim:].reshape(n_nodes, self.input_dim)

        masses = jnp.asarray(params.masses).reshape(n_nodes, 1)
        edges  = jnp.asarray(params.connectivity)
        k      = jnp.asarray(params.spring_constants).reshape(-1, 1)
        l0     = jnp.asarray(params.rest_lengths).reshape(-1, 1)

        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)
        senders   = directed[:, 0]
        receivers = directed[:, 1]
        k_dir  = jnp.concatenate([k, k],   axis=0)
        l0_dir = jnp.concatenate([l0, l0], axis=0)

        # ── ENCODE (identical to GraphHNNGeneralTransferable) ─────────────────
        v = jax.vmap(self.node_encoder)(jnp.concatenate([p, masses], axis=-1))
        q_rel     = q[senders] - q[receivers]
        distances = jnp.linalg.norm(q_rel, axis=-1, keepdims=True)
        e = jax.vmap(self.edge_encoder)(jnp.concatenate([q_rel, distances, k_dir, l0_dir], axis=-1))

        # ── PROCESS (identical) ───────────────────────────────────────────────
        for _ in range(self.n_passes):
            e = e + jax.vmap(self.edge_net)(jnp.concatenate([e, v[senders], v[receivers]], axis=-1))
            agg = jax.ops.segment_sum(e, receivers, num_segments=n_nodes)
            v = v + jax.vmap(self.node_net)(jnp.concatenate([v, agg], axis=-1))

        # ── DECODE: per-node (q_dot, p_dot) in the flat [q, p] layout ─────────
        out = jax.vmap(self.node_readout)(v)                                 # (n_nodes, 2*input_dim)
        return jnp.concatenate([out[:, :self.input_dim].reshape(-1), out[:, self.input_dim:].reshape(-1)])
