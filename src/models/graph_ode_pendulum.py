"""
GraphODEPendulum: the non-Hamiltonian counterpart of GraphHNNPendulum (baseline).

Selected by ``model=graph_ode_pendulum``; integrated by ``direct_vector_field``
(src/integration.py). Same file layout rule as the other models: one class per
file, so changes to this baseline are visible on their own in the history.
"""
import jax
import jax.numpy as jnp
import equinox as eqx


class GraphODEPendulum(eqx.Module):
    """
    Graph neural ODE for the planar N-pendulum: GraphHNNPendulum with the scalar
    energy readout replaced by a per-node VECTOR-FIELD readout.

    Everything up to the readout is identical to ``GraphHNNPendulum`` (same node
    features sin/cos theta, p / p_scale, mass, length, gravity [+ m_cumul]; same
    edge features sin/cos of the relative angle, both rod lengths [+ m_cumul of the
    lower joint]; same encode -> n_passes of residual message passing). The only
    difference is the DECODE step:

        HNN:   H = sum_i node_readout(v_i) + sum_e edge_readout(e_e)   (scalar),
               dy/dt = symplectic gradient of H               (conserves H).
        here:  (theta_dot_i, p_dot_i) = node_readout(v_i)     per node,
               dy/dt = [theta_dot_0..n-1, p_dot_0..n-1]       (free; nothing conserved).

    So the comparison HNN vs this model isolates the Hamiltonian structure: same
    information, same graph, same capacity (the edge readout of the HNN is the only
    sub-network that has no counterpart here; edges still act through the messages).
    This is the "OGN" baseline of Sanchez-Gonzalez et al. (2019) built on your
    pendulum features. It is weight-tied across nodes, so it runs on any n and works
    on the bucket path and in mode B unchanged (LearnedICModelWrapper only needs model(y, params)).

    Design choice: the field is fully free — the model is NOT told that theta_dot
    should follow from p. A "second-order" variant that only predicts p_dot would
    smuggle in half of the Hamiltonian structure; keep it as a separate row if wanted.

    Output scale: the readout's last layer is linear. theta_dot is O(1) in the data
    while p_dot can be O(10); the p_dot output is multiplied by p_scale so that the
    network's raw outputs are O(1) for both halves (mirror of the p / p_scale input
    scaling). With p_scale = 1 this is a no-op.
    """

    node_encoder: eqx.nn.MLP
    edge_encoder: eqx.nn.MLP
    edge_net:     eqx.nn.MLP
    node_net:     eqx.nn.MLP
    node_readout: eqx.nn.MLP   # v_i -> (theta_dot_i, p_dot_i / p_scale)
    n_passes:     int
    input_dim:    int
    hidden_dim:   int
    p_scale:      jnp.ndarray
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
        """Same arguments and meaning as GraphHNNPendulum.__init__."""
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.n_passes   = n_passes
        self.p_scale    = jnp.asarray(float(p_scale))
        self.use_cumulative_mass = bool(use_cumulative_mass)
        n_extra = 1 if use_cumulative_mass else 0

        k_nenc, k_eenc, k_edge, k_node, k_nrd = jax.random.split(key, 5)

        self.node_encoder = eqx.nn.MLP(
            in_size=3 * input_dim + 3 + n_extra, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nenc,
        )
        self.edge_encoder = eqx.nn.MLP(
            in_size=2 * input_dim + 2 + n_extra, out_size=hidden_dim,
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
        # Per-node vector-field readout: (theta_dot, p_dot) = 2 * input_dim outputs.
        self.node_readout = eqx.nn.MLP(
            in_size=hidden_dim, out_size=2 * input_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_nrd,
        )

    def __call__(self, y: jnp.ndarray, params) -> jnp.ndarray:
        """
        Evaluate the learned vector field dy/dt at state y.

        Args:
            y:      Full flattened state [theta, p], shape (n_nodes * input_dim * 2,).
            params: PendulumSystemParams (masses, lengths, gravity, connectivity).

        Returns:
            dy/dt, same shape and [theta_dot, p_dot] layout as y.
        """
        n_nodes = y.shape[0] // (2 * self.input_dim)
        q = y[:n_nodes * self.input_dim].reshape(n_nodes, self.input_dim)
        p = y[n_nodes * self.input_dim:].reshape(n_nodes, self.input_dim)
        p_scale = jax.lax.stop_gradient(self.p_scale)

        masses  = jnp.asarray(params.masses).reshape(n_nodes, 1)
        lengths = jnp.asarray(params.lengths).reshape(n_nodes, 1)
        gravity = jnp.broadcast_to(jnp.asarray(params.gravity), (n_nodes, 1))
        edges   = jnp.asarray(params.connectivity)

        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)
        senders   = directed[:, 0]
        receivers = directed[:, 1]

        # ── ENCODE (identical to GraphHNNPendulum) ────────────────────────────
        node_extra, edge_extra = [], []
        if self.use_cumulative_mass:
            m_cumul = jnp.cumsum(masses[::-1, 0])[::-1].reshape(n_nodes, 1)
            node_extra = [m_cumul]
            edge_extra = [m_cumul[jnp.maximum(senders, receivers)]]
        node_inputs = jnp.concatenate(
            [jnp.sin(q), jnp.cos(q), p / p_scale, masses, lengths, gravity] + node_extra, axis=-1
        )
        node_feats = jax.vmap(self.node_encoder)(node_inputs)

        dq = q[senders] - q[receivers]
        edge_inputs = jnp.concatenate(
            [jnp.sin(dq), jnp.cos(dq), lengths[senders], lengths[receivers]] + edge_extra, axis=-1
        )
        edge_feats = jax.vmap(self.edge_encoder)(edge_inputs)

        # ── PROCESS (identical) ───────────────────────────────────────────────
        for _ in range(self.n_passes):
            edge_feats = edge_feats + jax.vmap(self.edge_net)(
                jnp.concatenate([edge_feats, node_feats[senders], node_feats[receivers]], axis=-1)
            )
            agg = jax.ops.segment_sum(edge_feats, receivers, num_segments=n_nodes)
            node_feats = node_feats + jax.vmap(self.node_net)(jnp.concatenate([node_feats, agg], axis=-1))

        # ── DECODE: per-node (theta_dot, p_dot), assembled into the flat [q, p] layout ──
        out = jax.vmap(self.node_readout)(node_feats)                        # (n_nodes, 2*input_dim)
        q_dot = out[:, :self.input_dim]
        p_dot = out[:, self.input_dim:] * p_scale                            # undo the O(1) output scaling
        return jnp.concatenate([q_dot.reshape(-1), p_dot.reshape(-1)])
