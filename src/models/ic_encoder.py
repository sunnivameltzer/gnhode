"""
Hidden-IC encoders shared by all experiments (mode B).

This file holds HiddenICEncoder (flat MLP), GraphICEncoder (chain/grid spring
systems) and the _unit_gain_mlp init helper. The wrapper that holds a dynamics
model together with its encoder is LearnedICModelWrapper
(src/models/learned_ic_model_wrapper.py). The two
encoders used for the paper's main experiments each have their own file so
that changes to them are visible per file in the history:
  src/models/lattice_ic_encoder.py   LatticeGraphICEncoder  (encoder_type graph_lattice)
  src/models/pendulum_ic_encoder.py  PendulumGraphICEncoder (encoder_type graph_pendulum)
"""
import jax
import jax.numpy as jnp
import equinox as eqx


class HiddenICEncoder(eqx.Module):

    net: eqx.nn.MLP
    K: int
    def __init__(self, key, K, n_obs_state, n_hidden_state, hidden_dim=128, depth=2):
        self.K = K
        self.net = eqx.nn.MLP(in_size=K * n_obs_state, out_size=n_hidden_state,
                              width_size=hidden_dim, depth=depth, key=key)

    def __call__(self, obs_history):
        return self.net(obs_history.reshape(-1))


class GraphICEncoder(eqx.Module):
    """
    Size-agnostic, message-passing encoder that reconstructs hidden-node initial
    conditions from the observed nodes' short history.

    SPRING SYSTEMS ONLY (chain / grid): the edge features are read from
    ``params.spring_constants`` and ``params.rest_lengths``, which the pendulum's
    system params do not have. For the pendulum use ``PendulumGraphICEncoder``
    (``encoder_type: graph_pendulum``, src/models/pendulum_ic_encoder.py); for the
    lattice see ``LatticeGraphICEncoder`` (src/models/lattice_ic_encoder.py).

    Same Graph-Network block as GraphHNNGeneralTransferable (encode -> n_passes of
    message passing -> per-node readout), so it works for ANY number of nodes: the
    MLPs are weight-tied across nodes/edges and aggregation is segment_sum. Unlike
    the flat HiddenICEncoder (whose input/output sizes are locked to one system
    size), this can be trained on one size and run on another.

    Call signature: ``encoder(node_hist, observed_mask, params)`` where
        node_hist     : (n_nodes, K, 2*dim)  each node's first-K [q, p] window,
                        with HIDDEN nodes' rows zeroed (they are unknown),
        observed_mask : (n_nodes,)           1.0 for observed nodes, 0.0 for hidden,
        params        : system params exposing connectivity/masses/spring_constants/
                        rest_lengths (same object the HNN uses).
    Returns per-node (q, p): shape (n_nodes, 2*dim). The seeding keeps only the
    HIDDEN nodes' outputs (observed nodes retain their true values) and adds them to
    the interpolation prior, exactly like the flat encoder.

    n_passes must be >= 1 (info has to flow observed -> hidden); a hidden node d hops
    from the nearest observed node needs n_passes >= d.
    """
    node_encoder: eqx.nn.MLP
    edge_encoder: eqx.nn.MLP
    edge_net:     eqx.nn.MLP
    node_net:     eqx.nn.MLP
    readout:      eqx.nn.MLP
    input_dim: int
    K: int
    n_passes: int

    def __init__(self, key, input_dim, K, hidden_dim=128, depth=2, n_passes=2):
        self.input_dim = input_dim
        self.K = K
        self.n_passes = n_passes
        k_ne, k_ee, k_e, k_n, k_rd = jax.random.split(key, 5)

        # Node feature = flattened [q,p] window (2*dim*K) + observed flag (1) + mass (1).
        self.node_encoder = eqx.nn.MLP(
            in_size=2 * input_dim * K + 2, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_ne,
        )
        # Edge feature = known geometry: [rest_length, spring_constant].
        self.edge_encoder = eqx.nn.MLP(
            in_size=2, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_ee,
        )
        self.edge_net = eqx.nn.MLP(
            in_size=3 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_e,
        )
        self.node_net = eqx.nn.MLP(
            in_size=2 * hidden_dim, out_size=hidden_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_n,
        )
        # Per-node readout -> (q, p) estimate (linear final layer, so it can be signed).
        self.readout = eqx.nn.MLP(
            in_size=hidden_dim, out_size=2 * input_dim,
            width_size=hidden_dim, depth=depth, activation=jax.nn.softplus, key=k_rd,
        )

    def __call__(self, node_hist, observed_mask, params):
        n_nodes = node_hist.shape[0]

        # ── ENCODE ────────────────────────────────────────────────────────────
        flat   = node_hist.reshape(n_nodes, -1)                       # (n_nodes, 2*dim*K)
        masses = jnp.asarray(params.masses).reshape(n_nodes, 1)
        obs    = observed_mask.reshape(n_nodes, 1)
        v = jax.vmap(self.node_encoder)(
            jnp.concatenate([flat, obs, masses], axis=-1)
        )                                                             # (n_nodes, hidden_dim)

        edges = jnp.asarray(params.connectivity)                     # (n_edges, 2)
        k     = jnp.asarray(params.spring_constants).reshape(-1, 1)
        l0    = jnp.asarray(params.rest_lengths).reshape(-1, 1)
        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)  # both orientations
        senders   = directed[:, 0]
        receivers = directed[:, 1]
        k_dir  = jnp.concatenate([k, k],   axis=0)
        l0_dir = jnp.concatenate([l0, l0], axis=0)
        e = jax.vmap(self.edge_encoder)(
            jnp.concatenate([l0_dir, k_dir], axis=-1)
        )                                                             # (2*n_edges, hidden_dim)

        # ── PROCESS (message passing: observed info flows to hidden nodes) ─────
        for _ in range(self.n_passes):
            e = e + jax.vmap(self.edge_net)(
                jnp.concatenate([e, v[senders], v[receivers]], axis=-1)
            )
            agg = jax.ops.segment_sum(e, receivers, num_segments=n_nodes)
            v = v + jax.vmap(self.node_net)(jnp.concatenate([v, agg], axis=-1))

        # ── READOUT: per-node (q, p) ──────────────────────────────────────────
        return jax.vmap(self.readout)(v)                             # (n_nodes, 2*dim)


def _unit_gain_mlp(key, in_size, out_size, width, depth, activation=jax.nn.tanh):
    """
    eqx.nn.MLP re-initialised so that each layer roughly PRESERVES the spread of its
    input at init (Xavier-uniform weights, zero biases) instead of shrinking it.

    Why: Equinox's default init (U(+-1/sqrt(fan_in))) plus softplus shrinks the
    input-dependent part of the signal by ~20-30x per MLP. Stacked four deep
    (node encoder -> edge net -> node net -> readout) the hidden node's output was
    numerically CONSTANT across samples at init (measured 2026-09-26), so Adam had
    to inflate the weights along that path to get any signal through, and the
    encoder's gain — and the gradient norm — grew exponentially until it overflowed.
    """
    mlp = eqx.nn.MLP(in_size=in_size, out_size=out_size, width_size=width,
                     depth=depth, activation=activation, key=key)
    new_layers = []
    for i, layer in enumerate(mlp.layers):
        key, k = jax.random.split(key)
        fan_in, fan_out = layer.weight.shape[1], layer.weight.shape[0]
        limit = jnp.sqrt(6.0 / (fan_in + fan_out))
        w = jax.random.uniform(k, layer.weight.shape, minval=-limit, maxval=limit)
        layer = eqx.tree_at(lambda l: l.weight, layer, w)
        if layer.bias is not None:
            layer = eqx.tree_at(lambda l: l.bias, layer, jnp.zeros_like(layer.bias))
        new_layers.append(layer)
    return eqx.tree_at(lambda m: m.layers, mlp, tuple(new_layers))
