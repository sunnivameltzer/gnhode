"""
PendulumGraphICEncoder: the hidden-IC encoder for the planar N-pendulum.

Selected by ``training.encoder_type: graph_pendulum`` (src/utils.py: build_model).
Split out of ic_encoder.py (2026-10-08) so that changes to this encoder are
visible per file in the history. The other encoders live in:
  src/models/ic_encoder.py           HiddenICEncoder (flat MLP), GraphICEncoder
                                     (chain/grid), _unit_gain_mlp
  src/models/lattice_ic_encoder.py   LatticeGraphICEncoder
"""
import jax
import jax.numpy as jnp
import equinox as eqx

from src.models.ic_encoder import _unit_gain_mlp


class PendulumGraphICEncoder(eqx.Module):
    """
    Message-passing hidden-IC encoder for the planar N-pendulum (size-agnostic).

    Same encode -> n_passes of message passing -> per-node readout structure as
    GraphICEncoder, with the features the pendulum physics actually depends on
    (mirroring GraphHNNPendulum, see the note on chain-reversal symmetry there):

        node  : [flattened K-step (theta, p / p_scale) window (2*dim*K),
                 observed flag (1), mass (1), cumulative hanging mass m_cumul (1),
                 rod length (1)]
        edge  : [rod length of sender, rod length of receiver,
                 m_cumul of the LOWER joint]

    m_cumul_i = sum_{j>=i} m_j is the coefficient that appears in the true
    Hamiltonian (V = -g sum m_cumul_j l_j cos theta_j, M_jk = m_cumul_max(j,k) l_j l_k
    cos dtheta). Without it every node/edge of a homogeneous pendulum has identical
    features, so the encoder would be exactly invariant under reversing the chain
    and could not tell the top joint's history from the bottom's. Assumes joints
    are ordered top (0) -> bottom (n-1), as in build_pendulum_connectivity.

    ``p_scale`` is the same fixed momentum scale the HNN uses (data std of the
    momentum block, set at build time and saved in the checkpoint), so the encoder
    sees O(1) inputs. Angles enter raw (fine for the non-looping regime; switch to
    sin/cos if trained on trajectories that wrap).

    Conditioning (see _unit_gain_mlp): all MLPs use tanh with Xavier init so the
    encoder is input-sensitive from the first step, and the node/edge residual
    streams are LayerNorm-ed before every MLP that reads them ("pre-norm").
    Why the LayerNorm: the residual updates v = v + f(v), e = e + g(e) let the
    stream's magnitude grow during training; without normalisation the tanh
    layers downstream saturated (pre-activations 8-22, 80-100% of units at
    |tanh|>0.99 in the 2026-09-26 runs) and the encoder output became a constant
    with zero gradient. LayerNorm keeps every MLP's input at unit scale whatever
    the stream does. 

    Call signature: ``encoder(node_hist, observed_mask, params)`` exactly as
    GraphICEncoder, with ``params`` a PendulumSystemParams (masses, lengths,
    connectivity). Returns per-node (theta, p) of shape (n_nodes, 2*dim); the seeding
    keeps only the HIDDEN nodes' outputs.
    """
    node_encoder: eqx.nn.MLP
    edge_encoder: eqx.nn.MLP
    edge_net:     eqx.nn.MLP
    node_net:     eqx.nn.MLP
    readout:      eqx.nn.MLP
    norm_v_edge:  eqx.nn.LayerNorm   # node state as seen by the edge net
    norm_e:       eqx.nn.LayerNorm   # edge state as seen by the edge net
    norm_v_node:  eqx.nn.LayerNorm   # node state as seen by the node net
    norm_agg:     eqx.nn.LayerNorm   # aggregated messages as seen by the node net
    norm_read:    eqx.nn.LayerNorm   # node state as seen by the readout
    p_scale:   jnp.ndarray
    input_dim: int
    K: int
    n_passes: int

    def __init__(self, key, input_dim, K, hidden_dim=128, depth=2, n_passes=2, p_scale=1.0):
        self.input_dim = input_dim
        self.K = K
        self.n_passes = n_passes
        self.p_scale = jnp.asarray(float(p_scale))
        k_ne, k_ee, k_e, k_n, k_rd = jax.random.split(key, 5)

        # Node feature = window (2*dim*K) + observed flag + mass + m_cumul + length (4).
        self.node_encoder = _unit_gain_mlp(k_ne, 2 * input_dim * K + 4, hidden_dim, hidden_dim, depth)
        # Edge feature = [l_sender, l_receiver, m_cumul of the lower joint].
        self.edge_encoder = _unit_gain_mlp(k_ee, 3, hidden_dim, hidden_dim, depth)
        self.edge_net     = _unit_gain_mlp(k_e, 3 * hidden_dim, hidden_dim, hidden_dim, depth)
        self.node_net     = _unit_gain_mlp(k_n, 2 * hidden_dim, hidden_dim, hidden_dim, depth)
        # Per-node readout -> (theta, p) estimate (linear final layer).
        self.readout      = _unit_gain_mlp(k_rd, hidden_dim, 2 * input_dim, hidden_dim, depth)
        # Zero-init the readout's LAST layer so the encoder starts exactly at the data
        # mean (theta = 0, p = 0 for every node) and moves out by gradient. With a
        # random last layer the initial hidden-IC guess had an offset of ~0.7 rad, i.e.
        # every sample started near the EDGE of its loss basin, zero-init fixed it
        # (hidden-momentum corr 0.98 vs stuck, 2026-09-27).
        last = self.readout.layers[-1]
        self.readout = eqx.tree_at(lambda m: m.layers[-1].weight, self.readout, jnp.zeros_like(last.weight))
        # Pre-norm LayerNorms (no trainable scale/offset needed for the fix; keep the
        # defaults, which include them, so the network can undo the norm if useful).
        self.norm_v_edge = eqx.nn.LayerNorm(hidden_dim)
        self.norm_e      = eqx.nn.LayerNorm(hidden_dim)
        self.norm_v_node = eqx.nn.LayerNorm(hidden_dim)
        self.norm_agg    = eqx.nn.LayerNorm(hidden_dim)
        self.norm_read   = eqx.nn.LayerNorm(hidden_dim)

    def __call__(self, node_hist, observed_mask, params):
        n_nodes = node_hist.shape[0]
        dim     = self.input_dim
        p_scale = jax.lax.stop_gradient(self.p_scale)   # fixed constant, not a trainable weight

        # ── ENCODE ────────────────────────────────────────────────────────────
        # node_hist: (n_nodes, K, 2*dim) = [theta, p] per step; scale the momentum half.
        q_hist = node_hist[..., :dim]
        p_hist = node_hist[..., dim:] / p_scale
        flat    = jnp.concatenate([q_hist, p_hist], axis=-1).reshape(n_nodes, -1)  # (n_nodes, 2*dim*K)
        masses  = jnp.asarray(params.masses).reshape(n_nodes, 1)
        lengths = jnp.asarray(params.lengths).reshape(n_nodes, 1)
        m_cumul = jnp.cumsum(masses[::-1, 0])[::-1].reshape(n_nodes, 1)   # sum_{j>=i} m_j
        obs     = observed_mask.reshape(n_nodes, 1)
        v = jax.vmap(self.node_encoder)(
            jnp.concatenate([flat, obs, masses, m_cumul, lengths], axis=-1)
        )                                                             # (n_nodes, hidden_dim)

        edges     = jnp.asarray(params.connectivity)                 # (n_edges, 2)
        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)  # both orientations
        senders   = directed[:, 0]
        receivers = directed[:, 1]
        e = jax.vmap(self.edge_encoder)(
            jnp.concatenate(
                [lengths[senders], lengths[receivers], m_cumul[jnp.maximum(senders, receivers)]],
                axis=-1,
            )
        )                                                             # (2*n_edges, hidden_dim)

        # ── PROCESS (message passing: observed info flows to hidden nodes) ─────
        # Pre-norm residual blocks: each MLP reads a LayerNorm-ed copy of the
        # stream, the residual add keeps the un-normalised stream.
        for _ in range(self.n_passes):
            vn = jax.vmap(self.norm_v_edge)(v)
            en = jax.vmap(self.norm_e)(e)
            e = e + jax.vmap(self.edge_net)(
                jnp.concatenate([en, vn[senders], vn[receivers]], axis=-1)
            )
            agg = jax.ops.segment_sum(e, receivers, num_segments=n_nodes)
            v = v + jax.vmap(self.node_net)(
                jnp.concatenate([jax.vmap(self.norm_v_node)(v), jax.vmap(self.norm_agg)(agg)], axis=-1)
            )

        # ── READOUT: per-node (theta, p)
        return jax.vmap(self.readout)(jax.vmap(self.norm_read)(v))
