"""
LatticeGraphICEncoder: the hidden-IC encoder for the mass-spring LATTICE (2D/3D).

Selected by ``training.encoder_type: graph_lattice`` (src/utils.py: build_model).
Split out of ic_encoder.py (2026-10-08) so that changes to this encoder are
visible per file in the history. The other encoders live in:
  src/models/ic_encoder.py           HiddenICEncoder (flat MLP), GraphICEncoder
                                     (chain/grid), _unit_gain_mlp
  src/models/pendulum_ic_encoder.py  PendulumGraphICEncoder
"""
from typing import Optional

import jax
import jax.numpy as jnp
import equinox as eqx

from src.models.ic_encoder import _unit_gain_mlp


class LatticeGraphICEncoder(eqx.Module):
    """
    Translation-invariant variant of GraphICEncoder for spring systems (lattice).

    Identical to GraphICEncoder (same MLPs, init, activation, message passing,
    readout) except for WHICH quantities enter as features. GraphICEncoder puts
    each node's absolute [q, p] history on the node; on a lattice the absolute
    position (0..2 in lattice units) dwarfs the informative part (displacements of
    +-0.05-0.1), and it breaks translation invariance. This encoder instead
    mirrors GraphHNNGeneralTransferable, where positions enter ONLY through the
    edges as relative vectors:

        node : [p history (K*dim), observed flag (1), mass (1)]
        edge : [q_sender - q_receiver per history step (K*dim),
                |q_sender - q_receiver| per step (K),
                rest_length (1), spring_constant (1), both-ends-observed flag (1)]

    Hidden nodes: seed_initial_conditions zeroes their history rows, so on an edge
    touching a hidden node the "relative" vector would just be the observed end's
    absolute position. Those edges get their relative-position and distance
    features zeroed, and the both-ends-observed flag tells the network that the
    zeros mean "unknown", not "coincident". The hidden node therefore learns from
    its neighbours' momentum histories and (via a second pass) from the relative
    displacements among the observed nodes around it, which is the information
    the physics offers: the hidden node acts on the observed ones only through
    the force in the shared springs.

    Because the inputs are translation-invariant the output cannot be an absolute
    position; it is a CORRECTION to the hidden-IC prior (prior + encoder in
    seed_initial_conditions), and the prior carries the absolute location. Use it
    with use_ic_prior: true.

    Conditioning options (all default False = the plain GraphICEncoder behaviour,
    which on the lattice produced an encoder whose output was numerically constant
    across samples; see lattice_status_2026-10-07.md section 3). They are the
    package that fixed the pendulum encoder (PendulumGraphICEncoder), as separate
    flags so each can be ablated:
      unit_gain_init    Xavier weights, zero biases and tanh in every MLP
                        (_unit_gain_mlp) instead of Equinox default init + softplus,
                        which shrinks the input-dependent signal ~20x per MLP.
      layernorm         pre-norm LayerNorm on the node/edge streams before every
                        MLP that reads them, so the residual streams cannot drive
                        the tanh layers into saturation during training.
      zero_init_readout zero the readout's last layer so every sample starts
                        EXACTLY at the prior (output 0) and moves out by gradient;
                        for springs this also starts at the physical gauge.
      scaled_inputs     feed the physics-centred, O(1) versions of the features:
                        momenta / p_scale, q_rel / rest_length (unit-ish edge
                        vector), and the spring EXTENSION (distance - rest_length)
                        / q_scale instead of the raw distance. Without it the
                        informative part of the inputs (+-0.1) sits on O(1)
                        constants (the rest length) or is simply small.
    ``q_scale`` / ``p_scale`` are data statistics (training-set std of the spring
    extensions / of the momentum block), stored as fixed array leaves like the
    pendulum's p_scale, so the checkpoint carries them and evaluation reproduces
    the scaling. They are only used when scaled_inputs is True.

    Call signature and return as GraphICEncoder:
    ``encoder(node_hist, observed_mask, params)`` with node_hist (n_nodes, K, 2*dim)
    (hidden rows zeroed), returns per-node (q, p) of shape (n_nodes, 2*dim).
    """
    node_encoder: eqx.nn.MLP
    edge_encoder: eqx.nn.MLP
    edge_net:     eqx.nn.MLP
    node_net:     eqx.nn.MLP
    readout:      eqx.nn.MLP
    norm_v_edge:  Optional[eqx.nn.LayerNorm]   # node state as seen by the edge net
    norm_e:       Optional[eqx.nn.LayerNorm]   # edge state as seen by the edge net
    norm_v_node:  Optional[eqx.nn.LayerNorm]   # node state as seen by the node net
    norm_agg:     Optional[eqx.nn.LayerNorm]   # aggregated messages as seen by the node net
    norm_read:    Optional[eqx.nn.LayerNorm]   # node state as seen by the readout
    q_scale:   jnp.ndarray
    p_scale:   jnp.ndarray
    input_dim: int
    K: int
    n_passes: int
    scaled_inputs: bool

    def __init__(self, key, input_dim, K, hidden_dim=128, depth=2, n_passes=2,
                 unit_gain_init=False, layernorm=False, zero_init_readout=False,
                 scaled_inputs=False, q_scale=1.0, p_scale=1.0):
        self.input_dim = input_dim
        self.K = K
        self.n_passes = n_passes
        self.scaled_inputs = bool(scaled_inputs)
        self.q_scale = jnp.asarray(float(q_scale))
        self.p_scale = jnp.asarray(float(p_scale))
        k_ne, k_ee, k_e, k_n, k_rd = jax.random.split(key, 5)

        if unit_gain_init:
            def mlp(k, in_size, out_size):
                return _unit_gain_mlp(k, in_size, out_size, hidden_dim, depth)
        else:
            def mlp(k, in_size, out_size):
                return eqx.nn.MLP(in_size=in_size, out_size=out_size, width_size=hidden_dim,
                                  depth=depth, activation=jax.nn.softplus, key=k)

        # Node feature = flattened p window (dim*K) + observed flag (1) + mass (1).
        self.node_encoder = mlp(k_ne, input_dim * K + 2, hidden_dim)
        # Edge feature = q_rel window (dim*K) + distance/extension window (K)
        #                + [rest_length, spring_constant, both_observed] (3).
        self.edge_encoder = mlp(k_ee, (input_dim + 1) * K + 3, hidden_dim)
        self.edge_net     = mlp(k_e, 3 * hidden_dim, hidden_dim)
        self.node_net     = mlp(k_n, 2 * hidden_dim, hidden_dim)
        # Per-node readout -> (q, p) correction (linear final layer, so it can be signed).
        self.readout      = mlp(k_rd, hidden_dim, 2 * input_dim)
        if zero_init_readout:
            last = self.readout.layers[-1]
            self.readout = eqx.tree_at(lambda m: m.layers[-1].weight, self.readout, jnp.zeros_like(last.weight))
            if last.bias is not None:
                self.readout = eqx.tree_at(lambda m: m.layers[-1].bias, self.readout, jnp.zeros_like(last.bias))

        # Pre-norm LayerNorms (None when off, so the pytree only carries them when used).
        ln = (lambda: eqx.nn.LayerNorm(hidden_dim)) if layernorm else (lambda: None)
        self.norm_v_edge = ln()
        self.norm_e      = ln()
        self.norm_v_node = ln()
        self.norm_agg    = ln()
        self.norm_read   = ln()

    @staticmethod
    def _norm(layer, x):
        """Apply a LayerNorm row-wise, or pass through when the norm is off."""
        return x if layer is None else jax.vmap(layer)(x)

    def __call__(self, node_hist, observed_mask, params):
        n_nodes = node_hist.shape[0]
        dim     = self.input_dim
        q_scale = jax.lax.stop_gradient(self.q_scale)   # fixed data statistics, not weights
        p_scale = jax.lax.stop_gradient(self.p_scale)

        # ── ENCODE ────────────────────────────────────────────────────────────
        # node_hist: (n_nodes, K, 2*dim) = [q, p] per step; the node only sees p.
        q_hist = node_hist[..., :dim]                                 # (n_nodes, K, dim)
        p_hist = node_hist[..., dim:]                                 # (n_nodes, K, dim)
        if self.scaled_inputs:
            p_hist = p_hist / p_scale
        masses = jnp.asarray(params.masses).reshape(n_nodes, 1)
        obs    = observed_mask.reshape(n_nodes, 1)
        v = jax.vmap(self.node_encoder)(
            jnp.concatenate([p_hist.reshape(n_nodes, -1), obs, masses], axis=-1)
        )                                                             # (n_nodes, hidden_dim)

        edges = jnp.asarray(params.connectivity)                     # (n_edges, 2)
        k     = jnp.asarray(params.spring_constants).reshape(-1, 1)
        l0    = jnp.asarray(params.rest_lengths).reshape(-1, 1)
        directed  = jnp.concatenate([edges, edges[:, ::-1]], axis=0)  # both orientations
        senders   = directed[:, 0]
        receivers = directed[:, 1]
        k_dir  = jnp.concatenate([k, k],   axis=0)
        l0_dir = jnp.concatenate([l0, l0], axis=0)

        # Relative positions per history step, as in the HNN's edge inputs.
        q_rel = q_hist[senders] - q_hist[receivers]                   # (2*n_edges, K, dim)
        # sqrt(. + eps): plain norm has a NaN gradient at exactly 0, which a
        # hidden-hidden edge (both histories zeroed) would hit.
        dist  = jnp.sqrt(jnp.sum(q_rel ** 2, axis=-1, keepdims=True) + 1e-12)   # (2*n_edges, K, 1)
        if self.scaled_inputs:
            # Physics-centred, O(1) edge features: the edge vector in units of the
            # rest length (~unit vector + small variation) and the spring EXTENSION
            # (distance - rest length) in units of its training-set std, instead of
            # the raw distance, which is the constant l0 plus a +-0.1 variation.
            q_rel = q_rel / l0_dir[:, :, None]
            dist  = (dist - l0_dir[:, :, None]) / q_scale
        # Edges with a hidden end carry no real relative information (the hidden
        # row is zero): mask them and say so with a flag.
        edge_obs = (obs[senders] * obs[receivers])                    # (2*n_edges, 1)
        q_rel = q_rel * edge_obs[:, :, None]
        dist  = dist  * edge_obs[:, :, None]
        n_dir = directed.shape[0]
        e = jax.vmap(self.edge_encoder)(
            jnp.concatenate(
                [q_rel.reshape(n_dir, -1), dist.reshape(n_dir, -1), l0_dir, k_dir, edge_obs],
                axis=-1,
            )
        )                                                             # (2*n_edges, hidden_dim)

        # ── PROCESS (message passing: observed info flows to hidden nodes) ─────
        # Pre-norm residual blocks when layernorm is on: each MLP reads a
        # normalised copy of the stream, the residual add keeps the raw stream.
        for _ in range(self.n_passes):
            vn = self._norm(self.norm_v_edge, v)
            en = self._norm(self.norm_e, e)
            e = e + jax.vmap(self.edge_net)(
                jnp.concatenate([en, vn[senders], vn[receivers]], axis=-1)
            )
            agg = jax.ops.segment_sum(e, receivers, num_segments=n_nodes)
            v = v + jax.vmap(self.node_net)(
                jnp.concatenate([self._norm(self.norm_v_node, v), self._norm(self.norm_agg, agg)], axis=-1)
            )

        # ── READOUT: per-node (q, p) correction ───────────────────────────────
        return jax.vmap(self.readout)(self._norm(self.norm_read, v))  # (n_nodes, 2*dim)
