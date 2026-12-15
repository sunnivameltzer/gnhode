"""
GCDE: graph-convolutional neural ODE (Poli et al., 2019) as a baseline vector field.

Selected by ``model=gcde``; integrated by ``direct_vector_field`` (src/integration.py).

Provenance. The authors' repository (github.com/Zymrael/gde) releases the generic
pieces only: ``GCNLayer`` (a Kipf-Welling graph convolution on DGL), ``GDEFunc`` (a
GNN wrapped as an ODE function f(t, x) = gnn(x)) and ``ODEBlock`` (torchdiffeq),
plus a node-classification notebook. The trajectory model of their Section 4.2
("Multi-Agent Trajectory Extrapolation") is described in the paper but not
released, so this file TRANSLATES the released layer to JAX/Equinox and ASSEMBLES
the trajectory model from the paper's description:

    * state per node  : [q_i, p_i]                       (they used position+velocity),
    * vector field    : a stack of graph-convolution layers acting on the node
                        states, dX/dt = GCN(X)           (their GCDE; the paper
                        reports 3 layers of width 16 for 10 particles, 4-16-16-4),
    * activation      : softplus between layers, linear last layer (their notebook
                        uses softplus in the GDE layers; the paper recommends
                        smooth activations to limit stiffness),
    * adjacency       : self-loops added, symmetric degree normalisation
                        D^-1/2 (A + I) D^-1/2 (their GCNLayer: 'norm' = deg^-1/2 on
                        both source and destination).

Where the training / evaluation protocol differs from theirs (they trained on a
one-step MSE and extrapolated recursively; we train on rollouts with the same
loss, curriculum, windows, observed-only masking and encoder as every other row),
that is deliberate: "their architecture, our protocol".

One graph-convolution layer: h <- act( Â (h W) + b ), with Â the normalised
adjacency. There are NO edge features and NO relative quantities: a node only
sees the degree-weighted sum of its neighbours' (transformed) states. Two
consequences worth stating in the paper: (i) per-edge parameters (rod lengths,
spring constants) cannot be given to the model; per-NODE parameters can
(``physical_features``), (ii) with identical node features and a symmetric
adjacency the model is exactly invariant under reversing a chain, so on the
pendulum it inherits the chain-reversal floor unless m_cumul is supplied.
"""
import jax
import jax.numpy as jnp
import equinox as eqx


class GCNLayer(eqx.Module):
    """Kipf-Welling graph convolution, translated from the authors' DGL ``GCNLayer``:
    h' = act( Â (h W) + b ), Â = D^-1/2 (A + I) D^-1/2 (self-loops included)."""
    weight: jnp.ndarray
    bias:   jnp.ndarray
    activation: callable = eqx.field(static=True)

    def __init__(self, key, in_feats, out_feats, activation=None):
        # Their reset_parameters: U(-stdv, stdv) with stdv = 1/sqrt(out_feats), for both W and b.
        k_w, k_b = jax.random.split(key)
        stdv = 1.0 / jnp.sqrt(out_feats)
        self.weight = jax.random.uniform(k_w, (in_feats, out_feats), minval=-stdv, maxval=stdv)
        self.bias   = jax.random.uniform(k_b, (out_feats,), minval=-stdv, maxval=stdv)
        self.activation = activation

    def __call__(self, h, A_norm):
        h = h @ self.weight                      # (n_nodes, out_feats)
        h = A_norm @ h + self.bias               # degree-normalised neighbour (and self) sum
        return self.activation(h) if self.activation is not None else h


def normalized_adjacency(connectivity, n_nodes):
    """Â = D^-1/2 (A + I) D^-1/2 from an undirected edge list (self-loops added),
    exactly as the authors' notebook builds 'norm' for their GCNLayer."""
    edges = jnp.asarray(connectivity)
    A = jnp.zeros((n_nodes, n_nodes))
    A = A.at[edges[:, 0], edges[:, 1]].set(1.0).at[edges[:, 1], edges[:, 0]].set(1.0)
    A = A + jnp.eye(n_nodes)
    d_inv_sqrt = 1.0 / jnp.sqrt(A.sum(axis=1))
    return d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]


class GCDE(eqx.Module):
    """
    Graph-convolutional neural ODE vector field (Poli et al. 2019, Sec. 4.2 model).

    Per-node input  : [q_i, p_i / p_scale] (2*input_dim)
                      [+ physical node features, see ``physical_features``]
    Layers          : n_layers graph convolutions of width hidden_dim, softplus
                      between layers, linear last layer -> (q_dot_i, p_dot_i)
    Output          : dy/dt in the flat [q, p] layout; p_dot multiplied by p_scale
                      (mirror of the input scaling; no-op for p_scale = 1).

    ``physical_features`` (False = as published, the particles in the paper were
    identical): append the per-NODE physical parameters the Hamiltonian graph
    models receive, so that the comparison is "same information":
        pendulum systems (params has .lengths): [mass, m_cumul, length, gravity]
        spring systems   (params has .spring_constants): [mass]
    Per-EDGE parameters (spring constants, rest lengths) have no place in a GCN.

    Weight-tied across nodes (W is shared, Â is built from the graph at call time),
    so one model runs on any size; works on the bucket path and in mode B.

    Config: ``hidden_dim`` (width of every hidden layer) and ``n_layers`` (number of
    graph convolutions, including the output layer). The paper's trajectory model
    is n_layers = 3, hidden_dim = 16.
    """
    layers: tuple
    input_dim: int
    physical_features: bool = eqx.field(static=True)
    p_scale: jnp.ndarray

    def __init__(self, key, input_dim=1, hidden_dim=16, n_layers=3, physical_features=False, p_scale=1.0):
        if n_layers < 1:
            raise ValueError("GCDE needs n_layers >= 1")
        self.input_dim = int(input_dim)
        self.physical_features = bool(physical_features)
        self.p_scale = jnp.asarray(float(p_scale))
        # Input width is settled at call time by the params type, so size the first
        # layer for the LARGEST feature set and pad missing features with zeros
        # (keeps one checkpoint layout for both systems; a zero feature has no effect).
        n_phys = 4 if self.physical_features else 0
        in_feats = 2 * self.input_dim + n_phys
        keys = jax.random.split(key, n_layers)
        dims = [in_feats] + [hidden_dim] * (n_layers - 1) + [2 * self.input_dim]
        layers = []
        for i, k in enumerate(keys):
            act = jax.nn.softplus if i < n_layers - 1 else None           # linear last layer
            layers.append(GCNLayer(k, dims[i], dims[i + 1], activation=act))
        self.layers = tuple(layers)

    def _physical_node_features(self, params, n_nodes):
        masses = jnp.asarray(params.masses).reshape(n_nodes, 1)
        if hasattr(params, "lengths"):                                       # pendulum
            m_cumul = jnp.cumsum(masses[::-1, 0])[::-1].reshape(n_nodes, 1)
            lengths = jnp.asarray(params.lengths).reshape(n_nodes, 1)
            gravity = jnp.broadcast_to(jnp.asarray(params.gravity), (n_nodes, 1))
            return jnp.concatenate([masses, m_cumul, lengths, gravity], axis=-1)   # (n, 4)
        return jnp.concatenate([masses, jnp.zeros((n_nodes, 3))], axis=-1)        # spring systems: (n, 4), zero-padded

    def __call__(self, y, params):
        n_nodes = y.shape[0] // (2 * self.input_dim)
        q = y[:n_nodes * self.input_dim].reshape(n_nodes, self.input_dim)
        p = y[n_nodes * self.input_dim:].reshape(n_nodes, self.input_dim)
        p_scale = jax.lax.stop_gradient(self.p_scale)

        h = jnp.concatenate([q, p / p_scale], axis=-1)                       # (n_nodes, 2*input_dim)
        if self.physical_features:
            h = jnp.concatenate([h, self._physical_node_features(params, n_nodes)], axis=-1)
        A_norm = normalized_adjacency(params.connectivity, n_nodes)
        for layer in self.layers:
            h = layer(h, A_norm)                                              # (n_nodes, ...)
        q_dot = h[:, :self.input_dim]
        p_dot = h[:, self.input_dim:] * p_scale
        return jnp.concatenate([q_dot.reshape(-1), p_dot.reshape(-1)])
