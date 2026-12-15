from typing import Optional

import jax.numpy as jnp
import equinox as eqx
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


class LatticeSystemParams(eqx.Module):
    """
    System parameters for a nearest-neighbour mass-spring lattice in `dim`
    spatial dimensions (dim = len(shape): 1 = chain, 2 = grid, 3 = cubic lattice).

    Attributes:
        masses:           (n_nodes,)     mass of each node.
        spring_constants: (n_springs,)   stiffness of each spring.
        rest_lengths:     (n_springs,)   natural length of each spring (aligned
                          with connectivity; both come from a geometry.Geometry).
        connectivity:     (n_springs, 2) [node_i, node_j] index pairs.
        rest_positions:   (n_nodes, dim) stress-free node positions (the
                          geometry's rest positions; the IC sampler, the
                          displacement prior and the notebooks read them here).
        shape:            (n_x, n_y[, n_z]) for a REGULAR lattice (node (ix, iy, iz)
                          has flat index ix + n_x * (iy + n_y * iz), x fastest);
                          None for an irregular graph.
        spring_type:      "linear"    → V = Σ (k/2) (l - l₀)²
                          "nonlinear" → V = Σ [(k/2) (l - l₀)² + (β/4) (l - l₀)⁴]
        nonlinear_coeff:  β in the anharmonic term; unused when spring_type == "linear".

    The Hamiltonian only reads masses / spring_constants / rest_lengths /
    connectivity, so the model is agnostic to how the graph was generated.
    """
    masses:           jnp.ndarray
    spring_constants: jnp.ndarray
    rest_lengths:     jnp.ndarray
    connectivity:     jnp.ndarray
    rest_positions:   jnp.ndarray
    shape:            Optional[tuple]
    spring_type:      str
    nonlinear_coeff:  float   # β in the anharmonic term; unused when spring_type == "linear"

    @property
    def n_nodes(self) -> int:
        return int(self.rest_positions.shape[0])

    @property
    def dim(self) -> int:
        return int(self.rest_positions.shape[1])
