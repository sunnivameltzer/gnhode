import jax.numpy as jnp
import equinox as eqx
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


class PendulumSystemParams(eqx.Module):
    """
    System parameters for a N-pendulum chain with nearest-neighbour interactions.
    """
    masses:           jnp.ndarray
    lengths: jnp.ndarray
    gravity:     jnp.ndarray
    connectivity:     jnp.ndarray