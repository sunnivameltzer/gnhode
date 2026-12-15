"""
LearnedICModelWrapper: the model used when hidden-node initial conditions are LEARNED
(mode B, ``training.use_encoder: true``).

It holds two sub-models side by side:
  dynamics  the dynamics model whose vector field is integrated -- the Hamiltonian
            graph network (GNHODE) or a direct-field baseline (Graph ODE, GCDE);
  encoder   the hidden-IC encoder that reconstructs the hidden nodes' initial state
            from the observed history (src/models/*ic_encoder.py).

Built by ``src.utils.build_model`` when ``use_encoder`` is true; in mode A
(true initial conditions) build_model returns the bare dynamics model instead.
"""
import equinox as eqx


class LearnedICModelWrapper(eqx.Module):
    """
    Wrapper around the dynamics model (`dynamics`) and the hidden-IC encoder (`encoder`).

    Wrapping both in one eqx.Module means a single `eqx.partition` sweeps up the
    weights of BOTH sub-models, so one optimizer trains them jointly (mode B).

    The training and evaluation code treats this wrapper by duck typing (no import
    needed there):
      - it rolls out with `.dynamics` (the model called by the ODE vector field),
        read as ``getattr(model, "dynamics", model)``;
      - it seeds hidden ICs with `.encoder` (``seed_initial_conditions``).
    A bare dynamics model (no `.dynamics` / `.encoder` attributes) is mode A, unchanged.

    Field order (dynamics, encoder) is the order the weights are saved in; keep it,
    so checkpoints written with the former EncoderHNN(hnn, encoder) still load.
    """
    dynamics: eqx.Module
    encoder: eqx.Module
