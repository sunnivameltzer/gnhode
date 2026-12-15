import jax
import numpy as np
import jax.numpy as jnp
import equinox as eqx
from pathlib import Path
from typing import Any, Mapping, Optional, Union
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

def save_model(
    model_name: str,
    ckpt_dir: Union[str, Path],
    model: Any,
    aux: Optional[Mapping[str, Any]] = None,
) -> None:
    """
    Save an Equinox model and optional aux data (e.g., masses, step, opt_state).
    Files written:
      <ckpt_dir>/<model_name>_model.eqx
      <ckpt_dir>/<model_name>_aux.eqx  (only if aux is provided)
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model_path = ckpt_dir / f"{model_name}_model.eqx"
    eqx.tree_serialise_leaves(model_path, model)

    if aux is not None:
        aux_path = ckpt_dir / f"{model_name}_aux.eqx"
        eqx.tree_serialise_leaves(aux_path, aux)


def load_model(
    model_name: str,
    ckpt_dir: Union[str, Path],
    model_like: Any,
    aux_like: Optional[Mapping[str, Any]] = None,
):
    """
    Load an Equinox model and optional aux data.

    Args:
        model_name: Name used when saving.
        ckpt_dir: Directory containing the checkpoint files.
        model_like: A 'skeleton' instance with the SAME architecture
                    (e.g., PotentialNN(key, hidden=..., depth=...)).
        aux_like:  A structure with the same keys/shapes/dtypes as what was saved
                   (e.g., {"masses": jnp.zeros(2), "step": jnp.array(0)}).
    Returns:
        (model, aux) if aux_like is provided, else just model.
    """
    ckpt_dir = Path(ckpt_dir)

    model_path = ckpt_dir / f"{model_name}_model.eqx"
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    # Lenient loading: a checkpoint written BEFORE a leaf was added to the model
    # class (e.g. GraphHNNPendulum.p_scale, 2026-09-20) ends before that leaf, and
    # equinox raises EOFError there. Since new fields are appended at the end of the
    # class, they are the TRAILING leaves; keep the skeleton's value for those and
    # say so. Shape mismatches (a genuinely different architecture) still raise.
    missing = []

    def _lenient(f, x):
        try:
            return eqx.default_deserialise_filter_spec(f, x)
        except EOFError:
            missing.append(x)
            return x

    model = eqx.tree_deserialise_leaves(model_path, model_like, filter_spec=_lenient)
    if missing:
        import warnings
        warnings.warn(
            f"load_model: {model_path.name} predates {len(missing)} trailing leaf/leaves of "
            f"the current model class; kept the skeleton's values for them (e.g. p_scale=1.0 "
            f"for pre-2026-09-20 pendulum checkpoints). Make sure the skeleton was built "
            f"from the checkpoint's own config.",
            stacklevel=2,
        )

    if aux_like is not None:
        aux_path = ckpt_dir / f"{model_name}_aux.eqx"
        if not aux_path.exists():
            raise FileNotFoundError(aux_path)
        aux = eqx.tree_deserialise_leaves(aux_path, aux_like)
        return model, aux

    return model



def save_losses(losses: dict, dir_name: str, model_name: str):
    """
    Saves losses to: dir_name / f"{model_name}_losses.npz"

    losses: e.g. {"train": [...], "val": [...], "lr": [...] (optional)}
    Uses jax.numpy for array creation; uses numpy for file I/O.
    """
    out_dir = Path(dir_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}_losses.npz"

    # lists -> jax arrays
    losses_jax = {k: jnp.asarray(v) for k, v in losses.items()}

    # device -> host numpy arrays
    losses_host = {k: np.asarray(jax.device_get(arr)) for k, arr in losses_jax.items()}

    np.savez_compressed(path, **losses_host)
    return