"""
Helpers shared by the per-experiment entry points (experiments/*/train.py).

Both the mass-spring chain and grid experiments need to (a) instantiate the model
named in the Hydra config and (b) checkpoint the model after each curriculum stage.
These used to be identical copies inside each train.py; keeping the single copy
here means the two experiments cannot silently drift apart.
"""
import jax
import jax.numpy as jnp
import equinox as eqx
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.graph_hnn_separable import GraphHNNSeparable
from src.models.graph_hnn_general import GraphHNNGeneral
from src.models.graph_hnn_general_transferable import GraphHNNGeneralTransferable
from src.models.graph_hnn_pendulum import GraphHNNPendulum
from src.models.graph_hnn_pendulum_v2 import GraphHNNPendulumV2
from src.models.graph_ode_pendulum import GraphODEPendulum
from src.models.graph_ode_lattice import GraphODETransferable
from src.models.gcde import GCDE
from src.models.nhode import NHODE

from src.models.ic_encoder import HiddenICEncoder, GraphICEncoder
from src.models.learned_ic_model_wrapper import LearnedICModelWrapper
from src.models.lattice_ic_encoder import LatticeGraphICEncoder
from src.models.pendulum_ic_encoder import PendulumGraphICEncoder
from src.io import save_model, save_losses
from src.integration import nhgnn_vector_field, nhgnn_vector_field_mass_spring, direct_vector_field


def build_model(cfg, key, observed_indices=None, hidden_indices=None, p_scale=1.0, q_scale=1.0):
    """
    Instantiate the model for a run from the config (used for both training and,
    in the notebook, for building a matching skeleton to load a checkpoint into).

    Mode A (cfg.training.use_encoder false/absent): the bare dynamics model named
    by cfg.model.name.

    Mode B (use_encoder true): a LearnedICModelWrapper holding that dynamics model and a
    HiddenICEncoder (input/output sizes derived from the config and the
    observed/hidden index sets), so a single partition/optimizer trains both.
    observed_indices and hidden_indices are required in mode B, ignored in mode A.

    ``p_scale`` (pendulum models and the lattice encoder): fixed momentum input
    scale, see GraphHNNPendulum / LatticeGraphICEncoder. ``q_scale`` (lattice
    encoder only): fixed spring-extension input scale. Only the TRAINING entry
    point needs to pass the data-derived values; the eval notebook can build the
    skeleton with the defaults because the scales are array leaves and are
    overwritten when the checkpoint is loaded.
    """
    def _build_dynamics_model(k):
        name = cfg.model.name
        if name == "graph_hnn_general":
            return GraphHNNGeneral(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
            )
        elif name == "graph_hnn_separable":
            return GraphHNNSeparable(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth),
            )
        elif name == "graph_hnn_transferable":
            return GraphHNNGeneralTransferable(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
            )
        elif name == "graph_hnn_pendulum":
            return GraphHNNPendulum(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
                p_scale=float(p_scale),
                # Default False when the key is ABSENT: every run since 2026-09-22 has it in
                # its saved config (the yaml sets it true), so a missing key means a
                # pre-change checkpoint with the smaller encoder input layers.
                use_cumulative_mass=bool(cfg.model.get("use_cumulative_mass", False)),
            )
        elif name == "graph_hnn_pendulum_v2":
            return GraphHNNPendulumV2(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
                p_scale=float(p_scale),
                # Default False when the key is ABSENT: every run since 2026-09-22 has it in
                # its saved config (the yaml sets it true), so a missing key means a
                # pre-change checkpoint with the smaller encoder input layers.
                use_cumulative_mass=bool(cfg.model.get("use_cumulative_mass", False)),
            )
        elif name == "nhode":
            # NHODE baseline (src/models/nhode.py): one MLP H(y) on the flattened state,
            # tied to the single trained size (2 * n_nodes * dim inputs).
            if bool(cfg.data.get("vary_sizes", False)):
                raise ValueError("model 'nhode' is tied to one system size; it needs data.vary_sizes: false")
            sizes = [int(n) for n in cfg.data.n_nodes_train]
            if len(sizes) != 1:
                raise ValueError(f"model 'nhode' needs exactly one entry in data.n_nodes_train, got {sizes}")
            return NHODE(
                key=k, state_dim=2 * sizes[0] * int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), input_features=str(cfg.model.get("input_features", "raw")),
                p_scale=float(p_scale),
            )
        # ── Non-Hamiltonian baselines (direct vector field, see integration.direct_vector_field) ──
        elif name == "graph_ode_pendulum":
            return GraphODEPendulum(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
                p_scale=float(p_scale),
                use_cumulative_mass=bool(cfg.model.get("use_cumulative_mass", True)),
            )
        elif name == "graph_ode_transferable":
            return GraphODETransferable(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                depth=int(cfg.model.depth), n_passes=int(cfg.model.n_passes),
            )
        elif name == "gcde":
            return GCDE(
                key=k, input_dim=int(cfg.data.dim), hidden_dim=int(cfg.model.hidden_dim),
                n_layers=int(cfg.model.n_layers),
                physical_features=bool(cfg.model.get("physical_features", False)),
                p_scale=float(p_scale),
            )
        raise ValueError(f"Unknown model name: {name}")

    if not bool(cfg.training.get("use_encoder", False)):
        return _build_dynamics_model(key)          # mode A (uses `key` directly, unchanged)

    # ── Mode B: bundle the dynamics model with a hidden-IC encoder ────────────
    # encoder_type "mlp"  -> HiddenICEncoder: flat MLP, sizes locked to this system.
    # encoder_type "graph"-> GraphICEncoder: message passing, size-agnostic (train
    #                        one size, run another). SPRING systems only (reads
    #                        spring_constants / rest_lengths from the params).
    # encoder_type "graph_lattice" -> LatticeGraphICEncoder: GraphICEncoder with the
    #                        HNN's feature split (p on nodes, relative positions on
    #                        edges), translation-invariant; needs the IC prior.
    # encoder_type "graph_pendulum" -> PendulumGraphICEncoder: same idea with the
    #                        pendulum's features (rod lengths, cumulative mass) and
    #                        the HNN's momentum scale p_scale.
    enc_type = str(cfg.training.get("encoder_type", "mlp")).lower()
    k_dyn, k_enc = jax.random.split(key)
    dynamics_model = _build_dynamics_model(k_dyn)

    if enc_type == "graph":
        encoder = GraphICEncoder(
            k_enc,
            input_dim=int(cfg.data.dim),
            K=int(cfg.training.get("history_steps", 5)),
            hidden_dim=int(cfg.training.get("encoder_hidden_dim", 128)),
            depth=int(cfg.training.get("encoder_depth", 2)),
            n_passes=int(cfg.training.get("encoder_n_passes", 2)),
        )
    elif enc_type == "graph_lattice":
        # Conditioning flags default False when the keys are ABSENT (checkpoints
        # from before the flags existed); lattice.yaml sets them explicitly.
        encoder = LatticeGraphICEncoder(
            k_enc,
            input_dim=int(cfg.data.dim),
            K=int(cfg.training.get("history_steps", 5)),
            hidden_dim=int(cfg.training.get("encoder_hidden_dim", 128)),
            depth=int(cfg.training.get("encoder_depth", 2)),
            n_passes=int(cfg.training.get("encoder_n_passes", 2)),
            unit_gain_init=bool(cfg.training.get("encoder_unit_gain_init", False)),
            layernorm=bool(cfg.training.get("encoder_layernorm", False)),
            zero_init_readout=bool(cfg.training.get("encoder_zero_init_readout", False)),
            scaled_inputs=bool(cfg.training.get("encoder_scaled_inputs", False)),
            q_scale=float(q_scale),
            p_scale=float(p_scale),
        )
    elif enc_type == "graph_pendulum":
        encoder = PendulumGraphICEncoder(
            k_enc,
            input_dim=int(cfg.data.dim),
            K=int(cfg.training.get("history_steps", 5)),
            hidden_dim=int(cfg.training.get("encoder_hidden_dim", 128)),
            depth=int(cfg.training.get("encoder_depth", 2)),
            n_passes=int(cfg.training.get("encoder_n_passes", 2)),
            p_scale=float(p_scale),
        )
    elif enc_type == "mlp":
        if observed_indices is None or hidden_indices is None:
            raise ValueError(
                "build_model: mode B with encoder_type='mlp' needs observed_indices "
                "and hidden_indices to size the encoder."
            )
        encoder = HiddenICEncoder(
            k_enc,
            K=int(cfg.training.get("history_steps", 5)),
            n_obs_state=int(observed_indices.shape[0]),
            n_hidden_state=int(hidden_indices.shape[0]),
            hidden_dim=int(cfg.training.get("encoder_hidden_dim", 128)),
            depth=int(cfg.training.get("encoder_depth", 2)),
        )
    else:
        raise ValueError(f"Unknown encoder_type '{enc_type}'; expected 'mlp', 'graph', 'graph_lattice' or 'graph_pendulum'.")

    return LearnedICModelWrapper(dynamics=dynamics_model, encoder=encoder)


# ── Which vector field integrates which model ────────────────────────────────
# Hamiltonian models return a scalar H and are integrated by the symplectic
# gradient of H; the baselines return dy/dt directly. Train scripts and notebooks
# should use these two helpers instead of hard-coding a field function, so that a
# new model only needs an entry here (plus its build_model branch above).
# Value = which Hamiltonian field integrates the model: "params" for models called
# as model(y, params) (all current ones), "connectivity" for the archived chain/grid
# models called as model(y, params.connectivity).
_HAMILTONIAN_MODELS = {
    "graph_hnn_general":      "connectivity",   # archived (experiments/_archive)
    "graph_hnn_separable":    "connectivity",   # archived (experiments/_archive)
    "graph_hnn_transferable": "params",
    "graph_hnn_pendulum":     "params",
    "graph_hnn_pendulum_v2":  "params",
    "nhode":                  "params",   # NHODE baseline (MLP H on the flattened state)
}
_DIRECT_MODELS = ("graph_ode_pendulum", "graph_ode_transferable", "gcde")


def is_hamiltonian_model(name):
    """True if the model named in cfg.model.name is a Hamiltonian (scalar-H) model.
    False for the direct-vector-field baselines, whose 'learned energy' / Hessian
    diagnostics are meaningless."""
    name = str(name)
    if name in _HAMILTONIAN_MODELS:
        return True
    if name in _DIRECT_MODELS:
        return False
    raise ValueError(f"Unknown model name: {name}")


def vector_field_for_model(name):
    """The learned-dynamics vector field (t, y, (model, params)) -> dy/dt for a
    model name: the matching Hamiltonian field, or direct_vector_field for the
    baselines."""
    name = str(name)
    if not is_hamiltonian_model(name):
        return direct_vector_field
    return {"params": nhgnn_vector_field,
            "connectivity": nhgnn_vector_field_mass_spring}[_HAMILTONIAN_MODELS[name]]


def epochs_setting(cfg):
    """
    ``training.epochs`` as the training code expects it: an int (same number of
    epochs in every curriculum stage) or a list with one entry per stage (e.g.
    ``[50, 50, 50, 100, 200]``). ``train_curriculum`` / ``train_curriculum_buckets``
    accept both (see ``src.training.epochs_per_stage``); this helper just converts
    the OmegaConf value so a list is not accidentally passed through ``int(...)``.
    """
    e = cfg.training.epochs
    return int(e) if isinstance(e, (int, float)) else [int(x) for x in e]


def make_true_integrator(cfg, ts, vector_field):
    """
    Ground-truth integrator with TIGHT tolerances, shared by all experiments.

    Reads ``cfg.data.data_rtol / data_atol / data_max_steps`` (defaults 1e-9, 1e-9,
    16384). The MODEL rollout during training keeps its own looser
    ``cfg.training.rtol/atol`` (stability + speed); the data it is fitted to, and the
    truth it is evaluated against, should be far more accurate than the loss floor
    you are trying to reach, otherwise solver error is silently part of the target.
    """
    from src.integration import integrate_vector_field
    return integrate_vector_field(
        ts=ts, vector_field=vector_field,
        rtol=float(cfg.data.get("data_rtol", 1e-9)),
        atol=float(cfg.data.get("data_atol", 1e-9)),
        max_steps=int(cfg.data.get("data_max_steps", 16384)),
    )


def make_position_interp_prior(cfg, n_nodes, hidden_indices):
    """
    Build the hidden-IC prior function for the 1D mass-spring chain.

    Each hidden POSITION is seeded by a linear interpolation of the observed
    positions (jnp.interp does the neighbour-bracketing); each hidden MOMENTUM is
    seeded by zero. Assumes the chain state layout (dim=1): mass i's position is
    state index i and its momentum is index n_nodes+i, so in hidden_indices every
    position sorts before every momentum. Returns ``prior(y0) -> (n_hidden,)``,
    aligned with hidden_indices, suitable as train_curriculum's hidden_prior_fn.

    Returns None when cfg.training.use_ic_prior is false — the ablation in which the
    encoder must predict the hidden IC from scratch, with no interpolation prior.
    Because training AND the eval notebook both build their prior through this
    function, the flag controls both consistently.
    """
    if not bool(cfg.training.get("use_ic_prior", True)):
        return None
    obs_mass    = jnp.asarray(sorted(int(m) for m in cfg.data.observed_masses))
    obs_set     = {int(m) for m in cfg.data.observed_masses}
    hidden_mass = jnp.asarray([m for m in range(n_nodes) if m not in obs_set])
    n_hid_mom   = int(hidden_indices.shape[0]) - int(hidden_mass.shape[0])

    def hidden_prior_fn(y0):                       # y0: (state,) -> prior: (n_hidden,)
        q_hidden = jnp.interp(hidden_mass, obs_mass, y0[obs_mass])   # interp observed positions
        return jnp.concatenate([q_hidden, jnp.zeros(n_hid_mom)])     # hidden momenta prior = 0

    return hidden_prior_fn


def make_save_checkpoint(cfg, ckpt_dir):
    """
    Build a callback that persists the model + losses after each curriculum stage.

    Passed to train_curriculum(_buckets) as ``save_checkpoint``. Because it writes
    with the same model_name every stage, the file on disk is always the LATEST
    completed stage: a fully successful run ends with the final model, and a run
    that crashes in a later stage (e.g. the solver hitting max_steps at the full
    horizon) still leaves the last good stage's model on disk instead of nothing.
    """
    def _save(model_params, model_static, losses_so_far, stage, horizon):
        model = eqx.combine(model_params, model_static)
        save_model(
            model_name=cfg.model.name, ckpt_dir=ckpt_dir,
            model=model, aux={"losses": losses_so_far},
        )
        save_losses(losses=losses_so_far, dir_name=ckpt_dir, model_name=cfg.model.name)
        print(f"[checkpoint] saved after stage {stage} (horizon {horizon}) -> {ckpt_dir}")
    return _save
