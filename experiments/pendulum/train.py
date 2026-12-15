from pathlib import Path

import jax
import jax.numpy as jnp
import hydra
import rootutils
import equinox as eqx
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.integration import integrate_vector_field
from src.sampling import split_train_val, sample_masses, sample_lengths, select_observed_masses, extract_random_windows
from experiments.pendulum.sample_ic import sample_initial_conditions_pendulum
from src.training import train_curriculum, train_curriculum_buckets, mass_indices_to_state_indices, seed_initial_conditions
from src.training import fractions_to_horizons
from src.io import save_model, save_losses, load_model
from src.utils import build_model, make_save_checkpoint, vector_field_for_model, is_hamiltonian_model
from experiments.pendulum.vector_fields import true_vector_field, build_pendulum_connectivity
from experiments.pendulum.systemparams import PendulumSystemParams


# ── Helpers ──────────────────────────────────────────────────────────────────

def _epochs_setting(cfg):
    """training.epochs as an int (same for every stage) or a list (one per stage)."""
    e = cfg.training.epochs
    return int(e) if isinstance(e, (int, float)) else [int(x) for x in e]


def _momentum_input_scale(cfg, train_arrays):
    """
    Fixed scale the model divides the conjugate momenta by at its input
    (GraphHNNPendulum.p_scale). If cfg.model.scale_momentum_input is true, it is the
    std of the momentum block [n*dim:] over the given training arrays (a list of
    (N, T, state_dim) arrays; several for the bucket path); otherwise 1.0
    (unchanged behaviour). Computed from TRAINING data only, and saved inside the
    model checkpoint, so evaluation reproduces it automatically.
    """
    if not bool(cfg.model.get("scale_momentum_input", False)):
        return 1.0
    p_blocks = [jnp.asarray(a)[..., a.shape[-1] // 2:].reshape(-1) for a in train_arrays]
    scale = float(jnp.concatenate(p_blocks).std())
    print(f"Momentum input scale (model.p_scale): {scale:.4g}")
    return max(scale, 1e-3)


# Models that read PendulumSystemParams (masses, lengths, gravity, connectivity).
# The chain/grid/lattice models read spring parameters the pendulum does not
# carry, so they are refused here rather than crashing deep inside a rollout.
PENDULUM_MODELS = (
    "graph_hnn_pendulum",      # the method: graph Hamiltonian (scalar H, symplectic field)
    "graph_ode_pendulum",      # baseline: same network, per-node vector-field readout (no H)
    "gcde",                    # baseline: graph-convolutional neural ODE (Poli et al. 2019)
    "nhode",                   # baseline: NHODE (MLP Hamiltonian on the flat state; single size only)
)


def _select_learned_vector_field(cfg):
    """
    Pick the learned-dynamics vector field for this run from the model name:
    the symplectic gradient of H for the Hamiltonian model, the model's own output
    for the direct-field baselines (src.utils.vector_field_for_model).
    """
    name = str(cfg.model.name)
    if name not in PENDULUM_MODELS:
        raise ValueError(
            f"pendulum experiment expects model.name in {PENDULUM_MODELS}, got '{name}'."
        )
    vf = vector_field_for_model(name)
    print(f"Model {name}: {'Hamiltonian (symplectic gradient of H)' if is_hamiltonian_model(name) else 'direct vector field (baseline, no conserved H)'}")
    return vf


def _make_true_integrator(cfg, ts):
    """
    Ground-truth integrator with TIGHT tolerances (read from the data config).

    Chaotic pendulums amplify integration error, so the true-data solver runs at
    cfg.data.data_rtol/atol/max_steps rather than integrate_vector_field's looser
    defaults. (The MODEL rollout during training keeps its own cfg.training.*
    tolerances, exactly like the chain.)
    """
    return integrate_vector_field(
        ts=ts,
        vector_field=true_vector_field,
        rtol=float(cfg.data.get("data_rtol", 1e-8)),
        atol=float(cfg.data.get("data_atol", 1e-8)),
        max_steps=int(cfg.data.get("data_max_steps", 16384)),
    )


def _sample_pendulum_params(cfg, key, n_nodes, N_ic):
    """
    Per-node, per-trajectory physical parameters for a dataset of N_ic pendulums.

    Returns ``(masses, lengths, per_sample_params)`` where ``masses`` / ``lengths``
    are what the IC sampler should be given (an (N_ic, n_nodes) array when that
    parameter varies, else None -> the sampler falls back to the caller's shared
    values) and ``per_sample_params`` is the dict of overrides the integrator and
    training loop expect ({"masses": ..., "lengths": ...} with only the varying
    fields; None when nothing varies). Every entry is drawn independently
    (src.sampling.sample_masses / sample_lengths), so each trajectory is a
    different pendulum and each joint of it has its own mass / rod length.

    Keys are derived with fold_in so that turning a flag OFF reproduces exactly the
    data of runs made before the flags existed.
    """
    masses = lengths = None
    if bool(cfg.data.get("vary_masses", False)):
        masses = sample_masses(jax.random.fold_in(key, 1), n_nodes, N_ic, cfg.data)
    if bool(cfg.data.get("vary_lengths", False)):
        lengths = sample_lengths(jax.random.fold_in(key, 2), n_nodes, N_ic, cfg.data)
    per_sample_params = {k: v for k, v in (("masses", masses), ("lengths", lengths)) if v is not None}
    return masses, lengths, (per_sample_params or None)


def _observed_joints_for_size(cfg, n, key):
    """
    Observed joint indices for a bucket of size n (bucket path).

    If cfg.data.observed_masses_per_size is set, use its entry for n (keys may be
    ints or strings, as Hydra/YAML deliver them): a list of observed joint indices,
    or "None" / missing for fully observed. Otherwise fall back to the random
    hide_fraction policy. Returns a sorted int array.
    """
    per_size = cfg.data.get("observed_masses_per_size", None)
    if per_size is not None:
        entry = None
        for k, v in per_size.items():
            if int(k) == int(n):
                entry = v
                break
        if entry is None or str(entry) == "None":
            return jnp.arange(n)
        obs = sorted(int(m) for m in entry)
        if any(m < 0 or m >= n for m in obs) or len(set(obs)) != len(obs):
            raise ValueError(
                f"observed_masses_per_size[{n}] = {list(entry)} is not a set of joint "
                f"indices in [0, {n - 1}]."
            )
        if len(obs) == 0:
            raise ValueError(f"observed_masses_per_size[{n}] is empty: at least one joint must be observed.")
        return jnp.asarray(obs, dtype=int)
    hide_fraction = float(cfg.data.get("hide_fraction", 0.0))
    # No "endpoints" to privilege on a pendulum; hidden joints are drawn freely.
    return select_observed_masses(jax.random.fold_in(key, 12345), n, hide_fraction, keep_endpoints=False)


def build_pendulum_bucket(n, key, cfg, integrate_true):
    """
    Build one fixed-size 'bucket' for the varying-size dataset (Phase 2).

    Unlike the chain (whose rest lengths follow cfg.data.spacing), the pendulum uses
    UNIT masses and UNIT rod lengths across sizes here, so each joint's local
    environment matches across buckets — the clean default for a first
    size-transfer test. With cfg.data.vary_masses / vary_lengths each trajectory
    instead draws its own per-joint masses / rod lengths from the configured
    ranges (_sample_pendulum_params); the bucket then carries them as
    "train_params" / "val_params" so every rollout uses its own parameters.

    Partial observation (masked loss). Two ways to choose the observed joints:
      - cfg.data.observed_masses_per_size: {n: [observed joint indices] | "None"},
        an explicit pattern per size (same convention as the single-size
        observed_masses; a size with no entry or "None" is fully observed). This
        is what you want when the SAME hidden joint should be hidden at every
        size, e.g. {2: [0], 4: [0, 1, 3]} hides joint 1 resp. joint 2.
      - otherwise cfg.data.hide_fraction: round(hide_fraction * n) joints hidden
        at random (select_observed_masses; keeps >= 2 observed).
    The hidden joints' theta,p are dropped from the loss (obs_idx covers only the
    observed joints'). The rollout is still seeded with the true FULL initial
    condition — only the loss is masked.
    """
    lengths = jnp.ones(n)                                   # shared geometry: unit rods across sizes
    connectivity = build_pendulum_connectivity(n_nodes=n)
    params = PendulumSystemParams(
        masses=jnp.ones(n),                                # shared default; overridden per trajectory if vary_masses
        lengths=lengths,
        gravity=jnp.asarray(float(cfg.data.gravity)),
        connectivity=connectivity,
    )

    k_ic, k_split = jax.random.split(key, 2)
    N_per_size = int(cfg.data.N_per_size)

    # Optional per-node, per-trajectory masses / rod lengths (None -> the unit
    # values in `params`). Drawn from fold_in(key) so the IC/split keys above are
    # unchanged and runs with the flags off reproduce the old data exactly.
    m_traj, l_traj, per_sample_params = _sample_pendulum_params(cfg, key, n, N_per_size)

    # Sample ICs with the SAME masses/lengths each trajectory is integrated with, so
    # the conjugate momenta p = M(theta) thetadot are consistent with its system.
    y0s = sample_initial_conditions_pendulum(
        k_ic, cfg.data, n_nodes=n,
        masses=m_traj if m_traj is not None else params.masses,
        lengths=l_traj if l_traj is not None else lengths,
        N_ic=N_per_size,
    )
    ys = integrate_true(model=None, params=params, y0s=y0s, per_sample_params=per_sample_params)

    train_fraction = float(cfg.data.get("train_fraction", 0.85))
    if per_sample_params is None:
        train_ys, val_ys = split_train_val(k_split, ys, frac=train_fraction)
        train_params = val_params = None
    else:
        train_ys, val_ys, train_params, val_params = split_train_val(
            k_split, ys, frac=train_fraction, aux=per_sample_params
        )

    dim = int(cfg.data.dim)
    observed_masses = _observed_joints_for_size(cfg, n, key)
    obs_idx = mass_indices_to_state_indices(observed_masses, n_nodes=n, dim=dim)
    # Angle (periodic) state indices = the position block [0, n*dim). The buckets
    # loss wraps these onto (-pi, pi]; None disables it (ablation).
    angle_idx = jnp.arange(n * dim) if bool(cfg.training.get("angle_aware_loss", True)) else None
    hidden_idx = jnp.where(jnp.ones((2 * n * dim,), dtype=bool).at[obs_idx].set(False))[0]   # complement of obs_idx
    return {
        "n": n, "n_observed": int(observed_masses.shape[0]), "params": params, "obs_idx": obs_idx,
        "hidden_idx": hidden_idx,
        "hidden_joints": [j for j in range(n) if j not in set(int(m) for m in observed_masses)],
        "angle_idx": angle_idx,
        "train_ys": train_ys, "val_ys": val_ys,
        "train_params": train_params, "val_params": val_params,
    }


def _model_key(cfg):
    """
    Separate PRNG key for the model initialisation and the training-time randomness
    (batch shuffling, window sampling) when ``cfg.model_seed`` is set, e.g. ``+model_seed=3``
    on the command line. The data (initial conditions, masses, train/val split) always
    comes from ``cfg.seed``, so several models with different model_seed are trained on
    the SAME data -- the setting used for the seed statistics of the production runs.
    None (the default) keeps the old behaviour: everything derives from cfg.seed.
    """
    model_seed = cfg.get("model_seed", None)
    return None if model_seed is None else jax.random.PRNGKey(int(model_seed))


def run_varying_sizes(cfg, key, ts, model_key=None):
    """
    Phase 2: train one shared model on a mix of pendulum sizes, then evaluate on
    held-out sizes.

    Mode A (true ICs) or mode B (cfg.training.use_encoder: the graph encoder
    reconstructs each bucket's hidden joints from the observed history; it is
    weight-tied across nodes, so one encoder serves every size). Mode B needs a
    hidden joint in every training bucket (observed_masses_per_size / hide_fraction)
    and encoder_type 'graph_pendulum'; the flat 'mlp' encoder is size-locked.

    Multiple shooting (cfg.training.multiple_shooting.enabled, see
    src/multiple_shooting.py; bucket path only): every trajectory is generated as
    K consecutive windows of W = len(ts) steps (K*(W-1)+1 steps, same dt), the
    training loop seeds and rolls out each window on its own and adds a continuity
    penalty at the window boundaries (angles wrapped). `ts` stays the grid of ONE
    window, so curriculum, encoder history and the held-out evaluation are unchanged.
    """
    # Failed-rollout safeguard (training.drop_failed_rollouts, bucket path): the training
    # integrator is built with throw=False and train_curriculum_buckets drops the
    # trajectories that do not integrate instead of crashing (see its docstring).
    drop_failed = bool(cfg.training.get("drop_failed_rollouts", False))
    ms_cfg = cfg.training.get("multiple_shooting", None)
    ms_on = bool(ms_cfg is not None and ms_cfg.get("enabled", False))
    if ms_on:
        ms_K = int(ms_cfg.get("n_windows", 4))
        W = int(ts.shape[0])
        ts_data = jnp.linspace(0.0, float(ts[-1]) * ms_K, ms_K * (W - 1) + 1)
        print(f"Multiple shooting data: K={ms_K} windows of W={W} steps -> {int(ts_data.shape[0])} steps "
              f"per trajectory ({float(ts_data[-1]):.2f} s); continuity_weight={float(ms_cfg.get('continuity_weight', 1.0))}")
    else:
        ts_data = ts
    integrate_true = _make_true_integrator(cfg, ts_data)
    nhgnn_vf = _select_learned_vector_field(cfg)

    lr_schedule = cfg.training.get("lr_schedule", None)
    if lr_schedule is not None:
        lr_schedule = OmegaConf.to_container(lr_schedule, resolve=True)
    curriculum_fractions = list(cfg.training.get("curriculum_fractions", [1.0]))

    train_sizes = [int(n) for n in cfg.data.n_nodes_train]
    buckets = []
    for n in train_sizes:
        key, subkey = jax.random.split(key)
        bk = build_pendulum_bucket(n, subkey, cfg, integrate_true)
        buckets.append(bk)
        varying = "none" if bk["train_params"] is None else "/".join(sorted(bk["train_params"]))
        print(f"bucket n={n}: train {bk['train_ys'].shape}, val {bk['val_ys'].shape} "
              f"| observed {bk['n_observed']}/{n} joints | hidden {bk['hidden_joints']} "
              f"| per-trajectory params: {varying}")

    # ── Mode B: encoder reconstructs the hidden joints' ICs in every bucket ──
    use_encoder   = bool(cfg.training.get("use_encoder", False))
    history_steps = None
    if use_encoder:
        enc_type = str(cfg.training.get("encoder_type", "mlp")).lower()
        if enc_type != "graph_pendulum":
            raise ValueError(
                f"vary_sizes with use_encoder=True needs encoder_type='graph_pendulum' "
                f"(size-agnostic); got '{enc_type}'. 'mlp' is locked to one system size and "
                f"'graph' reads spring parameters the pendulum does not have."
            )
        fully_observed = [bk["n"] for bk in buckets if len(bk["hidden_joints"]) == 0]
        if fully_observed:
            raise ValueError(
                f"use_encoder=True but the training bucket(s) n={fully_observed} have no hidden "
                "joint: set observed_masses_per_size (or hide_fraction) so every size hides one."
            )
        history_steps = int(cfg.training.get("history_steps", 5))
        varying = sorted({k for bk in buckets if bk["train_params"] is not None for k in bk["train_params"]})
        print(f"Mode B (buckets): encoder_type={enc_type}, K={history_steps}, hidden joints per size "
              + ", ".join(f"n={bk['n']}: {bk['hidden_joints']}" for bk in buckets)
              + (f" | encoder receives per-trajectory {'/'.join(varying)}" if varying else ""))

    # Model is built after the buckets so the momentum input scale can be derived
    # from the training data (see _momentum_input_scale).
    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: init from its own key
        model_key, subkey = jax.random.split(model_key)
    model = build_model(cfg, subkey, p_scale=_momentum_input_scale(cfg, [b["train_ys"] for b in buckets]))

    # Partial curriculum runs (bucket path): training.stop_after_stage=k ends the run after stage k
    # (its checkpoint is on disk); training.start_stage=k+1 with training.init_from=<that run dir>
    # continues from those weights. The stages rebuild optimizer and LR schedule anyway, so the two
    # runs together follow the protocol of one uninterrupted run. Not in the yaml: pass them as
    # +training.stop_after_stage=1 / +training.start_stage=2 +training.init_from=<dir>.
    start_stage = int(cfg.training.get("start_stage", 1))
    stop_after_stage = cfg.training.get("stop_after_stage", None)
    stop_after_stage = None if stop_after_stage is None else int(stop_after_stage)
    init_from = cfg.training.get("init_from", None)
    if start_stage > 1 and init_from is None:
        raise ValueError(f"training.start_stage={start_stage} skips the earlier stages, so it needs "
                         "training.init_from=<run directory whose checkpoint holds the weights to continue from>.")
    if init_from is not None:
        init_dir = Path(hydra.utils.to_absolute_path(str(init_from)))
        init_cfg_file = init_dir / ".hydra" / "config.yaml"
        if not init_cfg_file.exists():
            raise FileNotFoundError(f"training.init_from: no saved config at {init_cfg_file}")
        init_cfg = OmegaConf.load(init_cfg_file)
        for section in ("model", "data"):       # same architecture and same data, or the continuation is not the same experiment
            mine = OmegaConf.to_container(cfg[section], resolve=True)
            theirs = OmegaConf.to_container(init_cfg[section], resolve=True)
            if mine != theirs:
                diff = {k: (theirs.get(k, "<absent>"), mine.get(k, "<absent>")) for k in sorted(set(mine) | set(theirs))
                        if mine.get(k, "<absent>") != theirs.get(k, "<absent>")}
                raise ValueError(f"training.init_from={init_dir}: its '{section}' config differs from this run's "
                                 f"(checkpoint value, this run's value): {diff}")
        if int(init_cfg.get("seed", cfg.seed)) != int(cfg.seed):
            raise ValueError(f"training.init_from={init_dir}: it was trained with seed={init_cfg.seed} (the data seed), "
                             f"this run uses seed={cfg.seed}")
        model = load_model(model_name=cfg.model.name, ckpt_dir=init_dir, model_like=model)
        print(f"Initial weights loaded from {init_dir} (its model_seed: {init_cfg.get('model_seed', None)}); "
              f"training starts at curriculum stage {start_stage}")
    model_params, model_static = eqx.partition(model, eqx.is_array)

    r_rtol = float(cfg.training.get("rtol", 1e-3))
    r_atol = float(cfg.training.get("atol", 1e-5))
    r_max  = int(cfg.training.get("max_steps", 4096))
    r_solver = str(cfg.training.get("integrator", "tsit5"))

    ckpt_dir = HydraConfig.get().runtime.output_dir
    save_checkpoint = make_save_checkpoint(cfg, ckpt_dir)

    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: training randomness from its own key
        model_key, subkey = jax.random.split(model_key)
    try:
        model_params, model_static, losses = train_curriculum_buckets(
            ts=ts,
            build_run_fn=lambda ts_stage: integrate_vector_field(ts_stage, nhgnn_vf, rtol=r_rtol, atol=r_atol, max_steps=r_max,
                                                                 integrator=r_solver, throw=not drop_failed),
            buckets=buckets,
            model_params=model_params,
            model_static=model_static,
            key=subkey,
            batch_size=int(cfg.training.batch_size),
            epochs=_epochs_setting(cfg),
            learning_rate=float(cfg.training.lr),
            curriculum_fractions=curriculum_fractions,
            lr_schedule=lr_schedule,
            max_grad_norm=float(cfg.training.get("grad_clip_norm", 1.0)),
            print_every=int(cfg.training.print_every),
            save_checkpoint=save_checkpoint,
            loss_normalization=str(cfg.training.get("loss_normalization", "none")),
            history_steps=history_steps,
            hidden_prior_fn=None,
            multiple_shooting=({"continuity_weight": float(ms_cfg.get("continuity_weight", 1.0))} if ms_on else None),
            drop_failed_rollouts=drop_failed,
            start_stage=start_stage,
            stop_after_stage=stop_after_stage,
        )
    except Exception as e:
        print(f"[ERROR] training crashed ({type(e).__name__}: {e}).")
        print(f"[ERROR] last completed-stage checkpoint (if any) is in {ckpt_dir}.")
        raise
    print("Training complete. Final validation loss:", losses["val"][-1])

    n_stages = len(fractions_to_horizons(curriculum_fractions, int(ts.shape[0])))
    if "stages_run" in losses and int(losses["stages_run"][1]) < n_stages:
        # Stopped before the last stage (training.stop_after_stage): the model is not final, so the
        # held-out evaluation is skipped; the stage checkpoint written by the training loop is the result.
        trained_model = eqx.combine(model_params, model_static)
        save_model(model_name=cfg.model.name, ckpt_dir=ckpt_dir, model=trained_model, aux={"losses": losses})
        save_losses(losses=losses, dir_name=ckpt_dir, model_name=cfg.model.name)
        print(f"Stopped after stage {int(losses['stages_run'][1])}: held-out size-transfer evaluation skipped. Model saved to {ckpt_dir}")
        return

    # ── Held-out size transfer ────────────────────────────────────────────────
    # Seeded exactly as training was (mode A: true ICs; mode B: encoder-reconstructed
    # hidden joints), so in mode B this is a genuine transfer number. The hidden
    # joints' own error is only identified up to a gauge in mode B, so the observed
    # joints' MSE is reported alongside the full-state one.
    trained_model = eqx.combine(model_params, model_static)
    trained_dynamics_model = getattr(trained_model, "dynamics", trained_model)
    run_full = integrate_vector_field(ts=ts, vector_field=nhgnn_vf)
    print("\n=== Held-out size transfer (rollout MSE, full state | observed joints) ===")
    for n in [int(n) for n in cfg.data.n_nodes_eval]:
        key, subkey = jax.random.split(key)
        bk = build_pendulum_bucket(n, subkey, cfg, integrate_true)
        ys_true = jnp.concatenate([bk["train_ys"], bk["val_ys"]], axis=0)[:, :int(ts.shape[0])]   # one window (= ts) when multiple shooting
        sample_params = None
        if bk["train_params"] is not None:
            sample_params = jax.tree_util.tree_map(
                lambda a, b: jnp.concatenate([a, b], axis=0), bk["train_params"], bk["val_params"]
            )
        y0_eval = seed_initial_conditions(
            trained_model, ys_true, bk["obs_idx"],
            hidden_indices=bk["hidden_idx"], history_steps=history_steps, hidden_prior_fn=None,
            system_params=bk["params"], per_sample_params=sample_params,
        )
        pred = run_full(model=trained_dynamics_model, params=bk["params"], y0s=y0_eval,
                        per_sample_params=sample_params)
        rollout_mse = float(jnp.mean((pred - ys_true) ** 2))
        obs_mse     = float(jnp.mean((pred[..., bk["obs_idx"]] - ys_true[..., bk["obs_idx"]]) ** 2))
        tag = "interpolation" if min(train_sizes) <= n <= max(train_sizes) else "extrapolation"
        print(f"  n={n:3d} ({tag}, hidden {bk['hidden_joints']}): rollout MSE = {rollout_mse:.6e} | observed = {obs_mse:.6e}")

    save_model(model_name=cfg.model.name, ckpt_dir=ckpt_dir, model=trained_model, aux={"losses": losses})
    save_losses(losses=losses, dir_name=ckpt_dir, model_name=cfg.model.name)
    print(f"Model saved to {ckpt_dir}")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config.yaml")
def main(cfg: DictConfig):

    key = jax.random.PRNGKey(cfg.seed)
    model_key = _model_key(cfg)          # None unless +model_seed=k is given

    ts = jnp.linspace(0.0, cfg.data.trajectory_length, cfg.data.trajectory_steps)

    # Phase 2: mix of sizes (one bucket per size). Handled separately.
    if cfg.data.get("vary_sizes", False):
        # Per-node loss weighting is only supported on the single-size path: with a
        # mix of sizes there is no single length-n weight vector that applies to all
        # buckets. Fail loudly rather than silently ignore the setting.
        if str(cfg.data.get("node_weights", "None")) != "None":
            raise NotImplementedError(
                "data.node_weights is only supported when vary_sizes: false (a single "
                "fixed size). With vary_sizes: true the sizes differ across buckets, so "
                "one length-n weight vector cannot apply to all of them. Set "
                "node_weights: 'None' or vary_sizes: false."
            )
        if bool(cfg.data.get("window_sampling", False)):
            raise NotImplementedError(
                "window_sampling is not yet wired for the bucket (vary_sizes: true) "
                "path; it currently applies only to the single-size path. Set "
                "window_sampling: false or vary_sizes: false."
            )
        run_varying_sizes(cfg, key, ts, model_key)
        return

    # ── Single fixed size = the one entry of n_nodes_train ────────────────────
    # Multiple shooting is wired on the bucket path only (run_varying_sizes); an
    # enabled flag here would be silently ignored and the run would be an ordinary
    # one. Fail loudly instead (a single size on the bucket path works too).
    if (int(cfg.training.get("start_stage", 1)) != 1 or cfg.training.get("stop_after_stage", None) is not None
            or cfg.training.get("init_from", None) is not None):
        raise NotImplementedError(
            "training.start_stage / stop_after_stage / init_from (partial curriculum runs) are only wired on the "
            "bucket path (data.vary_sizes: true); on the single-size path they would be silently ignored."
        )
    if bool(cfg.training.get("drop_failed_rollouts", False)):
        raise NotImplementedError(
            "training.drop_failed_rollouts is only wired on the bucket path (data.vary_sizes: true); "
            "set it false for a single-size run (or train the single size through the bucket path)."
        )
    _ms = cfg.training.get("multiple_shooting", None)
    if _ms is not None and bool(_ms.get("enabled", False)):
        raise NotImplementedError(
            "training.multiple_shooting.enabled is true, but multiple shooting is only "
            "implemented on the bucket path (data.vary_sizes: true). For a single size "
            "use e.g. data.vary_sizes=true data.n_nodes_train=[3] data.n_nodes_eval=[3] "
            "\"data.observed_masses_per_size={3:[0,2]}\", or set "
            "training.multiple_shooting.enabled=false."
        )
    train_sizes = [int(n) for n in cfg.data.n_nodes_train]
    if len(train_sizes) != 1:
        raise ValueError(
            "vary_sizes is false, so n_nodes_train must contain exactly one size "
            f"(the single pendulum to train on); got {train_sizes}. "
            "Set vary_sizes: true to train on a mix of sizes."
        )
    n_nodes = train_sizes[0]
    if len(cfg.data.masses) != n_nodes:
        raise ValueError(
            f"len(masses)={len(cfg.data.masses)} must equal n_nodes={n_nodes} "
            "(the single entry of n_nodes_train)."
        )
    if len(cfg.data.lengths) != n_nodes:
        raise ValueError(
            f"len(lengths)={len(cfg.data.lengths)} must equal n_nodes={n_nodes} "
            "(the single entry of n_nodes_train)."
        )

    # System parameters (physics) at the trained size.
    connectivity = build_pendulum_connectivity(n_nodes=n_nodes)
    systemparams = PendulumSystemParams(
        masses=jnp.array(cfg.data.masses),
        lengths=jnp.array(cfg.data.lengths),
        gravity=jnp.asarray(float(cfg.data.gravity)),
        connectivity=connectivity,
    )

    # Optional per-node, per-trajectory masses / rod lengths (cfg.data.vary_masses /
    # vary_lengths). None -> every trajectory uses the config values in
    # `systemparams`. Keys come from fold_in(key) without consuming `key`, so the IC
    # key below is the same as before and runs with both flags off reproduce the
    # old data exactly.
    m_traj, l_traj, per_sample_params = _sample_pendulum_params(cfg, key, n_nodes, int(cfg.data.N_ic))
    if per_sample_params is not None:
        print("Per-trajectory parameters:", ", ".join(
            f"{k} in [{float(v.min()):.3g}, {float(v.max()):.3g}]" for k, v in per_sample_params.items()))

    # Sample ICs (angles + angular velocities -> conjugate momenta via M(theta)).
    # Shared parameters are read from cfg.data; varying ones are passed per
    # trajectory, so the momenta always match the system each sample is integrated with.
    key, subkey = jax.random.split(key)
    y0s = sample_initial_conditions_pendulum(subkey, cfg.data, n_nodes=n_nodes, masses=m_traj, lengths=l_traj)

    integrate_true = _make_true_integrator(cfg, ts)
    ys_all = integrate_true(model=None, params=systemparams, y0s=y0s, per_sample_params=per_sample_params)
    print("ys_all.shape:", ys_all.shape)  # (N, T, 2*dim*n_nodes)

    key, subkey = jax.random.split(key)
    train_fraction = float(cfg.data.get("train_fraction", 0.85))
    # Split by TRAJECTORY first (before any windowing) so sub-windows from the same
    # trajectory cannot leak across the train/val boundary. The per-trajectory
    # parameters are split with the same permutation.
    if per_sample_params is None:
        train_ys, val_ys = split_train_val(subkey, ys_all, frac=train_fraction)
        train_params = val_params = None
    else:
        train_ys, val_ys, train_params, val_params = split_train_val(
            subkey, ys_all, frac=train_fraction, aux=per_sample_params
        )

    # Window sampling: cut random sub-windows out of the (longer) generated
    # trajectories, so training sees the on-trajectory (invariant) distribution
    # rather than only the sampled release states. Off -> full trajectory from t=0
    # (original behaviour). Autonomous system, so a random-offset window is a valid
    # trajectory starting at t=0; ts_train is the matching length-W time grid.
    if bool(cfg.data.get("window_sampling", False)):
        W          = int(cfg.data.window_steps)
        n_windows  = int(cfg.data.get("n_windows_per_ic", 1))
        offset_min = int(cfg.data.get("offset_min", 0))
        overlap    = bool(cfg.data.get("allow_overlap", False))
        key, kw_tr, kw_va = jax.random.split(key, 3)
        train_data, src_tr = extract_random_windows(kw_tr, train_ys, W, n_windows, offset_min, overlap)
        val_data,   src_va = extract_random_windows(kw_va, val_ys,   W, n_windows, offset_min, overlap)
        ts_train = ts[:W]
        # Every window inherits the parameters of the trajectory it was cut from.
        if train_params is not None:
            train_params = jax.tree_util.tree_map(lambda a: a[src_tr], train_params)
            val_params   = jax.tree_util.tree_map(lambda a: a[src_va], val_params)
        print(f"Window sampling: W={W} steps, n_windows/IC={n_windows}, "
              f"offset_min={offset_min}, overlap={overlap} | from T_gen={int(ys_all.shape[1])}")
    else:
        train_data, val_data = train_ys, val_ys
        ts_train = ts
    print(f"Train: {train_data.shape},  Val: {val_data.shape}")

    # Observed state indices (both theta and p for each observed joint); None = fully observed.
    if cfg.data.observed_masses == "None":
        observed_indices = None
    else:
        observed_indices = mass_indices_to_state_indices(
            list(cfg.data.observed_masses), n_nodes=n_nodes, dim=int(cfg.data.dim),
        )

    # Optional per-joint loss weights (length n_nodes; joint i's weight covers its
    # theta and p). "None" -> unweighted. Only the ratios matter (train normalises by
    # the sum). Weights on hidden joints are ignored (train warns on a non-neutral one).
    if str(cfg.data.get("node_weights", "None")) == "None":
        node_weights = None
    else:
        node_weights = jnp.array([float(w) for w in cfg.data.node_weights])
        if node_weights.shape[0] != n_nodes:
            raise ValueError(
                f"len(node_weights)={node_weights.shape[0]} must equal n_nodes={n_nodes} "
                "(the single entry of n_nodes_train)."
            )

    # ── Mode B: reconstruct hidden-joint ICs from the observed history ────────
    # The encoder plumbing (build_model -> LearnedICModelWrapper, trained jointly) is generic
    # and works here. NOTE: unlike the chain, there is NO physics prior yet — the
    # chain's make_position_interp_prior interpolates 1D positions along a line,
    # which is meaningless for angles — so hidden_prior_fn stays None (the encoder
    # predicts the hidden IC from scratch). A pendulum-specific angle prior is a
    # later step.
    use_encoder     = bool(cfg.training.get("use_encoder", False))
    history_steps   = None
    hidden_indices  = None
    hidden_prior_fn = None
    if use_encoder:
        if observed_indices is None:
            raise ValueError(
                "use_encoder=True needs observed_masses set (there must be hidden "
                "joints to reconstruct); got observed_masses='None' (fully observed)."
            )
        state_dim      = 2 * n_nodes * int(cfg.data.dim)
        hidden_mask    = jnp.ones((state_dim,), dtype=bool).at[observed_indices].set(False)
        hidden_indices = jnp.where(hidden_mask)[0]
        history_steps  = int(cfg.training.get("history_steps", 5))
        enc_type = str(cfg.training.get("encoder_type", "mlp")).lower()
        if enc_type == "graph":
            raise ValueError(
                "training.encoder_type='graph' is the SPRING-system graph encoder (it "
                "reads spring_constants/rest_lengths, which PendulumSystemParams has no "
                "attribute for). For the pendulum use encoder_type='graph_pendulum' "
                "(size-agnostic, pendulum features) or 'mlp' (fixed size)."
            )
        print(f"Mode B: encoder_type={enc_type}, K={history_steps}, "
              f"observed_state={int(observed_indices.shape[0])}, "
              f"hidden_state={int(hidden_indices.shape[0])} (no IC prior yet)")
        if per_sample_params is not None:
            # seed_initial_conditions receives the same per-trajectory overrides as
            # the integrator, so the encoder encodes each history with the masses /
            # lengths its rollout uses.
            print(f"        encoder receives per-trajectory {'/'.join(sorted(per_sample_params))}")

    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: init from its own key
        model_key, subkey = jax.random.split(model_key)
    nhgnn_model = build_model(
        cfg, subkey, observed_indices, hidden_indices,
        p_scale=_momentum_input_scale(cfg, [train_data]),
    )
    nhgnn_params, nhgnn_static = eqx.partition(nhgnn_model, eqx.is_array)

    lr_schedule = cfg.training.get("lr_schedule", None)
    if lr_schedule is not None:
        lr_schedule = OmegaConf.to_container(lr_schedule, resolve=True)
    curriculum_fractions = list(cfg.training.get("curriculum_fractions", [1.0]))

    nhgnn_vector_field = _select_learned_vector_field(cfg)

    r_rtol = float(cfg.training.get("rtol", 1e-3))
    r_atol = float(cfg.training.get("atol", 1e-5))
    r_max  = int(cfg.training.get("max_steps", 4096))
    r_solver = str(cfg.training.get("integrator", "tsit5"))

    # Angle-aware loss: the angles are the position block [0, n*dim) of the flat
    # state, so their loss residual is wrapped onto (-pi, pi]. Set
    # training.angle_aware_loss: false to ablate (falls back to plain MSE).
    angle_aware   = bool(cfg.training.get("angle_aware_loss", True))
    angle_indices = jnp.arange(n_nodes * int(cfg.data.dim)) if angle_aware else None

    # Persist after every curriculum stage so a crash in a later stage still leaves
    # the last good model on disk instead of losing the whole run.
    ckpt_dir = HydraConfig.get().runtime.output_dir
    save_checkpoint = make_save_checkpoint(cfg, ckpt_dir)

    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: training randomness from its own key
        model_key, subkey = jax.random.split(model_key)
    try:
        model_params, model_static, losses = train_curriculum(
            ts=ts_train,
            build_run_fn=lambda ts_stage: integrate_vector_field(
                ts_stage, nhgnn_vector_field, rtol=r_rtol, atol=r_atol, max_steps=r_max, integrator=r_solver
            ),
            train_data=train_data,
            val_data=val_data,
            system_params=systemparams,
            model_params=nhgnn_params,
            model_static=nhgnn_static,
            key=subkey,
            batch_size=int(cfg.training.batch_size),
            epochs=_epochs_setting(cfg),
            learning_rate=float(cfg.training.lr),
            curriculum_fractions=curriculum_fractions,
            lr_schedule=lr_schedule,
            max_grad_norm=float(cfg.training.get("grad_clip_norm", 1.0)),
            observed_indices=observed_indices,
            per_sample_params=train_params,
            val_per_sample_params=val_params,
            print_every=int(cfg.training.print_every),
            save_checkpoint=save_checkpoint,
            history_steps=history_steps,
            hidden_indices=hidden_indices,
            hidden_prior_fn=hidden_prior_fn,
            angle_indices=angle_indices,
            node_weights=node_weights,
            reset_optimizer_per_stage=bool(cfg.training.get("reset_optimizer_per_stage", False)),
            loss_normalization=str(cfg.training.get("loss_normalization", "none")),
        )
    except Exception as e:
        print(f"[ERROR] training crashed ({type(e).__name__}: {e}).")
        print(f"[ERROR] last completed-stage checkpoint (if any) is in {ckpt_dir}.")
        raise

    print("Training complete. Final validation loss:", losses["val"][-1])

    # Final save (redundant with the last per-stage checkpoint on success, kept so
    # the success path is explicit).
    trained_model = eqx.combine(model_params, model_static)
    save_model(model_name=cfg.model.name, ckpt_dir=ckpt_dir, model=trained_model, aux={"losses": losses})
    print(f"Model saved to {ckpt_dir}")
    save_losses(losses=losses, dir_name=ckpt_dir, model_name=cfg.model.name)
    return


if __name__ == "__main__":
    main()
