import jax
import jax.numpy as jnp
import hydra
import rootutils
import equinox as eqx
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.integration import integrate_vector_field
from src.sampling import split_train_val, sample_masses, select_observed_masses, extract_random_windows
from experiments.mass_spring_lattice.sample_ic import sample_initial_conditions_lattice
from src.training import train_curriculum, train_curriculum_buckets, mass_indices_to_state_indices, seed_initial_conditions
from src.io import save_model, save_losses
from src.utils import build_model, make_save_checkpoint, epochs_setting, make_true_integrator, vector_field_for_model
from experiments.mass_spring_lattice.vector_fields import true_vector_field
from experiments.mass_spring_lattice.systemparams import LatticeSystemParams
from experiments.mass_spring_lattice.geometry import geometry_from_cfg, surface_nodes, interior_nodes_by_depth
import numpy as np
from experiments.mass_spring_lattice.priors import make_lattice_displacement_prior


def _geometry(cfg, geometry=None):
    """
    The geometry (rest positions, connectivity, rest lengths) described by
    cfg.data.geometry, or by `geometry` (one block of data.geometries_train / _eval
    on the bucket path), checked against cfg.data.dim. dim stays an explicit config
    key because build_model reads it for the model's input_dim; this guarantees
    the two cannot disagree.
    """
    geom = geometry_from_cfg(cfg.data, geometry)
    dim = int(cfg.data.dim)
    if geom.dim != dim:
        raise ValueError(
            f"geometry '{geom.tag}' is {geom.dim}-dimensional but data.dim={dim}; "
            "use a 2D geometry (shape [n_x, n_y] / box [b_x, b_y]) for dim 2 and 3D for dim 3."
        )
    return geom


def _node_masses(cfg, n_nodes):
    """cfg.data.masses as an (n_nodes,) array: a per-node list, or one number for all nodes."""
    m = cfg.data.masses
    if isinstance(m, (int, float)):
        return jnp.full((n_nodes,), float(m))
    m = [float(x) for x in m]
    if len(m) != n_nodes:
        raise ValueError(
            f"len(data.masses)={len(m)} must equal the number of nodes {n_nodes} "
            "of the geometry, or give a single number for all nodes."
        )
    return jnp.array(m)


def _resolve_hide_max(hide_max, n_nodes):
    """hide_max as a number of nodes: an int is used as is; a float in (0, 1) is a fraction of n_nodes."""
    if isinstance(hide_max, float) and 0.0 < hide_max < 1.0:
        return max(1, int(round(hide_max * n_nodes)))
    if isinstance(hide_max, float) and not float(hide_max).is_integer():
        raise ValueError(f"data.hide_max={hide_max}: use an int (count) or a float in (0, 1) (fraction of nodes).")
    return int(hide_max)


def _observed_nodes(cfg, geom):
    """
    cfg.data.observed_masses -> list of observed node indices, or None (fully observed).
    Options: "None"; a list of flat node indices; "surface" = the nodes on the
    boundary of the convex hull of the rest positions (the boundary ring/faces of
    a regular lattice, the outside of an irregular graph). With "surface",
    cfg.data.hide_max (optional) caps the number of hidden nodes, the other
    interior nodes are observed too: an int is a count (hide_max: 1 hides a single
    node on a random graph); a float in (0, 1) is a fraction of the TOTAL node count,
    rounded to the nearest integer with a floor of 1 (hide_max: 0.15 -> 1 of 9,
    3 of 20, 7 of 48), capped by the number of interior nodes. Which interior
    nodes are hidden is set by cfg.data.hide_select:
    "sorted" (default) = the hide_max MOST interior nodes; "random" = hide_max
    interior nodes drawn at random, reproducibly from cfg.data.hide_seed and the
    geometry's tag (see geometry.interior_nodes_by_depth).
    """
    observed_masses = cfg.data.observed_masses
    if isinstance(observed_masses, str):
        if observed_masses == "None":
            return None
        if observed_masses.lower() == "surface":
            observed = set(surface_nodes(geom))
            hide_max = cfg.data.get("hide_max", None)
            if hide_max is not None:
                n_hide = _resolve_hide_max(hide_max, geom.n_nodes)
                hidden = interior_nodes_by_depth(geom, select=str(cfg.data.get("hide_select", "sorted")),
                                                 seed=int(cfg.data.get("hide_seed", 0)))[:n_hide]
                observed = set(range(geom.n_nodes)) - set(hidden)
            return sorted(observed)
        raise ValueError(f"data.observed_masses='{observed_masses}' not understood: use \"None\", \"surface\" or a list.")
    return [int(m) for m in observed_masses]


def _encoder_input_scales(cfg, train_arrays, params_list):
    """
    Fixed input scales for the lattice encoder (LatticeGraphICEncoder with
    encoder_scaled_inputs): the training-set std of the spring EXTENSIONS
    (|q_i - q_j| - rest_length over all springs, samples and steps) and of the
    momentum block. Computed once from TRAINING data only (several arrays for
    the bucket path, pooled) and stored in the checkpoint by build_model, so
    evaluation reproduces the scaling. Returns (q_scale, p_scale) = (1, 1) when
    the flag is off (unchanged behaviour).
    """
    if not (bool(cfg.training.get("use_encoder", False))
            and bool(cfg.training.get("encoder_scaled_inputs", False))):
        return 1.0, 1.0
    ext, mom = [], []
    for ys, params in zip(train_arrays, params_list):
        ys = jnp.asarray(ys)
        n_nodes = int(params.masses.shape[0])
        dim = ys.shape[-1] // (2 * n_nodes)
        q = ys[..., :n_nodes * dim].reshape(ys.shape[0], ys.shape[1], n_nodes, dim)
        i, j = params.connectivity[:, 0], params.connectivity[:, 1]
        d = jnp.linalg.norm(q[:, :, j] - q[:, :, i], axis=-1)       # (N, T, n_springs)
        ext.append((d - params.rest_lengths[None, None, :]).reshape(-1))
        mom.append(ys[..., n_nodes * dim:].reshape(-1))
    q_scale = max(float(jnp.concatenate(ext).std()), 1e-3)
    p_scale = max(float(jnp.concatenate(mom).std()), 1e-3)
    print(f"Encoder input scales: q_scale (spring extension std) = {q_scale:.4g}, "
          f"p_scale (momentum std) = {p_scale:.4g}")
    return q_scale, p_scale


def build_lattice_system_params(cfg, geom, masses):
    """LatticeSystemParams for one geometry (connectivity, rest lengths and rest positions from it)."""
    return LatticeSystemParams(
        masses=masses,
        spring_constants=jnp.full((geom.n_springs,), float(cfg.data.spring_constant)),
        rest_lengths=jnp.asarray(geom.rest_lengths),
        connectivity=jnp.asarray(geom.connectivity),
        rest_positions=jnp.asarray(geom.rest_positions),
        shape=geom.shape,
        spring_type=cfg.data.spring_type,
        nonlinear_coeff=float(cfg.data.nonlinear_coeff),
    )


def build_lattice_bucket(geometry, key, cfg, integrate_true):
    """
    Build one fixed-geometry 'bucket' for the varying-size dataset.

    `geometry` is one geometry block (regular lattice or poisson_delaunay graph, see
    geometry.py); all trajectories of the bucket share that graph. Masses vary
    per trajectory when cfg.data.vary_masses is set.

    Partial observation: the hidden nodes' q and p are dropped from the loss. Which
    nodes are observed:
      - cfg.data.observed_masses "surface": the convex-hull boundary of THIS
        geometry (a lattice without an interior, e.g. 2x3, is then fully
        observed); cfg.data.hide_max caps the hidden nodes to the most interior ones;
      - cfg.data.observed_masses "None": random hiding by cfg.data.hide_fraction
        (0.0 = fully observed), as before;
      - a list of node indices is geometry-specific and refused on this path.
    Mode A seeds every rollout with the true FULL initial condition. Mode B
    (cfg.training.use_encoder) seeds the hidden nodes with this bucket's own
    displacement prior + the shared encoder, so the bucket also carries
    "hidden_idx", "hidden_nodes" and "hidden_prior_fn" (train_curriculum_buckets
    uses the per-bucket prior because it depends on the shape). A fully observed
    bucket in mode B simply has nothing to reconstruct: its rollouts start from
    the true IC and it supervises the dynamics only.
    """
    geom = _geometry(cfg, geometry)
    n_nodes, dim = geom.n_nodes, geom.dim
    params = build_lattice_system_params(cfg, geom, masses=jnp.ones(n_nodes))  # placeholder masses

    k_mass, k_ic, k_split = jax.random.split(key, 3)
    N_per_size = int(cfg.data.N_per_size)
    # Per-trajectory parameter overrides: a dict {field: (N, ...)} applied on top of
    # ``params`` for every trajectory (None = every trajectory uses ``params``).
    if cfg.data.get("vary_masses", False):
        per_sample_params = {"masses": sample_masses(k_mass, n_nodes, N_per_size, cfg.data)}
    else:
        per_sample_params = None

    y0s = sample_initial_conditions_lattice(k_ic, cfg.data, geom.rest_positions, N_ic=N_per_size)
    ys = integrate_true(model=None, params=params, y0s=y0s, per_sample_params=per_sample_params)

    train_fraction = float(cfg.data.get("train_fraction", 0.85))
    if per_sample_params is None:
        train_ys, val_ys = split_train_val(k_split, ys, frac=train_fraction)
        train_params = val_params = None
    else:
        train_ys, val_ys, train_params, val_params = split_train_val(
            k_split, ys, frac=train_fraction, aux=per_sample_params
        )

    # Observed-node selection. Only the loss is masked; the rollout is still
    # seeded with the true full state.
    obs_spec = cfg.data.get("observed_masses", "None")
    if isinstance(obs_spec, str) and obs_spec.lower() == "surface":
        observed_masses = jnp.asarray(_observed_nodes(cfg, geom), dtype=int)   # per geometry (+ hide_max)
    elif isinstance(obs_spec, str) and obs_spec == "None":
        hide_fraction = float(cfg.data.get("hide_fraction", 0.0))        # 0 -> fully observed
        observed_masses = select_observed_masses(
            jax.random.fold_in(key, 12345), n_nodes, hide_fraction, keep_endpoints=False
        )
    else:
        raise ValueError(
            f"data.observed_masses={obs_spec} is a node list, which is geometry-specific; on the "
            "varying-size (bucket) path use \"surface\" (hull boundary of every geometry) or "
            "\"None\" with data.hide_fraction."
        )
    obs_idx = mass_indices_to_state_indices(observed_masses, n_nodes=n_nodes, dim=dim)
    observed_nodes = sorted(int(m) for m in np.asarray(observed_masses))
    hidden_nodes   = [m for m in range(n_nodes) if m not in set(observed_nodes)]
    hidden_idx     = jnp.where(jnp.ones((2 * n_nodes * dim,), dtype=bool).at[obs_idx].set(False))[0]
    # Per-bucket hidden-IC prior (mode B; None in mode A, when use_ic_prior is
    # false, or when nothing is hidden at this geometry).
    hidden_prior_fn = None
    if bool(cfg.training.get("use_encoder", False)) and hidden_nodes:
        hidden_prior_fn = make_lattice_displacement_prior(cfg, geom, hidden_idx, observed_nodes)
    return {
        "n": n_nodes, "n_observed": int(observed_masses.shape[0]), "tag": geom.tag, "geometry": geom,
        "params": params, "obs_idx": obs_idx,
        "hidden_idx": hidden_idx, "hidden_nodes": hidden_nodes, "hidden_prior_fn": hidden_prior_fn,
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
    Phase 2: train one shared model on a mix of geometries (data.geometries_train:
    regular lattices and/or random graphs, one bucket each), then evaluate on the
    held-out geometries of data.geometries_eval.

    Mode A (true ICs) or mode B (cfg.training.use_encoder: the size-agnostic graph
    encoder reconstructs each bucket's hidden nodes from the observed history,
    seeded with that bucket's displacement prior). Buckets with no hidden node
    (e.g. "surface" on 2x3) are allowed in mode B and start from the true IC.
    """
    # Multiple shooting (training.multiple_shooting.enabled, see src/multiple_shooting.py):
    # generate K consecutive windows per trajectory, i.e. K*(W-1)+1 steps on the same dt
    # (windows share their boundary step); the training loop cuts them into windows. `ts`
    # (W steps) stays the rollout grid of one window, so curriculum, encoder history and
    # evaluation are unchanged.
    ms_cfg = cfg.training.get("multiple_shooting", None)
    ms_on = bool(ms_cfg is not None and ms_cfg.get("enabled", False))
    if ms_on:
        ms_K = int(ms_cfg.get("n_windows", 4))
        W = int(ts.shape[0])
        ts_data = jnp.linspace(0.0, float(ts[-1]) * ms_K, ms_K * (W - 1) + 1)
        print(f"Multiple shooting data: K={ms_K} windows of W={W} steps -> {int(ts_data.shape[0])} steps per trajectory")
    else:
        ts_data = ts
    integrate_true = make_true_integrator(cfg, ts_data, true_vector_field)   # tight data_rtol/atol
    # Hamiltonian models -> symplectic gradient of H; direct-field baselines
    # (graph_ode_transferable, gcde) -> the model's own output (src.utils lookup).
    nhgnn_vf = vector_field_for_model(cfg.model.name)

    lr_schedule = cfg.training.get("lr_schedule", None)
    if lr_schedule is not None:
        lr_schedule = OmegaConf.to_container(lr_schedule, resolve=True)
    curriculum_fractions = list(cfg.training.get("curriculum_fractions", [1.0]))

    train_geometries = list(cfg.data.geometries_train)
    buckets = []
    for geometry in train_geometries:
        key, subkey = jax.random.split(key)
        bk = build_lattice_bucket(geometry, subkey, cfg, integrate_true)
        buckets.append(bk)
        print(f"bucket {bk['tag']} (n_nodes={bk['n']}, n_springs={bk['geometry'].n_springs}): "
              f"train {bk['train_ys'].shape}, val {bk['val_ys'].shape} "
              f"| observed {bk['n_observed']}/{bk['n']} nodes | hidden {bk['hidden_nodes']}")

    # ── Mode B: encoder reconstructs the hidden nodes' ICs in every bucket ──
    use_encoder   = bool(cfg.training.get("use_encoder", False))
    history_steps = None
    if use_encoder:
        enc_type = str(cfg.training.get("encoder_type", "mlp")).lower()
        if enc_type not in ("graph", "graph_lattice"):
            raise ValueError(
                f"vary_sizes with use_encoder=True needs a size-agnostic spring encoder: "
                f"encoder_type 'graph_lattice' or 'graph'; got '{enc_type}' ('mlp' is "
                "locked to one size, 'graph_pendulum' is for the pendulum)."
            )
        if enc_type == "graph_lattice" and not bool(cfg.training.get("use_ic_prior", True)):
            raise ValueError(
                "encoder_type='graph_lattice' is translation-invariant, so it can only "
                "output a CORRECTION to a hidden-IC prior; set training.use_ic_prior=true."
            )
        if all(len(bk["hidden_nodes"]) == 0 for bk in buckets):
            raise ValueError(
                "use_encoder=True but no training bucket has a hidden node: set "
                "data.observed_masses=\"surface\" with shapes that have an interior, or "
                "data.hide_fraction > 0."
            )
        history_steps = int(cfg.training.get("history_steps", 5))
        print(f"Mode B (buckets): encoder_type={enc_type}, K={history_steps}, "
              f"prior={'lattice displacement interpolation' if bool(cfg.training.get('use_ic_prior', True)) else 'none'} | "
              + ", ".join(f"{bk['tag']}: hidden {bk['hidden_nodes'] or 'none (true IC)'}" for bk in buckets))

    # Model is built after the buckets so the encoder's input scales can be
    # derived from the (pooled) training data.
    q_scale, p_scale = _encoder_input_scales(cfg, [b["train_ys"] for b in buckets], [b["params"] for b in buckets])
    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: init from its own key
        model_key, subkey = jax.random.split(model_key)
    model = build_model(cfg, subkey, p_scale=p_scale, q_scale=q_scale)
    model_params, model_static = eqx.partition(model, eqx.is_array)

    r_rtol = float(cfg.training.get("rtol", 1e-3))
    r_atol = float(cfg.training.get("atol", 1e-5))
    r_max  = int(cfg.training.get("max_steps", 4096))
    r_solver = str(cfg.training.get("integrator", "tsit5"))

    # Checkpoint after every curriculum stage (see make_save_checkpoint): a crash
    # in a later stage still leaves the last good model on disk.
    ckpt_dir = HydraConfig.get().runtime.output_dir
    save_checkpoint = make_save_checkpoint(cfg, ckpt_dir)

    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: training randomness from its own key
        model_key, subkey = jax.random.split(model_key)
    try:
        model_params, model_static, losses = train_curriculum_buckets(
            ts=ts,
            build_run_fn=lambda ts_stage: integrate_vector_field(ts_stage, nhgnn_vf, rtol=r_rtol, atol=r_atol, max_steps=r_max, integrator=r_solver),
            buckets=buckets,
            model_params=model_params,
            model_static=model_static,
            key=subkey,
            batch_size=int(cfg.training.batch_size),
            epochs=epochs_setting(cfg),
            learning_rate=float(cfg.training.lr),
            curriculum_fractions=curriculum_fractions,
            lr_schedule=lr_schedule,
            max_grad_norm=float(cfg.training.get("grad_clip_norm", 1.0)),
            print_every=int(cfg.training.print_every),
            save_checkpoint=save_checkpoint,
            loss_normalization=str(cfg.training.get("loss_normalization", "none")),
            history_steps=history_steps,
            hidden_prior_fn=None,            # each bucket carries its own (shape-dependent) prior
            multiple_shooting=({"continuity_weight": float(ms_cfg.get("continuity_weight", 1.0))} if ms_on else None),
        )
    except Exception as e:
        # A stage crashed. Any COMPLETED stage was already checkpointed, so the
        # last good model is on disk in ckpt_dir.
        print(f"[ERROR] training crashed ({type(e).__name__}: {e}).")
        print(f"[ERROR] last completed-stage checkpoint (if any) is in {ckpt_dir}.")
        raise
    print("Training complete. Final validation loss:", losses["val"][-1])

    # ── Held-out geometry transfer: roll the trained model out on unseen geometries ─
    # Seeded exactly as training was (mode A: true ICs; mode B: encoder-reconstructed
    # hidden nodes with that geometry's prior), so in mode B this is a genuine
    # transfer number. Hidden nodes are only identified up to a gauge (translation)
    # in mode B, so the observed-node MSE is reported alongside the full-state one.
    trained_model = eqx.combine(model_params, model_static)
    trained_dynamics_model = getattr(trained_model, "dynamics", trained_model)
    run_full = integrate_vector_field(ts=ts, vector_field=nhgnn_vf, rtol=1e-5, atol=1e-7)   # eval: tight
    train_n = [bk["n"] for bk in buckets]
    print("\n=== Held-out geometry transfer (rollout MSE, full state | observed nodes) ===")
    for geometry in list(cfg.data.geometries_eval):
        key, subkey = jax.random.split(key)
        bk = build_lattice_bucket(geometry, subkey, cfg, integrate_true)
        ys_true = jnp.concatenate([bk["train_ys"], bk["val_ys"]], axis=0)[:, :int(ts.shape[0])]   # one window (= ts) when multiple shooting
        sample_params = None
        if bk["train_params"] is not None:
            sample_params = jax.tree_util.tree_map(
                lambda a, b: jnp.concatenate([a, b], axis=0), bk["train_params"], bk["val_params"]
            )
        y0_eval = seed_initial_conditions(
            trained_model, ys_true, bk["obs_idx"],
            hidden_indices=bk["hidden_idx"], history_steps=history_steps,
            hidden_prior_fn=bk["hidden_prior_fn"], system_params=bk["params"],
            per_sample_params=sample_params,
        )
        pred = run_full(model=trained_dynamics_model, params=bk["params"], y0s=y0_eval, per_sample_params=sample_params)
        rollout_mse = float(jnp.mean((pred - ys_true) ** 2))
        obs_mse     = float(jnp.mean((pred[..., bk["obs_idx"]] - ys_true[..., bk["obs_idx"]]) ** 2))
        tag = "n interpolation" if min(train_n) <= bk["n"] <= max(train_n) else "n extrapolation"
        print(f"  {bk['tag']} (n_nodes={bk['n']}, {tag}, hidden {bk['hidden_nodes']}): "
              f"rollout MSE = {rollout_mse:.6e} | observed = {obs_mse:.6e}")

    # ckpt_dir already defined above (used for per-stage checkpoints).
    save_model(model_name=cfg.model.name, ckpt_dir=ckpt_dir, model=trained_model, aux={"losses": losses})
    save_losses(losses=losses, dir_name=ckpt_dir, model_name=cfg.model.name)
    print(f"Model saved to {ckpt_dir}")


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config.yaml")
def main(cfg: DictConfig):

    key = jax.random.PRNGKey(cfg.seed)
    model_key = _model_key(cfg)          # None unless +model_seed=k is given

    ts = jnp.linspace(0.0, cfg.data.trajectory_length, cfg.data.trajectory_steps)

    # Phase 2: mix of geometries (one bucket per geometry). Handled separately.
    if cfg.data.get("vary_sizes", False):
        if bool(cfg.data.get("window_sampling", False)):
            raise NotImplementedError(
                "window_sampling is only wired for the single-size path (as in the "
                "pendulum). Set data.window_sampling=false or data.vary_sizes=false."
            )
        run_varying_sizes(cfg, key, ts, model_key)
        return

    geom = _geometry(cfg)
    n_nodes, dim = geom.n_nodes, geom.dim
    node_masses = _node_masses(cfg, n_nodes)
    print(f"Geometry {geom.tag} in {dim}D: n_nodes={n_nodes}, n_springs={geom.n_springs}, "
          f"rest lengths [{float(geom.rest_lengths.min()):.3g}, {float(geom.rest_lengths.max()):.3g}]")

    key, subkey = jax.random.split(key)
    y0s = sample_initial_conditions_lattice(subkey, cfg.data, geom.rest_positions)

    # Phase 1: optionally give each trajectory its own per-node masses.
    # per_sample_params is a dict of per-trajectory parameter overrides, here
    # {"masses": (N_ic, n_nodes)}; None => homogeneous (config masses).
    if cfg.data.get("vary_masses", False):
        key, subkey = jax.random.split(key)
        per_sample_params = {"masses": sample_masses(subkey, n_nodes, int(cfg.data.N_ic), cfg.data)}
    else:
        per_sample_params = None

    integrate_true = make_true_integrator(cfg, ts, true_vector_field)   # tight data_rtol/atol

    systemparams = build_lattice_system_params(cfg, geom, masses=node_masses)

    ys_all = integrate_true(
        model=None,
        params=systemparams,
        y0s=y0s,
        per_sample_params=per_sample_params,
    )
    print("ys_all.shape:", ys_all.shape)  # (N, T, 2*dim*n_nodes)

    key, subkey = jax.random.split(key)
    train_fraction = float(cfg.data.get("train_fraction", 0.85))
    # Split by TRAJECTORY first (before any windowing) so sub-windows from the same
    # trajectory cannot leak across the train/val boundary.
    if per_sample_params is None:
        train_ys, val_ys = split_train_val(subkey, ys_all, frac=train_fraction)
        train_params = val_params = None
    else:
        train_ys, val_ys, train_params, val_params = split_train_val(
            subkey, ys_all, frac=train_fraction, aux=per_sample_params
        )

    # Window sampling (as in the pendulum): cut random sub-windows out of the
    # longer generated trajectories, so training sees on-trajectory states
    # (spatially correlated displacements) rather than the rest-lattice-plus-noise
    # release states. Off -> full trajectory from t=0 (original behaviour). The
    # system is autonomous, so a random-offset window is a valid trajectory
    # starting at t=0; ts_train is the matching length-W time grid.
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

    observed_nodes = _observed_nodes(cfg, geom)       # None | list of flat node indices
    if observed_nodes is None:
        observed_indices = None  # None = fully observed system
    else:
        if any(m < 0 or m >= n_nodes for m in observed_nodes):
            raise ValueError(f"data.observed_masses has indices outside [0, {n_nodes - 1}]")
        # Expand observed NODE indices to flat state indices (q and p, all dim comps).
        observed_indices = mass_indices_to_state_indices(observed_nodes, n_nodes=n_nodes, dim=dim)
        hidden_nodes = [m for m in range(n_nodes) if m not in set(observed_nodes)]
        print(f"Partial observation: {len(observed_nodes)}/{n_nodes} nodes observed | hidden nodes {hidden_nodes}")

    # ── Mode B: reconstruct hidden-node ICs from the observed history ─────────────
    # use_encoder -> build_model returns a LearnedICModelWrapper (dynamics + encoder, trained
    # jointly), exactly as in the chain. hidden_indices = the state components NOT
    # observed. The prior (make_lattice_displacement_prior) seeds each hidden
    # node's position as its REST position plus the mean displacement of its
    # observed lattice neighbours (the lattice generalisation of the chain's
    # position interpolation; correct at corners/edges/surfaces) and its momentum
    # by zero; the encoder learns the correction. See src/training.py:
    # seed_initial_conditions (shared with the eval notebook).
    use_encoder     = bool(cfg.training.get("use_encoder", False))
    history_steps   = None
    hidden_indices  = None
    hidden_prior_fn = None
    if use_encoder and observed_nodes is not None and len(observed_nodes) == n_nodes:
        # "surface" (or a full list) on a lattice with no interior, e.g. 2x3 or
        # 2x2x2: every node is observed, so there is nothing to reconstruct. Run
        # mode A (bare HNN, true full IC) instead of training an encoder with an
        # empty hidden set.
        print("All nodes observed (no interior): use_encoder has no effect, running mode A.")
        use_encoder = False
    if use_encoder:
        if observed_indices is None:
            raise ValueError(
                "use_encoder=True needs observed_masses set (there must be hidden "
                "nodes to reconstruct); got observed_masses='None' (fully observed)."
            )
        enc_type = str(cfg.training.get("encoder_type", "mlp")).lower()
        if enc_type not in ("graph", "graph_lattice", "mlp"):
            raise ValueError(
                f"training.encoder_type='{enc_type}' is not a spring-system encoder; the "
                "lattice uses 'graph' (size-agnostic, absolute [q, p] on the nodes), "
                "'graph_lattice' (size-agnostic, p on the nodes and relative positions on "
                "the edges, as in the HNN) or 'mlp' (fixed size). 'graph_pendulum' is for "
                "the pendulum only."
            )
        if enc_type == "graph_lattice" and not bool(cfg.training.get("use_ic_prior", True)):
            raise ValueError(
                "encoder_type='graph_lattice' is translation-invariant, so it can only "
                "output a CORRECTION to a hidden-IC prior that carries the absolute "
                "position; set training.use_ic_prior=true (or use encoder_type='graph')."
            )
        state_dim       = 2 * n_nodes * dim
        hidden_mask     = jnp.ones((state_dim,), dtype=bool).at[observed_indices].set(False)
        hidden_indices  = jnp.where(hidden_mask)[0]
        history_steps   = int(cfg.training.get("history_steps", 5))
        hidden_prior_fn = make_lattice_displacement_prior(cfg, geom, hidden_indices, observed_nodes)
        print(f"Mode B: encoder_type={enc_type}, K={history_steps}, "
              f"observed_state={int(observed_indices.shape[0])}, "
              f"hidden_state={int(hidden_indices.shape[0])}, "
              f"prior={'lattice displacement interpolation' if hidden_prior_fn is not None else 'none'}")

    key, subkey = jax.random.split(key)
    if model_key is not None:                       # +model_seed: init from its own key
        model_key, subkey = jax.random.split(model_key)
    if not use_encoder and bool(cfg.training.get("use_encoder", False)):
        # Mode-A fallback above: build_model reads cfg.training.use_encoder, so hand
        # it a copy with the flag off (the saved .hydra/config.yaml keeps the
        # original; the notebook's build_model will do the same fallback through
        # the empty hidden set only if it is told to -- see the note in the
        # fallback print above).
        cfg_model = OmegaConf.merge(cfg, {"training": {"use_encoder": False}})
    else:
        cfg_model = cfg
    q_scale, p_scale = _encoder_input_scales(cfg_model, [train_data], [systemparams])
    nhgnn_model = build_model(cfg_model, subkey, observed_indices, hidden_indices, p_scale=p_scale, q_scale=q_scale)
    nhgnn_params, nhgnn_static = eqx.partition(nhgnn_model, eqx.is_array)

    # Learning-rate schedule (plain dict for create_optimizer); None -> constant LR
    lr_schedule = cfg.training.get("lr_schedule", None)
    if lr_schedule is not None:
        lr_schedule = OmegaConf.to_container(lr_schedule, resolve=True)

    # Rollout-horizon curriculum fractions ([1.0] -> single full-horizon stage)
    curriculum_fractions = list(cfg.training.get("curriculum_fractions", [1.0]))

    # Hamiltonian models -> symplectic gradient of H; direct-field baselines
    # (graph_ode_transferable, gcde) -> the model's own output (src.utils lookup).
    nhgnn_vector_field = vector_field_for_model(cfg.model.name)

    r_rtol = float(cfg.training.get("rtol", 1e-3))
    r_atol = float(cfg.training.get("atol", 1e-5))
    r_max  = int(cfg.training.get("max_steps", 4096))
    r_solver = str(cfg.training.get("integrator", "tsit5"))

    # Persist after every curriculum stage so a crash in a later stage (e.g. the
    # solver hitting max_steps at the full horizon) still leaves the last good
    # model on disk instead of losing the whole run.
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
            epochs=epochs_setting(cfg),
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
            reset_optimizer_per_stage=bool(cfg.training.get("reset_optimizer_per_stage", False)),
            loss_normalization=str(cfg.training.get("loss_normalization", "none")),
        )
    except Exception as e:
        # A stage crashed. Any COMPLETED stage was already checkpointed by
        # save_checkpoint, so the last good model is on disk in ckpt_dir.
        print(f"[ERROR] training crashed ({type(e).__name__}: {e}).")
        print(f"[ERROR] last completed-stage checkpoint (if any) is in {ckpt_dir}.")
        raise

    print("Training complete. Final validation loss:", losses["val"][-1])

    # Final save. Redundant with the last per-stage checkpoint on a successful run,
    # but kept so the success path is explicit.
    trained_model = eqx.combine(model_params, model_static)
    save_model(
        model_name=cfg.model.name,
        ckpt_dir=ckpt_dir,
        model=trained_model,
        aux={"losses": losses},
    )
    print(f"Model saved to {ckpt_dir}")

    save_losses(
        losses=losses,
        dir_name=ckpt_dir,
        model_name=cfg.model.name
    )

    return


if __name__ == "__main__":
    main()
