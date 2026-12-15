"""
Evaluation and figure helpers for the lattice paper figures (2D and 3D).

Used by paper_figures_2d.ipynb / paper_figures_3d.ipynb. One trained run is
evaluated on any number of test geometries (regular lattices or random graphs,
seen or unseen, with any number of hidden nodes) and the per-trajectory results
are cached, so the figures and tables are assembled from one results set rather
than from notebook runs by hand.

Pipeline
    load_run(run_dir)                       -> RunHandle (config, model, mode)
    evaluate(run, geometry, hide_max, ...)      -> dict of per-trajectory arrays for one geometry
    evaluate_many(runs, geometries, ...)         -> list of result dicts (pooled over seeds), cached
    summarize(res, stat, band)              -> scalar + band per metric
Figures / tables
    plot_gallery, plot_error_over_time, transfer_table, plot_size_transfer,
    plot_hidden_degradation, reconstruction_check

Error metric everywhere: per-column-normalised rollout error, MSE of a column
divided by that column's variance in the TRUE test trajectories (1 = predicting
the mean), averaged over the observed (or hidden) columns of a trajectory.
Statistics over test trajectories: median with a percentile band by default
(``stat="median", band=(10, 90)``) or ``stat="mean"`` with +- std.
"""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.io import load_model
from src.utils import make_true_integrator, build_model, vector_field_for_model, is_hamiltonian_model
from src.training import seed_initial_conditions, mass_indices_to_state_indices
from src.integration import integrate_vector_field
from src.sampling import sample_masses
from experiments.mass_spring_lattice.sample_ic import sample_initial_conditions_lattice
from experiments.mass_spring_lattice.geometry import geometry_from_cfg, surface_nodes
from experiments.mass_spring_lattice.priors import make_lattice_displacement_prior
from experiments.mass_spring_lattice.train import _observed_nodes, _node_masses, build_lattice_system_params
from experiments.mass_spring_lattice.vector_fields import true_vector_field, true_hamiltonian



# Paper colour palette (dark blue -> light blue, then yellow -> red), {"name": HEX}.
COLOR_PALETTE = {
    "tech_blue":            "#2160B3",
    "sapphire_sky":         "#2F71BD",
    "steel_blue":           "#3D82C6",
    "blue_bell_dark":       "#4B93D0",  
    "blue_bell_light":      "#58A4D9",
    "fresh_sky":            "#66B5E3",
    "baby_blue":            "#74C6EC",
    "sky_blue_light":       "#82D7F6",
    "frosted_blue":         "#8FE7FF",
    "light_gold":           "#FFEC97",
    "jasmine":              "#F8D88A",
    "apricot_cream":        "#F0C37C",
    "light_caramel":        "#E9AF6F",
    "toasted_almond_light": "#E19A61",
    "toasted_almond_dark":  "#DA8654",
    "burnt_peach":          "#D27146",
    "spicy_paprika":        "#CA5D38",
    "red_ochre":            "#C2482A",
}

# Colours by role (nodes, springs) and by RUN LABEL: the keys of RUNS in the paper notebooks
# must match these to get their colour (anything else falls back to FALLBACK_COLOR).
COLORS = {"obs":      COLOR_PALETTE["blue_bell_dark"],
          "obs_opaque": "#4B93D0CC",
          "hid":      COLOR_PALETTE["toasted_almond_light"],
          "hid_opaque": "#E19A61CC",
          "obs_edge": COLOR_PALETTE["tech_blue"],          # node outlines: darker shades of the fills
          "hid_edge": COLOR_PALETTE["spicy_paprika"],
          "true": "0.15", "spring": "0.75",
          # run labels
          "GNHODE (true ICs)":       COLOR_PALETTE["tech_blue"],
          "GNHODE (learned ICs)":    COLOR_PALETTE["blue_bell_light"],
          "GNODE (true ICs)":    COLOR_PALETTE["frosted_blue"],
          "GNODE (learned ICs)": COLOR_PALETTE["jasmine"],
          "GCDE (true ICs)":         COLOR_PALETTE["toasted_almond_light"],
          "GCDE (learned ICs)":      COLOR_PALETTE["red_ochre"]}
FALLBACK_COLOR = "0.5"
NODE_EDGE_LW = 1.2   # outline width of the node markers (points)


def label_color(label):
    """Plot colour of a run label: COLORS[label], or FALLBACK_COLOR for a label not in COLORS."""
    return COLORS.get(label, FALLBACK_COLOR)


def label_ls(res):
    """Line style of a result: solid for Hamiltonian models (GNHODE), dashed for the direct-field baselines."""
    return "-" if res.get("hamiltonian", True) else "--"


def pick(evaluations, name, label):
    """The single evaluation with this test-geometry name and run label, or None if absent."""
    matches = [r for r in evaluations if r["name"] == name and r["label"] == label]
    assert len(matches) <= 1, f"{len(matches)} evaluations for {name!r} / {label!r}"
    return matches[0] if matches else None


# ── Runs ───────────────────────────────────────────────────────────────────────

@dataclass
class RunHandle:
    run_dir: Path
    cfg: object
    cfg_model: object
    model: object             # trained model (LearnedICModelWrapper in mode B, bare dynamics model in mode A);
                              # the part that is integrated: getattr(model, "dynamics", model)
    vector_field: object
    trained_with_encoder: bool
    history_steps: int
    dt_train: float
    T_train_steps: int
    t_train: float
    label: str = ""


def completed_seeds(method_dir, n_seeds=10, verbose=True):
    """
    The run directories seed_0 .. seed_{n_seeds-1} under `method_dir` (a final_models/<method>
    folder) whose training FINISHED, in seed order. A seed is skipped if its directory or losses
    file is missing, or if the losses file holds fewer epochs than the configured stages (a run
    that crashed in a later stage still has the last completed stage's checkpoint on disk, so
    the directory alone is no proof of completion). Skipped seeds are printed with the reason,
    so a crashed seed can be left out of RUNS deliberately and reported in the paper.
    """
    method_dir = Path(method_dir)
    kept, skipped = [], []
    for k in range(int(n_seeds)):
        d = method_dir / f"seed_{k}"
        losses = sorted(d.glob("*_losses.npz")) if d.is_dir() else []
        if not d.is_dir():
            skipped.append((k, "no directory")); continue
        if not losses:
            skipped.append((k, "no losses file (no completed stage)")); continue
        L = np.load(losses[0], allow_pickle=True)
        n_done, n_cfg = len(L["train"]), int(np.sum(L["stage_epochs"])) if "stage_epochs" in L.files else None
        if n_cfg is not None and n_done < n_cfg:
            skipped.append((k, f"crashed: {n_done}/{n_cfg} epochs")); continue
        kept.append(d)
    if verbose and skipped:
        print(f"{method_dir.name}: {len(kept)}/{n_seeds} seeds complete; skipped " +
              ", ".join(f"seed_{k} ({why})" for k, why in skipped))
    return kept


def _precision_tag():
    """'_x64' when JAX runs in double precision (jax_enable_x64 on), else ''. Appended to the
    cache file names, so single- and double-precision evaluations are cached side by side."""
    return "_x64" if jax.config.jax_enable_x64 else ""


_CHECKPOINT_DTYPES = {"float64": jnp.float32, "int64": jnp.int32, "uint64": jnp.uint32, "complex128": jnp.complex64}


def _checkpoint_skeleton(model_like):
    """
    The skeleton handed to load_model, with its arrays in the dtypes the checkpoints were SAVED
    in. Training runs in single precision, so the files hold float32 / int32 arrays; with
    jax_enable_x64 on, build_model creates float64 / int64 ones and equinox refuses to load
    ("changed dtype"). Casting the skeleton down first makes the load work. The loaded weights
    stay float32 (their trained values, unchanged); every computation with a float64 state is
    promoted to float64. Without x64 this does nothing. (Same helper as in the pendulum module.)
    """
    def cast(x):
        if isinstance(x, jax.Array) and str(x.dtype) in _CHECKPOINT_DTYPES:
            return x.astype(_CHECKPOINT_DTYPES[str(x.dtype)])
        return x
    return jax.tree_util.tree_map(cast, model_like)


def load_run(run_dir, label=""):
    """Load a lattice run (config + checkpoint) with the same rules as the notebooks."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    model_name = cfg.model.name
    train_geom = geometry_from_cfg(cfg.data)
    train_obs  = _observed_nodes(cfg, train_geom)
    trained_with_encoder = bool(cfg.training.get("use_encoder", False)) and not (
        train_obs is not None and len(train_obs) == train_geom.n_nodes)
    cfg_model = OmegaConf.merge(cfg, {"training": {"use_encoder": trained_with_encoder}})
    skeleton = build_model(cfg_model, jax.random.PRNGKey(0))
    model = load_model(model_name=model_name, ckpt_dir=run_dir, model_like=_checkpoint_skeleton(skeleton))
    vf = vector_field_for_model(model_name)     # Hamiltonian field, or the direct field for the baselines
    dt_train = float(cfg.data.trajectory_length) / (int(cfg.data.trajectory_steps) - 1)
    T_train_steps = (int(cfg.data.window_steps) if bool(cfg.data.get("window_sampling", False))
                     else int(cfg.data.trajectory_steps))
    return RunHandle(run_dir, cfg, cfg_model, model, vf, trained_with_encoder,
                     int(cfg.training.get("history_steps", 5)), dt_train, T_train_steps,
                     dt_train * (T_train_steps - 1), label)


def geometry_tag(geometry):
    """Short name (tag) of a geometry block, e.g. "3x3" or "pd9s10" (same convention as the training buckets)."""
    return geometry_from_cfg(None, OmegaConf.create(dict(geometry))).tag if geometry is not None else "trained"


# ── Evaluation of one run on one geometry ──────────────────────────────────────

def evaluate(run, geometry=None, hide_max="trained", n_samples=50, t_end=5.0, n_steps=501, seed=42,
             max_steps=2 ** 17, example_idx=0):
    """
    Roll the trained model out on a test geometry and return per-trajectory arrays.

    geometry:      geometry block (dict) or None = the run's trained geometry.
    hide_max:  "trained" = the run's cfg.data.hide_max; an int; or None = whole interior.
    Returns a dict with (N = n_samples, T = n_steps):
      ts (T,), t_train, n_nodes, tag, kind ("regular"/"random"), hidden_nodes, use_encoder,
      err_obs (N,T), err_hid (N,T) or None, err_full (N,T): per-time normalised errors
      energy_rel (N,T): |H_true(pred_t) - H_true(pred_0)| / |H_true(pred_0)|  (drift from own initial energy)
      energy_err (N,T): |H_true(pred_t) - H_true(true_t)| / |H_true(true_t)|  (deviation from the true energy)
      H_pred, H_true (N,T): the true Hamiltonian along the predicted / true trajectories
      obs_train, obs_full, hid_train, hid_full (N,): errors averaged over the trained horizon / full rollout
      valid_time (N,): first t with err_full > 1 (t_end if never)
      hidden_ic_true, hidden_ic_model, hidden_ic_prior (N, n_hidden_cols): hidden IC reconstruction (mode B)
      example_ys_true, example_ys_pred (T, D): the full true / predicted trajectory of test
          sample `example_idx`, plus rest_positions (n, dim) and connectivity (E, 2), for
          snapshot plots. Mode A and mode B evaluated with the same seed and n_samples draw
          the same initial conditions, so the same index shows the same trajectory in both.
    """
    cfg = run.cfg
    graph = geometry_from_cfg(cfg.data, OmegaConf.create(dict(geometry)) if geometry is not None else None)
    n_nodes, dim = graph.n_nodes, graph.dim
    if hide_max == "trained":
        cfg_test = cfg
    else:
        cfg_test = OmegaConf.merge(cfg, {"data": {"hide_max": hide_max}})
    observed_nodes = _observed_nodes(cfg_test, graph)
    hidden_nodes = [] if observed_nodes is None else [m for m in range(n_nodes) if m not in set(observed_nodes)]
    if observed_nodes is None or not hidden_nodes:
        obs_idx = hid_idx = None
    else:
        obs_idx = jnp.asarray(mass_indices_to_state_indices(observed_nodes, n_nodes=n_nodes, dim=dim))
        hid_idx = jnp.asarray(np.setdiff1d(np.arange(2 * n_nodes * dim), np.asarray(obs_idx)))
    use_encoder = run.trained_with_encoder and hid_idx is not None

    vary_masses = bool(cfg.data.get("vary_masses", False))
    params = build_lattice_system_params(cfg, graph, masses=jnp.ones(n_nodes) if vary_masses else _node_masses(cfg, n_nodes))
    key = jax.random.PRNGKey(seed)
    key, k_ic, k_mass = jax.random.split(key, 3)
    y0s = sample_initial_conditions_lattice(k_ic, cfg.data, graph.rest_positions, N_ic=n_samples)
    masses = (sample_masses(k_mass, n_nodes, n_samples, cfg.data) if vary_masses
              else jnp.tile(params.masses[None, :], (n_samples, 1)))
    psp = {"masses": masses}

    ts = jnp.linspace(0.0, t_end, n_steps)
    cfg_tight = OmegaConf.merge(cfg, {"data": {"data_max_steps": int(max_steps)}})
    ys_true = make_true_integrator(cfg_tight, ts, true_vector_field)(model=None, params=params, y0s=y0s, per_sample_params=psp)
    integrate_model = integrate_vector_field(ts=ts, vector_field=run.vector_field, rtol=1e-5, atol=1e-7, max_steps=int(max_steps))

    hidden_ic_true = hidden_ic_model = hidden_ic_prior = None
    prior_fn = None
    if use_encoder:
        prior_fn = make_lattice_displacement_prior(cfg, graph, hid_idx, observed_nodes)
        ts_hist = jnp.arange(run.history_steps) * run.dt_train
        ys_hist = make_true_integrator(cfg_tight, ts_hist, true_vector_field)(model=None, params=params, y0s=y0s, per_sample_params=psp)
        y0_model = seed_initial_conditions(run.model, ys_hist, obs_idx, hidden_indices=hid_idx,
                                           history_steps=run.history_steps, hidden_prior_fn=prior_fn,
                                           system_params=params)
        hidden_ic_true  = np.asarray(ys_true[:, 0, hid_idx])
        hidden_ic_model = np.asarray(y0_model[:, hid_idx])
        hidden_ic_prior = (np.asarray(jax.vmap(prior_fn)(ys_true[:, 0])) if prior_fn is not None else np.zeros_like(hidden_ic_true))
    else:
        y0_model = y0s
    dynamics_model = getattr(run.model, "dynamics", run.model)   # LearnedICModelWrapper -> its .dynamics; bare model -> itself
    ys_pred = integrate_model(model=dynamics_model, params=params, y0s=y0_model, per_sample_params=psp)
    ys_pred_true_ic = integrate_model(model=dynamics_model, params=params, y0s=y0s, per_sample_params=psp) if use_encoder else None

    # Per-column normalised squared error (variance of the TRUE test trajectories)
    ytrue, ypred = np.asarray(ys_true), np.asarray(ys_pred)
    var = ytrue.reshape(-1, ytrue.shape[-1]).var(0) + 1e-12
    error = (ypred - ytrue) ** 2 / var                                              # (N, T, D)
    all_cols = np.arange(ytrue.shape[-1])
    o_cols = all_cols if obs_idx is None else np.asarray(obs_idx)
    err_obs  = error[..., o_cols].mean(-1)
    err_hid  = error[..., np.asarray(hid_idx)].mean(-1) if hid_idx is not None else None
    err_full = error.mean(-1)

    # True energy along the model rollout, relative drift
    split = n_nodes * dim
    def H(y, m):
        p = eqx.tree_at(lambda sp: sp.masses, params, m)
        return true_hamiltonian(y[:split].reshape(n_nodes, dim), y[split:].reshape(n_nodes, dim), p)
    H_along = jax.jit(jax.vmap(lambda ys_n, m_n: jax.vmap(lambda y: H(y, m_n))(ys_n)))
    H_pred, H_true = np.asarray(H_along(ys_pred, masses)), np.asarray(H_along(ys_true, masses))
    energy_rel = np.abs(H_pred - H_pred[:, :1]) / (np.abs(H_pred[:, :1]) + 1e-12)   # drift from own initial energy
    energy_err = np.abs(H_pred - H_true) / (np.abs(H_true) + 1e-12)              # deviation from the TRUE energy

    T_tr = min(run.T_train_steps, n_steps) if abs(float(ts[1]) - run.dt_train) < 1e-9 else int(round(run.t_train / float(ts[1]))) + 1
    ts_np = np.asarray(ts)
    hit = [np.flatnonzero(e > 1.0) for e in err_full]
    valid_time = np.array([ts_np[h[0]] if h.size else t_end for h in hit])
    return {
        "ts": ts_np, 
        "t_train": run.t_train, 
        "n_nodes": n_nodes, 
        "dim": dim, 
        "tag": graph.tag,
        "kind": "regular" if graph.shape is not None else "random", 
        "hidden_nodes": hidden_nodes,
        "use_encoder": bool(use_encoder), 
        "label": run.label,
        "err_obs": err_obs, 
        "err_hid": err_hid, 
        "err_full": err_full, 
        "energy_rel": energy_rel, 
        "energy_err": energy_err, 
        "H_pred": H_pred, 
        "H_true": H_true,
        "obs_train": err_obs[:, :T_tr].mean(1), 
        "obs_full": err_obs.mean(1),
        "hid_train": err_hid[:, :T_tr].mean(1) if err_hid is not None else None,
        "hid_full":  err_hid.mean(1) if err_hid is not None else None,
        "energy_end": energy_rel[:, -1], 
        "valid_time": valid_time,
        "hidden_ic_true": hidden_ic_true, 
        "hidden_ic_model": hidden_ic_model, 
        "hidden_ic_prior": hidden_ic_prior,
        "example_ys_true": ytrue[example_idx], 
        "example_ys_pred": ypred[example_idx],
        "rest_positions": np.asarray(graph.rest_positions), 
        "connectivity": np.asarray(graph.connectivity),
    }


def _pool(results):
    """Concatenate per-trajectory arrays of several result dicts (same geometry, different runs/seeds)."""
    if len(results) == 1:
        return results[0]
    out = dict(results[0])
    for k in ("err_obs", "err_hid", "err_full", "energy_rel", "energy_err", "H_pred", "H_true", "obs_train", "obs_full",
              "hid_train", "hid_full", "energy_end", "valid_time", "hidden_ic_true", "hidden_ic_model", "hidden_ic_prior"):
        vals = [r[k] for r in results]
        out[k] = None if any(v is None for v in vals) else np.concatenate(vals, axis=0)
    out["n_runs"] = len(results)
    return out


def median_sample(res, metric="err_full", at="end"):
    """
    Index of the test sample whose error is the median for this result -- the "typical"
    trajectory to show in snapshots. metric: a per-trajectory key ("obs_train", "hid_train",
    "valid_time", ...) or an (N, T) key ("err_full", "err_obs", "err_hid") taken at the last
    step (at="end") or averaged over the training horizon (at="train"). For a result pooled
    over several runs the index refers to the concatenated samples; the snapshot is stored for
    the FIRST run only, so pass a single-run result (or restrict to the first n_samples).
    """
    v = np.asarray(res[metric])
    if v.ndim == 2:
        T_tr = int(round(res["t_train"] / float(res["ts"][1]))) + 1
        v = v[:, -1] if at == "end" else v[:, :T_tr].mean(1)
    order = np.argsort(v)
    return int(order[len(order) // 2])


def pool_geometries(evaluations, labels=None, names=None):
    """
    {label: pooled result} with the per-trajectory arrays of ALL evaluation geometries (or the
    ones in `names`) concatenated, so the rollout-error / energy panels show the median and band
    over every test trajectory of every geometry (each geometry weighted by its n_samples).
    Only trajectory-level keys are meaningful afterwards (err_*, energy_*, H_*, obs_*, hid_*,
    valid_time); n_nodes / tag / hidden_nodes / example_* are those of the first geometry.
    Note: the absolute energy drift is extensive (grows with graph size) -- prefer the relative
    quantities when pooling across sizes.
    """
    if labels is None:
        labels = list(dict.fromkeys(r["label"] for r in evaluations))
    out = {}
    for lab in labels:
        rs = [r for r in evaluations if r["label"] == lab and (names is None or r["name"] in names)]
        if rs:
            pooled = dict(rs[0])
            for k in ("err_obs", "err_hid", "err_full", "energy_rel", "energy_err", "H_pred", "H_true",
                      "obs_train", "obs_full", "hid_train", "hid_full", "energy_end", "valid_time", "hidden_ic_true", "hidden_ic_model", "hidden_ic_prior"):
                vals = [r.get(k) for r in rs]
                # pool only what is defined everywhere and has the same per-trajectory shape (the hidden-IC
                # arrays have one column per hidden coordinate and so differ between geometries -> dropped)
                if any(v is None for v in vals) or len({np.asarray(v).shape[1:] for v in vals}) != 1:
                    pooled[k] = None
                else:
                    pooled[k] = np.concatenate([np.asarray(v) for v in vals], axis=0)
            pooled["name"] = "all geometries" if names is None else " + ".join(names)
            pooled["n_geometries"] = len(rs)
            out[lab] = pooled
    return out


def _run_id(run_dir):
    """Cache-key name of a run: its path below the experiment's outputs/ folder with '/' -> '_'
    (final_models/nhgode_true_ic/seed_0 stays distinct from .../nhgode_learned_ic/seed_0)."""
    parts = Path(run_dir).resolve().parts
    if "outputs" in parts:
        parts = parts[parts.index("outputs") + 1:]
    else:
        parts = parts[-2:]
    return "_".join(parts)


def _geometry_hash(geometry):
    """Short content hash of a geometry block (None = the trained geometry -> "trained")."""
    import hashlib
    if geometry is None:
        return "trained"
    blob = json.dumps(OmegaConf.to_container(OmegaConf.create(dict(geometry)), resolve=True), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]


def _expected_graph_and_split(run, geometry, hide_max):
    """The graph and hidden-node list `evaluate` would use for this run / geometry / hide_max."""
    cfg = run.cfg
    graph = geometry_from_cfg(cfg.data, OmegaConf.create(dict(geometry)) if geometry is not None else None)
    cfg_test = cfg if hide_max == "trained" else OmegaConf.merge(cfg, {"data": {"hide_max": hide_max}})
    obs = _observed_nodes(cfg_test, graph)
    hidden = [] if obs is None else [m for m in range(graph.n_nodes) if m not in set(obs)]
    return graph, hidden


def _cache_is_stale(f, run, geometry, hide_max):
    """Reason the cached .npz cannot be used for this evaluation, or None if it matches."""
    d = np.load(f, allow_pickle=True)
    if any(k not in d.files for k in ("example_ys_true", "rest_positions", "energy_err", "H_pred")):
        return "predates the example-trajectory / geometry / energy keys"
    graph, hidden = _expected_graph_and_split(run, geometry, hide_max)
    rest, E = np.asarray(graph.rest_positions), np.asarray(graph.connectivity)
    if d["rest_positions"].shape != rest.shape or not np.allclose(d["rest_positions"], rest):
        return "was evaluated on a different graph (rest positions differ)"
    if d["connectivity"].shape != E.shape or not np.array_equal(d["connectivity"], E):
        return "was evaluated on a different graph (edges differ)"
    if list(int(i) for i in d["hidden_nodes"]) != list(hidden):
        return "was evaluated with a different hidden-node set"
    return None


def evaluate_many(runs, geometries, hide_max="trained", cache_dir=None, **kw):
    """
    runs:  {label: [run_dir, ...]} e.g. {"True ICs": [dirA_seed1, dirA_seed2], "Learned ICs": [...]};
           the labels are free text; give them an entry in COLORS to control their colour
    geometries: [(name, geometry), ...]: name is free text used in the tables, geometry the
           block as written in the yaml (type regular / poisson_delaunay ...) or None = the
           geometry the run was trained on
    Returns `evaluations`: a list of result dicts, one per (model label, test geometry), each
    holding that model's per-trajectory errors and hidden-IC reconstruction on that geometry,
    with trajectories pooled over the label's runs (seeds). Results are cached in cache_dir as .npz,
    keyed by (run_dir, geometry tag + content hash, hide_max, n_samples, t_end, and "_x64" in double
    precision, where the random test draws differ from the single-precision ones); on load the cached
    graph and hidden-node set are checked against what the current config would build, and a
    mismatching file (e.g. from an earlier box size or hide_seed) is re-evaluated.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    evaluations = []
    for label, run_dirs in runs.items():
        handles = [load_run(d, label) for d in run_dirs]
        for name, geometry in geometries:
            per_run = []
            for h in handles:
                tag = geometry_tag(geometry)
                ex = int(kw.get("example_idx", 0))
                key = (f"{_run_id(h.run_dir)}__{tag}-{_geometry_hash(geometry)}__hide{hide_max}"
                       f"__N{kw.get('n_samples', 50)}_T{kw.get('t_end', 5.0)}{'' if ex == 0 else f'_ex{ex}'}{_precision_tag()}.npz")
                f = cache_dir / key if cache_dir is not None else None
                if f is not None and f.exists():
                    why = _cache_is_stale(f, h, geometry, hide_max)
                    if why is not None:
                        print(f"cache {f.name} {why}; re-evaluating")
                        f.unlink()
                if f is not None and f.exists():
                    d = np.load(f, allow_pickle=True)
                    res = {k: (None if d[k].dtype == object and d[k].ndim == 0 and d[k].item() is None else d[k]) for k in d.files}
                    for k in ("hidden_nodes",):
                        res[k] = list(res[k])
                    res["use_encoder"] = bool(res["use_encoder"]); res["tag"] = str(res["tag"]); res["kind"] = str(res["kind"])
                    res["n_nodes"] = int(res["n_nodes"]); res["dim"] = int(res["dim"]); res["t_train"] = float(res["t_train"])
                    res["label"] = label
                else:
                    res = evaluate(h, geometry, hide_max=hide_max, **kw)
                    if f is not None:
                        np.savez(f, **{k: (np.array(None, dtype=object) if v is None else v) for k, v in res.items()})
                per_run.append(res)
            r = _pool(per_run)
            r["name"] = name
            r["label"] = label
            r["model_name"] = str(handles[0].cfg.model.name)
            r["hamiltonian"] = bool(is_hamiltonian_model(r["model_name"]))
            evaluations.append(r)
            print(f"[{label}] {name:28s} tag={r['tag']:8s} n={r['n_nodes']:3d} hidden={r['hidden_nodes']} "
                  f"obs@train {np.median(r['obs_train']):.2e}" + (f" | hid@train {np.median(r['hid_train']):.2e}" if r['hid_train'] is not None else ""))
    return evaluations


# ── Statistics ─────────────────────────────────────────────────────────────────

def summarize(x, stat="median", band=(10, 90)):
    """(centre, low, high) of a 1D array: median with percentile band, or mean +- std."""
    x = np.asarray(x)
    if stat == "mean":
        mean, std = x.mean(), x.std()
        return mean, mean - std, mean + std
    return np.median(x), np.percentile(x, band[0]), np.percentile(x, band[1])


def summarize_t(x, stat="median", band=(10, 90)):
    """Same over axis 0 of an (N, T) array -> three (T,) arrays."""
    x = np.asarray(x)
    if stat == "mean":
        mean, std = x.mean(0), x.std(0)
        return mean, mean - std, mean + std
    return np.median(x, 0), np.percentile(x, band[0], axis=0), np.percentile(x, band[1], axis=0)


def reconstruction_check(res):
    """
    Hidden-IC identifiability check for one mode-B result: per hidden coordinate the
    correlation of the encoder's estimate with the truth and the affine fit
    estimate = a * true + b (a = 1, b = 0 -> no gauge offset). Returns dict with
    per-column arrays and q/p means; prints a summary.
    """
    if res.get("hidden_ic_true") is None:
        print(f"{res.get('label', '')}: no hidden-IC reconstruction (model does not use the encoder)"); return None
    ht, hm, hp = res["hidden_ic_true"], res["hidden_ic_model"], res["hidden_ic_prior"]
    n_hq = len(res["hidden_nodes"]) * res["dim"]
    corr, a, b, corr_p = [], [], [], []
    for j in range(ht.shape[1]):
        if np.std(hm[:, j]) > 1e-12 and np.std(ht[:, j]) > 1e-12:
            c = np.corrcoef(hm[:, j], ht[:, j])[0, 1]; aa, bb = np.polyfit(ht[:, j], hm[:, j], 1)
        else:
            c, aa, bb = np.nan, np.nan, np.nan
        corr.append(c); a.append(aa); b.append(bb)
        corr_p.append(np.corrcoef(hp[:, j], ht[:, j])[0, 1] if np.std(hp[:, j]) > 1e-12 else np.nan)
    corr, a, b, corr_p = map(np.array, (corr, a, b, corr_p))
    out = {"corr": corr, "slope": a, "intercept": b, "corr_prior": corr_p,
           "corr_q": np.nanmean(corr[:n_hq]), "corr_p": np.nanmean(corr[n_hq:]),
           "slope_q": np.nanmean(a[:n_hq]), "intercept_q": np.nanmean(np.abs(b[:n_hq])),
           "slope_p": np.nanmean(a[n_hq:]), "intercept_p": np.nanmean(np.abs(b[n_hq:]))}
    print(f"{res.get('name', res['tag'])}: hidden q  corr {out['corr_q']:.3f} (prior {np.nanmean(corr_p[:n_hq]):.3f}) "
          f"slope {out['slope_q']:.3f} |intercept| {out['intercept_q']:.3e} (true std {ht[:, :n_hq].std(0).mean():.3e})")
    print(f"{' ' * len(res.get('name', res['tag']))}  hidden p  corr {out['corr_p']:.3f} (prior {np.nanmean(corr_p[n_hq:]):.3f}) "
          f"slope {out['slope_p']:.3f} |intercept| {out['intercept_p']:.3e} (true std {ht[:, n_hq:].std(0).mean():.3e})")
    return out


# ── Figures ────────────────────────────────────────────────────────────────────

def _marker_area_for_radius(ax, radius, dim):
    """
    Scatter marker area (points^2) that makes a marker `radius` wide in DATA units on `ax`,
    using the axis' current size and limits (call after the limits are set). With a fixed
    physical radius the markers shrink on larger (zoomed-out) graphs, so the node density
    reads the same in every panel.
    """
    fig = ax.figure
    if dim == 2:
        bbox = ax.get_window_extent()                       # pixels
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        px_per_unit = min(bbox.width / abs(x1 - x0), bbox.height / abs(y1 - y0))
    else:
        bbox = ax.get_window_extent()
        x0, x1 = ax.get_xlim3d()
        px_per_unit = 0.55 * bbox.width / abs(x1 - x0)     # mplot3d projection: box spans ~55 % of the axes width
    pt_per_unit = px_per_unit * 72.0 / fig.dpi
    return float((2.0 * radius * pt_per_unit) ** 2)


def add_node_legend(fig, kinds=("true", "obs", "hid"), fontsize=11, markersize=9, y=-0.02, ncol=None, handlelength=1.2, labels=None):
    """
    One horizontal legend row centred below a figure explaining the node markers, with the
    styles _draw_geometry / _draw_state use: "true" = hollow grey circle (true position),
    "obs" = filled blue node (observed / predicted observed), "hid" = filled orange node
    (hidden / predicted hidden). `kinds` picks the entries and their order; the labels are
    "true position", "observed node", "hidden node" for the gallery (no "true" there) and
    "true position", "predicted (observed node)", "predicted (hidden node)" for snapshots
    (pass labels=... to override). `y` is the legend's anchor in figure coordinates (negative
    = below the figure; use bbox_inches="tight" when saving). Returns the legend.
    """
    from matplotlib.lines import Line2D
    styles = {
        "true": dict(marker="o", markerfacecolor="none", markeredgecolor=COLORS["true"], markeredgewidth=0.9),
        "obs":  dict(marker="o", markerfacecolor=COLORS["obs"], markeredgecolor=COLORS["obs_edge"], markeredgewidth=NODE_EDGE_LW),
        "hid":  dict(marker="o", markerfacecolor=COLORS["hid"], markeredgecolor=COLORS["hid_edge"], markeredgewidth=NODE_EDGE_LW),
    }
    default_labels = {"true": "true", "obs": "predicted (observed)", "hid": "predicted (hidden)"}
    if "true" not in kinds:
        default_labels = {"obs": "observed node", "hid": "hidden node"}
    labels = {**default_labels, **(labels or {})}          # labels={"hid": "unobserved node"} overrides one entry
    handles = [Line2D([], [], ls="none", markersize=markersize, label=labels[k], **styles[k]) for k in kinds]
    return fig.legend(handles=handles, loc="lower center", ncol=ncol or len(handles), frameon=False, fontsize=fontsize,
                      handlelength=handlelength, bbox_to_anchor=(0.5, y))


def _draw_geometry(ax, graph, hidden, dim, node_size=28, node_radius=None, margin=0.12):
    """
    Draw one geometry at rest. node_radius (data units, e.g. 0.15 = 15 % of a unit rest length)
    gives every node the same PHYSICAL size in all panels; None falls back to node_size (points^2,
    the same size on paper regardless of the graph's extent). Hidden nodes are drawn 1.4x larger.
    """
    rest = np.asarray(graph.rest_positions); E = np.asarray(graph.connectivity)
    hid = np.array([i in set(hidden) for i in range(graph.n_nodes)])
    if dim == 2:
        for i, j in E:
            ax.plot(rest[[i, j], 0], rest[[i, j], 1], color=COLORS["spring"], lw=1.0, zorder=1)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        lo, hi = rest.min(0), rest.max(0)
        pad = margin * (hi - lo).max() + (node_radius or 0.0)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        size = _marker_area_for_radius(ax, node_radius, dim) if node_radius is not None else node_size
        ax.scatter(*rest[~hid].T, c=COLORS["obs_opaque"], edgecolors=COLORS["obs_edge"], linewidths=NODE_EDGE_LW, s=size, zorder=3)
        if hid.any():
            ax.scatter(*rest[hid].T, c=COLORS["hid_opaque"], edgecolors=COLORS["hid_edge"], linewidths=NODE_EDGE_LW, s=size * 1.4, zorder=3)
    else:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        ax.computed_zorder = False
        ax.add_collection3d(Line3DCollection([[rest[i], rest[j]] for i, j in E], colors=COLORS["spring"], linewidths=0.8, alpha=0.8, zorder=1))
        lo, hi = rest.min(), rest.max()
        pad = margin * (hi - lo).max()
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_zlim(lo - pad, hi + pad)
        #ax.set_box_aspect(aspect=None, zoom=0.96)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_zticks([])
        size = _marker_area_for_radius(ax, node_radius, dim) if node_radius is not None else node_size
        ax.scatter(*rest[~hid].T, c=COLORS["obs_opaque"], edgecolors=COLORS["obs_edge"], linewidths=NODE_EDGE_LW, s=size, depthshade=False, zorder=3)
        if hid.any(): 
            ax.scatter(*rest[hid].T, c=COLORS["hid_opaque"], edgecolors=COLORS["hid_edge"], linewidths=NODE_EDGE_LW, s=size * 1.6, depthshade=False, zorder=3)
    for sp in ax.spines.values(): 
        sp.set_visible(False)


def plot_gallery(cfg, train_geometries, eval_geometries, hide_max="trained", panel=2.0, title_fontsize=9, row_labels=True,
                 node_radius=0.15, node_size=40, titles=True, top=0.92, hspace=0.35, wspace=0.12, row_height=1.18, margin=0.12,
                 legend=False, legend_fontsize=11, legend_markersize=9, legend_y=-0.02):
    """
    Figure 1: geometry gallery in two rows -- training geometries on top, test geometries
    below -- with hidden nodes in orange. The number of columns is the longer row; the
    shorter row is left-aligned. `panel` is the panel size in inches. node_radius (data units,
    default 0.15 of a unit rest length) gives nodes the same physical size in every panel, so
    larger graphs get smaller markers and the equal node density is visible; node_radius=None
    uses node_size (points^2) for the same marker size on paper in every panel.
    Layout: `titles` draws the tag / node counts above each panel; without them set e.g.
    top=0.99, hspace=0.08, row_height=1.0 so the graphs fill the space the titles used.
    `margin` is the white space around each graph as a fraction of its extent (_draw_geometry).
    legend=True adds one row below the figure explaining the node colours (add_node_legend:
    observed / hidden node); legend_y is its anchor in figure coordinates (negative = below).
    """
    cfg_test = cfg if hide_max == "trained" else OmegaConf.merge(cfg, {"data": {"hide_max": hide_max}})
    dim = int(cfg.data.dim)
    gallery_rows = [("Train geometries", "0.2", list(train_geometries)), ("Test geometries", COLORS["obs"], list(eval_geometries))]
    gallery_rows = [r for r in gallery_rows if r[2]]
    ncol = max(len(r[2]) for r in gallery_rows)
    fig = plt.figure(figsize=(panel * ncol + (0.9 if row_labels else 0), panel * row_height * len(gallery_rows)))
    # layout first, so the axes sizes used for the physical node radius are final
    fig.subplots_adjust(top=top, bottom=0.03, left=(0.04 if row_labels else 0.01), right=0.99, wspace=wspace, hspace=hspace)
    for ri, (row_name, color, geometries) in enumerate(gallery_rows):
        for ci, geometry in enumerate(geometries):
            graph = geometry_from_cfg(cfg.data, OmegaConf.create(dict(geometry)))
            obs = _observed_nodes(cfg_test, graph)
            hidden = [] if obs is None else [m for m in range(graph.n_nodes) if m not in set(obs)]
            ax = fig.add_subplot(len(gallery_rows), ncol, ri * ncol + ci + 1, projection="3d" if dim == 3 else None)
            _draw_geometry(ax, graph, hidden, dim, node_size=node_size, node_radius=node_radius, margin=margin)
            if titles:
                ax.set_title(f"{graph.tag}\n{graph.n_nodes} nodes, {len(hidden)} hidden", fontsize=title_fontsize, color=color)
        if row_labels:
            y = 1 - (ri + 0.5) / len(gallery_rows)
            fig.text(0.005, y, row_name, rotation=90, ha="left", va="center", fontsize=title_fontsize+4, color=color)
    if len(gallery_rows) == 2:
        fig.add_artist(plt.Line2D([0.03 if row_labels else 0.01, 0.99], [0.5, 0.5], color="0.6", lw=0.8, ls="--", transform=fig.transFigure))
    if legend:
        add_node_legend(fig, kinds=("obs", "hid"), fontsize=legend_fontsize, markersize=legend_markersize, y=legend_y)
    return fig


def plot_error_over_time(results, stat="median", band=(10, 90), ax=None, title=None, show_true_ic=False, ymin=None,
                         horizon_text=True, legend=True, metric="err_full", ylabel="Rollout error", spread="band",
                         fontsize=14):
    """
    Figure 2: normalised error vs time for each result in `results` ({label: result dict}, None
    values skipped). Colours from COLORS[label]; every model's line is solid.
    metric: the (N, T) error array that is drawn: "err_full" (all nodes, default), "err_obs" (observed
    nodes) or "err_hid" (unobserved nodes); results that do not have it (None) are skipped.
    spread: "band" = the `band` percentiles shaded around `stat`; "max" = no band, `stat` as a SOLID line
    for every model and the maximum over the test trajectories at each time as a dotted line of the
    same colour (set by the single worst trajectory, so it grows with the number of trajectories).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    results = {lab: r for lab, r in results.items() if r is not None and r.get(metric) is not None}
    if not results:
        raise ValueError(f"no result has the error array {metric!r} (no hidden nodes, or it could not be pooled)")

    if spread not in ("band", "max"):
        raise ValueError(f"spread must be 'band' or 'max', got {spread!r}")

    def band_plot(x, arr, color, label, ls="-"):
        m, lo, hi = summarize_t(arr, stat, band)
        if spread == "max":
            ax.plot(x, m, color=color, lw=1.8, ls="-", label=label)
            ax.plot(x, np.asarray(arr).max(axis=0), color=color, lw=1.2, ls=":")
        else:
            ax.plot(x, m, color=color, lw=1.8, ls=ls, label=label)
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)

    for lab, r in results.items():
        band_plot(r["ts"], r[metric], label_color(lab), f"{lab}, all nodes", ls="-")

    r = next(iter(results.values()))
    ax.axvline(r["t_train"], color="k", lw=0.9, ls=":", alpha=0.6)
    if horizon_text:
        ax.text(r["t_train"], 0.97, " Training horizon", fontsize=10, va="top", color="0.3",
                transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("time", fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize) #Normalized rollout error
    if ymin is not None: ax.set_ylim(bottom=ymin)
    ax.grid(True, alpha=0.3)
    if legend: ax.legend(fontsize=8, loc="lower right")
    if title: ax.set_title(title, fontsize=11)
    return ax


def _energy_quantity(r, quantity):
    """(N, T) energy curve of a result: "error" = |H(y_pred) - H(y_true)| / |H(y_true)|,
    "drift" = |H(y_pred(t)) - H(y_pred(0))| / |H(y_pred(0))|, "drift_abs" = |H(y_pred(t)) - H(y_pred(0))|."""
    Hp, Ht = r["H_pred"], r["H_true"]
    if quantity == "error":
        return np.abs(Hp - Ht) / (np.abs(Ht) + 1e-12)
    if quantity == "drift":
        return np.abs(Hp - Hp[:, :1]) / (np.abs(Hp[:, :1]) + 1e-12)
    if quantity == "drift_abs":
        return np.abs(Hp - Hp[:, :1])
    raise ValueError(f"unknown energy quantity {quantity!r}")


_ENERGY_LABELS = {
    "error":     ("Rel energy error", r"$|\mathcal{H}(\hat y_t) - \mathcal{H}(y_t)|\,/\,|\mathcal{H}(y_t)|$"),
    "drift":     ("Rel energy drift", r"$|\mathcal{H}(\hat y_t) - \mathcal{H}(\hat y_0)|\,/\,|\mathcal{H}(\hat y_0)|$"),
    "drift_abs": ("Abs energy drift", r"$|\mathcal{H}(\hat y_t) - \mathcal{H}(\hat y_0)|$"),
}


def plot_energy(results, quantity="error", stat="median", band=(10, 90), ax=None, floor=1e-12, legend=True, ymin=1e-6,
                horizon_text=True, spread="band", fontsize=14):
    """
    The TRUE Hamiltonian evaluated along each method's PREDICTED trajectory, vs time (log y):
      quantity="error":     deviation from the true (conserved) energy, |H(y_pred(t)) - H(y_true(t))| / |H(y_true(t))|
                            -- energy error of the (learned) initial state plus any drift of the dynamics;
      quantity="drift":     relative drift from the prediction's OWN initial energy;
      quantity="drift_abs": absolute drift from the prediction's own initial energy, |H(y_pred(t)) - H(y_pred(0))|.
    The drift quantities measure conservation only (a wrong but constant energy scores zero) and
    drop t = 0, where they are exactly 0. results: {label: result dict} as for plot_snapshots
    (None values skipped); centre = `stat` over test trajectories with the `band` shaded; values below
    `floor` are clipped. `ymin` is the lower y-limit (None = automatic): with true ICs the curves start
    around 1e-13, which would push the interesting range into a corner. Returns the axis.
    """
    ylabel, formula = _ENERGY_LABELS[quantity]
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    results = {lab: r for lab, r in results.items() if r is not None}
    i0 = 0 if quantity == "error" else 1
    if spread not in ("band", "max"):
        raise ValueError(f"spread must be 'band' or 'max', got {spread!r}")
    for lab, r in results.items():
        arr = np.maximum(_energy_quantity(r, quantity), floor)
        m, lo, hi = summarize_t(arr, stat, band)
        if spread == "max":      # as in plot_error_over_time: stat solid, maximum over the trajectories dotted
            ax.plot(r["ts"][i0:], m[i0:], color=label_color(lab), lw=1.8, ls="-", label=lab)
            ax.plot(r["ts"][i0:], arr.max(axis=0)[i0:], color=label_color(lab), lw=1.2, ls=":")
        else:
            ax.plot(r["ts"][i0:], m[i0:], color=label_color(lab), lw=1.8, ls="-", label=lab)
            ax.fill_between(r["ts"][i0:], lo[i0:], hi[i0:], color=label_color(lab), alpha=0.18, lw=0)
    r = next(iter(results.values()))
    ax.axvline(r["t_train"], color="k", lw=0.9, ls=":", alpha=0.6)
    if horizon_text:
        ax.text(r["t_train"], 0.97, " Training horizon", fontsize=10, va="top", color="0.3",
                transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("time", fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    if ymin is not None: ax.set_ylim(bottom=ymin)
    ax.grid(True, alpha=0.3)
    if legend: ax.legend(fontsize=8, loc="lower right")
    return ax


def add_zoom_inset(ax, results, quantity="rollout", labels=None, xlim=None, ylim=None, bounds=(0.42, 0.50, 0.55, 0.45),
                   stat="median", band=(10, 90), show_band=True, indicate=True, fontsize=8, floor=1e-12, spread="band"):
    """
    A zoomed-in inset inside `ax` (a rollout-error or energy panel) with the curves of `labels`
    only (default: all of `results`), over the x/y ranges `xlim` / `ylim` (None = the parent's).
    quantity: "rollout" (err_full), "err_obs" / "err_hid" (the observed / unobserved rollout error of
    the split figure) or an energy quantity ("error", "drift", "drift_abs").
    bounds: (x0, y0, width, height) of the inset in axes fractions. indicate=True draws the
    zoom rectangle on the parent and the connector lines. Returns the inset axes.
    """
    err_key = "err_full" if quantity == "rollout" else quantity if quantity in ("err_obs", "err_hid", "err_full") else None
    results = {lab: r for lab, r in results.items() if r is not None and (labels is None or lab in labels)
               and (err_key is None or r.get(err_key) is not None)}
    axins = ax.inset_axes(list(bounds))
    for lab, r in results.items():
        x = np.asarray(r["ts"])
        if err_key is not None:
            arr = r[err_key]; i0 = 0
        else:
            arr = np.maximum(_energy_quantity(r, quantity), floor); i0 = 0 if quantity == "error" else 1
        m, lo, hi = summarize_t(arr, stat, band)
        if spread == "max":      # as the parent panel: stat solid, maximum dotted
            axins.plot(x[i0:], m[i0:], color=label_color(lab), lw=1.4, ls="-")
            axins.plot(x[i0:], np.asarray(arr).max(axis=0)[i0:], color=label_color(lab), lw=1.0, ls=":")
            continue
        axins.plot(x[i0:], m[i0:], color=label_color(lab), lw=1.4, ls="-")
        if show_band:
            axins.fill_between(x[i0:], lo[i0:], hi[i0:], color=label_color(lab), alpha=0.18, lw=0)
    axins.set_yscale("log")
    if xlim is not None: axins.set_xlim(*xlim)
    if ylim is not None: axins.set_ylim(*ylim)
    axins.tick_params(labelsize=fontsize); axins.grid(True, alpha=0.3)
    axins.set_facecolor("white")
    if indicate:
        ax.indicate_inset_zoom(axins, edgecolor="0.4", alpha=0.8, lw=0.8)
    return axins


def _broken_yaxis(fig, cell, draw, low, high, ratio=(1.0, 1.0), gap=0.06, mark=0.012, fontsize=14):
    """
    A panel with a BROKEN y-axis: two stacked axes in the gridspec cell `cell`, the upper one
    showing the y-range `high` = (lo, hi) and the lower one `low` = (lo, hi) (whatever lies between
    is cut out), with the usual pair of short diagonal marks at the break. `draw(ax)` draws the
    same content on each axis (it may set a y-label and x-label; the x-label, tick labels and
    y-label are kept on the lower axis only). ratio = relative heights (upper, lower).
    Returns (ax_upper, ax_lower).
    """
    sub = cell.subgridspec(2, 1, height_ratios=list(ratio), hspace=gap)
    ax_hi, ax_lo = fig.add_subplot(sub[0]), fig.add_subplot(sub[1], sharex=None)
    for ax in (ax_hi, ax_lo):
        draw(ax)
    ax_hi.set_ylim(*high); ax_lo.set_ylim(*low)
    # one frame: no spine between the two halves, x ticks only below
    ax_hi.spines["bottom"].set_visible(False); ax_lo.spines["top"].set_visible(False)
    ax_hi.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_hi.set_xlabel("")
    # one y-label (kept on the lower axis so the layout reserves room for it; plot_error_panels
    # re-centres it on both halves once the layout is final); no minor tick labels on the short
    # upper axis (matplotlib adds "2 x 10^5"-style labels when a log axis spans < 2 decades)
    ax_hi.set_ylabel("")
    from matplotlib.ticker import NullFormatter
    ax_hi.yaxis.set_minor_formatter(NullFormatter()); ax_lo.yaxis.set_minor_formatter(NullFormatter())
    # diagonal break marks on the left and right spines
    kw = dict(transform=ax_hi.transAxes, color="k", clip_on=False, lw=1.0)
    for x in (0.0, 1.0):
        ax_hi.plot((x - mark, x + mark), (-mark * 1.8, +mark * 1.8), **kw)
    kw["transform"] = ax_lo.transAxes
    for x in (0.0, 1.0):
        ax_lo.plot((x - mark, x + mark), (1 - mark * 1.8, 1 + mark * 1.8), **kw)
    return ax_hi, ax_lo


def plot_error_panels(results, quantities=("error", "drift_abs"), stat="median", band=(10, 90), figsize=None,
                      suptitle=None, ymin=1e-6, ymin_rollout=None, legend_fontsize=12, panel_width=4.0, height=3.6, fontsize=14,
                      legend_rows=1, legend_height=0.09, inset=None, horizon_text=True, ybreak=None, split=False,
                      spread="band", panel_labels=None, panel_label_fontsize=None, panel_label_xy=(0.03, 0.95),
                      w_pad=None, legend_y=-0.23, ybreak_label_shift=0.0):
    """
    Figure 2: the normalised rollout error (left) next to the energy views in `quantities`
    (default: relative error vs the true energy, absolute drift), one legend centred below the
    panels. results: {label: result dict} as for plot_snapshots.
    split=True shows the rollout error in TWO panels, observed nodes (err_obs) and unobserved nodes
    (err_hid), followed by the energy panels. The panel numbers used by `inset` and `ybreak` then are
    0 = observed, 1 = unobserved, 2.. = the energy quantities (without split: 0 = rollout error,
    1.. = energy). With learned ICs the unobserved error is measured in the true coordinates.
    spread: how the spread over the test trajectories is shown in every panel (and inset): "band" = the
    `band` percentiles shaded around a solid line; "max" = no band, `stat` as
    a solid line for every model and the maximum over the trajectories as a dotted line of the same
    colour, with a "median" / "maximum" key added to the legend.
    ymin / ymin_rollout: lower y-limits of the energy / rollout-error panels (None = automatic).
    fontsize: size of the axis labels ("time", "Rollout error", ...) of every panel and of the suptitle.
    legend_rows: number of legend rows (entries fill row by row); legend_height: the fraction of the
    figure height reserved for the legend strip (increase with legend_rows / the figure's aspect).
    inset: None, or a dict (or list of dicts) of add_zoom_inset keyword arguments to draw a zoomed
    inset: "panel" picks the panel (0 = rollout error, 1.. = the energy quantities in order; default 0),
    the rest is passed on (labels, xlim, ylim, bounds, ...). The quantity is set from the panel.
    horizon_text: write "Training horizon" next to the dotted line (False = line only).
    ybreak: None, or a dict {"panel": k, "low": (lo, hi), "high": (lo, hi), "ratio": (upper, lower)}
    (or a list of such dicts, one per panel) giving panel k a BROKEN y-axis: the y-range between
    low[1] and high[0] is cut out and marked with the usual diagonal strokes (e.g.
    {"panel": 1, "low": (1e-6, 3), "high": (3e4, 3e5)} to put the GCDE learned-IC energy error at
    ~1e5 next to the others). An inset cannot go on a broken panel.
    ybreak_label_shift: moves the y-label of every panel with a broken y-axis to the left (away from the
    tick labels), in fractions of the panel width (e.g. 0.04; negative = to the right; 0 = unchanged).
    That label is positioned by hand, centred on both halves, so matplotlib's labelpad has no effect on
    it. The layout is final when it is moved: if it comes too close to the neighbouring panel, raise w_pad.
    panel_labels: None = none; True = "(a)", "(b)", "(c)", ... from left to right; or a list of strings,
    one per panel. Written inside each panel at panel_label_xy (axes fractions; default the upper left
    corner; on a panel with a broken y-axis: of its upper half), size panel_label_fontsize (default fontsize).
    w_pad: horizontal padding between neighbouring panels, in units of the font size (matplotlib's
    tight_layout w_pad; None = its default, about 1.08). Larger values move a panel's y-label further
    away from the panel next to it; the panels get narrower to make room.
    """
    # one entry per panel: ("rollout", error array, y-label) or ("energy", quantity)
    panels = ([("rollout", "err_obs", "NMSE, observed"), ("rollout", "err_hid", "NMSE, hidden")]
              if split else [("rollout", "err_full", "Rollout error")]) + [("energy", q) for q in quantities]
    n = len(panels)
    if figsize is None:
        figsize = (panel_width * n, height)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, n)
    breaks = {int(b["panel"]): b for b in ([ybreak] if isinstance(ybreak, dict) else (ybreak or []))}
    axes, uppers = [], {}

    def draw_fn(k):
        if panels[k][0] == "rollout":
            return lambda ax: (plot_error_over_time(results, stat=stat, band=band, ax=ax, ymin=ymin_rollout,
                                                    horizon_text=horizon_text, legend=False,
                                                    metric=panels[k][1], ylabel=panels[k][2], spread=spread,
                                                    fontsize=fontsize))
        return lambda ax: plot_energy(results, panels[k][1], stat=stat, band=band, ax=ax, legend=False, ymin=ymin,
                                      horizon_text=horizon_text, spread=spread, fontsize=fontsize)

    for k in range(n):
        if k in breaks:
            b = breaks[k]
            uppers[k], ax = _broken_yaxis(fig, gs[0, k], draw_fn(k), low=b["low"], high=b["high"],
                                          ratio=b.get("ratio", (1.0, 1.0)), fontsize=fontsize)
        else:
            ax = fig.add_subplot(gs[0, k]); draw_fn(k)(ax)
        axes.append(ax)
    for spec in ([inset] if isinstance(inset, dict) else (inset or [])):
        spec = dict(spec); k = int(spec.pop("panel", 0))
        if k in breaks:
            raise ValueError("an inset cannot be placed on a panel with a broken y-axis")
        add_zoom_inset(axes[k], results, quantity=panels[k][1], stat=stat, band=band, spread=spread, **spec)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [l.replace(", all nodes", "") for l in labels]
    if spread == "max":
        handles = list(handles) + [plt.Line2D([], [], color="k", lw=1.8, ls="-"), plt.Line2D([], [], color="k", lw=1.2, ls=":")]
        labels = labels + [stat, "maximum"]
    ncol = int(np.ceil(len(labels) / max(1, int(legend_rows))))
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=legend_fontsize,
               bbox_to_anchor=(0.5, legend_y))
    if panel_labels:
        texts = [f"({chr(97 + k)})" for k in range(n)] if panel_labels is True else list(panel_labels)
        if len(texts) != n:
            raise ValueError(f"panel_labels has {len(texts)} entries, the figure has {n} panels")
        for k, text in enumerate(texts):
            ax_k = uppers.get(k, axes[k])               # broken panel: its upper half
            if k == 2:
                panel_label_xy = (0.03, 0.90)
            ax_k.text(panel_label_xy[0], panel_label_xy[1], text, transform=ax_k.transAxes, ha="left", va="top",
                      fontsize=fontsize if panel_label_fontsize is None else panel_label_fontsize, fontweight="bold",
                      zorder=10)
    if suptitle: fig.suptitle(suptitle, fontsize=fontsize)
    fig.tight_layout(rect=(0, legend_height, 1, 1), w_pad=w_pad)     # leave room for the legend strip
    if uppers:   # re-centre each broken panel's y-label on both halves (positions are final now)
        fig.canvas.draw()
        for k, upper in uppers.items():
            ax_lo = axes[k]; pos_hi, pos_lo = upper.get_position(), ax_lo.get_position()
            bb = ax_lo.yaxis.label.get_window_extent()
            x_axes = ax_lo.transAxes.inverted().transform((bb.x0 + bb.width / 2, 0))[0]
            y_axes = (0.5 * (pos_lo.y0 + pos_hi.y1) - pos_lo.y0) / pos_lo.height
            ax_lo.yaxis.set_label_coords(x_axes - float(ybreak_label_shift), y_axes)
    return fig


def _draw_state(ax, q_true, q_pred, E, hidden, dim, lims, node_size=22, show_true=True):
    """One snapshot: true positions as hollow grey circles, predicted graph (springs + nodes) on top."""
    hid = np.array([i in set(hidden) for i in range(len(q_pred))])
    if dim == 2:
        if show_true:
            ax.scatter(*q_true.T, facecolors="none", edgecolors=COLORS["true"], s=node_size * 1.6, linewidths=0.8, zorder=2)
        for i, j in E:
            ax.plot(q_pred[[i, j], 0], q_pred[[i, j], 1], color=COLORS["spring"], lw=1.0, zorder=1)
        ax.scatter(*q_pred[~hid].T, c=COLORS["obs_opaque"], edgecolors=COLORS["obs_edge"], linewidths=NODE_EDGE_LW, s=node_size, zorder=3)
        if hid.any(): ax.scatter(*q_pred[hid].T, c=COLORS["hid_opaque"], edgecolors=COLORS["hid_edge"], linewidths=NODE_EDGE_LW, s=node_size * 1.4, zorder=4)
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("0.8")
    else:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        ax.computed_zorder = False
        if show_true:
            ax.scatter(*q_true.T, facecolors="none", edgecolors=COLORS["true"], s=node_size * 1.6, linewidths=0.8, depthshade=False, zorder=2)
        ax.add_collection3d(Line3DCollection([[q_pred[i], q_pred[j]] for i, j in E], colors=COLORS["spring"], linewidths=0.8, zorder=1))
        ax.scatter(*q_pred[~hid].T, c=COLORS["obs_opaque"], edgecolors=COLORS["obs_edge"], linewidths=NODE_EDGE_LW, s=node_size, depthshade=False, zorder=3)
        if hid.any(): 
            ax.scatter(*q_pred[hid].T, c=COLORS["hid_opaque"], edgecolors=COLORS["hid_edge"], linewidths=NODE_EDGE_LW, s=node_size * 1.6, depthshade=False, zorder=3)
        ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def _snapshot_limits(res, margin=0.08):
    """Axis limits per dimension covering the whole true example trajectory (same for all snapshots)."""
    if res.get("example_ys_true") is None:
        raise KeyError("result has no example trajectory: re-run evaluate_many (stale cache entries are refreshed automatically)")
    n, dim = res["n_nodes"], res["dim"]
    q = np.asarray(res["example_ys_true"])[:, :n * dim].reshape(-1, dim)
    lo, hi = q.min(0), q.max(0)
    pad = margin * (hi - lo).max()
    return [(lo[d] - pad, hi[d] + pad) for d in range(dim)]


def plot_snapshot(res, t, ax=None, lims=None, show_true=True, node_size=22, zoom=None):
    """
    Graph at time t (nearest rollout step) for the example trajectory stored in `res`:
    predicted node positions (observed blue, hidden orange) with the springs drawn between
    them, and the true positions as hollow grey circles. Needs `example_ys_*` in the
    result (re-run evaluate / clear the cache for results produced before this was added).
    """
    if res.get("example_ys_true") is None:
        raise KeyError("result has no example trajectory: re-run evaluate_many (stale cache entries are refreshed automatically)")
    n, dim = res["n_nodes"], res["dim"]
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 2.4), subplot_kw={"projection": "3d"} if dim == 3 else {})
    k = int(np.argmin(np.abs(np.asarray(res["ts"]) - t)))
    q_true = np.asarray(res["example_ys_true"])[k, :n * dim].reshape(n, dim)
    q_pred = np.asarray(res["example_ys_pred"])[k, :n * dim].reshape(n, dim)
    _draw_state(ax, q_true, q_pred, np.asarray(res["connectivity"]), res["hidden_nodes"], dim,
                lims if lims is not None else _snapshot_limits(res), node_size=node_size, show_true=show_true)
    if zoom is not None and dim == 3:
        ax.set_box_aspect(None, zoom=zoom)      # scale the whole projected box inside the panel (matplotlib >= 3.7)
    return ax


def plot_snapshots(results, t="end", figsize=None, snapshot_fontsize=10, panel=2.6, node_size=22, show_time=True,
                   legend=False, legend_fontsize=11, legend_markersize=9, legend_y=-0.04,
                   zoom=None):
    """
    One snapshot per method, side by side: the example trajectory at time `t` ("end" = the
    last rollout step). results: {label: result dict} in the order the panels should appear,
    e.g. {label: pick(evaluations, name, label) for label in RUNS}; a None value is skipped.
    Hollow grey circles are the true positions, filled nodes the prediction (observed blue,
    hidden orange; with known hidden ICs every node is observed). All panels share axis limits.
    `panel` is the panel size in inches (used when figsize is None); node_size the marker
    area (points^2) of the predicted nodes (hidden nodes 1.4x, true-position circles 1.6x).
    legend=True adds one row below the panels (add_node_legend: true position / predicted
    observed / predicted hidden; the hidden entry only when the example has hidden nodes);
    legend_y is its anchor in figure coordinates (negative = below). zoom (3D only): scale of
    the projected box inside each panel, e.g. 1.1 to enlarge, 0.9 to leave room for markers.
    Returns the figure.
    """
    results = {lab: r for lab, r in results.items() if r is not None}
    ref = next(iter(results.values()))
    dim = ref["dim"]
    t = float(ref["ts"][-1]) if t == "end" else float(t)
    n_snap = len(results)
    if figsize is None:
        figsize = (panel * n_snap, panel * 1.08)
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, n_snap, wspace=0.05, left=0.01, right=0.99, top=0.88, bottom=0.03)
    lims = _snapshot_limits(ref)
    for ci, (label, result) in enumerate(results.items()):
        ax = fig.add_subplot(gs[0, ci], projection="3d" if dim == 3 else None)
        plot_snapshot(result, t, ax=ax, lims=lims, node_size=node_size, zoom=zoom)
        ax.set_title(f"{label}" if show_time else label, fontsize=snapshot_fontsize) #alternativ label f"{label}, t = {t:g} s"
    if legend:
        kinds = ("true", "obs", "hid") if len(ref["hidden_nodes"]) else ("true", "obs")
        add_node_legend(fig, kinds=kinds, fontsize=legend_fontsize, markersize=legend_markersize, y=legend_y)
    return fig


def _fmt(c, lo, hi, prec=2):
    return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]"


def transfer_table(evaluations, labels=None, metric="full_full", stat="median",
                   band=(10, 90), show_band=False, show_hidden=True, fmt="markdown", prec=2):
    """
    Table 1: one row per test geometry, one column per model label. The cell is the centre
    (median or mean over test trajectories) of `metric`:
      "full_full"  normalised error over ALL nodes, averaged over the full rollout (default)
      "full_train" same, averaged over the training horizon only
      or any per-trajectory key of the result dict (obs_train, obs_full, hid_train, hid_full, valid_time).
    labels: column order; default = the run labels in order of first appearance. A label with no
    evaluations (e.g. a baseline not yet run) gives a column of dashes, so the layout is fixed
    from the start. show_band=True appends the [band] in brackets. fmt: "markdown" / "latex".
    """
    labels = list(labels) if labels is not None else list(dict.fromkeys(r["label"] for r in evaluations))
    def per_traj(r):
        if metric == "full_full":
            return r["err_full"].mean(1)
        if metric == "full_train":
            T_tr = int(round(r["t_train"] / float(r["ts"][1]))) + 1
            return r["err_full"][:, :T_tr].mean(1)
        return r.get(metric)

    def cell(r):
        v = per_traj(r)
        if v is None: return "–"
        c, lo, hi = summarize(v, stat, band)
        return _fmt(c, lo, hi, prec) if show_band else f"{c:.{prec}e}"

    header = ["geometry", "n nodes"] + (["n hidden"] if show_hidden else []) + [f"{lab} error" if "error" not in lab else lab for lab in labels]
    order = sorted({(r["kind"], r["n_nodes"], r["name"]) for r in evaluations}, key=lambda t: (t[1], t[0], t[2]))
    lines = []
    for kind, n, name in order:
        rs = {lab: next((x for x in evaluations if x["name"] == name and x["label"] == lab), None) for lab in labels}
        any_r = next((r for r in rs.values() if r is not None), None)
        row = [name, str(n)] + ([str(len(any_r["hidden_nodes"]))] if show_hidden else [])
        row += [("–" if r is None else cell(r)) for r in rs.values()]
        lines.append(row)
    if fmt == "latex":
        s = "\\begin{tabular}{" + "l" * len(header) + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
        s += "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in ln) + " \\\\" for ln in lines)
        s += "\n\\bottomrule\n\\end{tabular}"
    else:
        s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(ln) + " |" for ln in lines)
    return s


def error_table(evaluations, methods, ic_columns=(("True ICs", "true ICs"), ("Learned ICs", "learned ICs")),
                horizons=((0.0, 1.0), (0.0, 10.0)), mode="window", names=None, stat="median", band=(10, 90),
                show_band=False, fmt="latex", prec=2, caption="", label="tab:error-table"):
    """
    Compact error table: one row per METHOD, and for every horizon one column per IC mode
    (true / learned). Run labels are matched as f"{method} ({suffix})" with the suffixes in
    `ic_columns` ((column header, label suffix) pairs), e.g. "GNHODE (true ICs)".
    The cell is the centre (`stat`: median or mean, optional band) over ALL test trajectories
    of all evaluation geometries (or those in `names`) and all training seeds, of the normalised
    error over all nodes (err_full):
      mode="window": averaged over the time steps in [t0, t1]   (as the training loss is)
      mode="at":     taken at the single step nearest t1
    A horizon beyond the evaluated rollout (t_end) is clipped to it (printed as a note).
    fmt "latex" gives the full table environment with the two-level header; "markdown" a flat table.
    """
    def per_traj(r, t0, t1):
        ts = np.asarray(r["ts"]); e = np.asarray(r["err_full"])
        if mode == "at":
            return e[:, int(np.argmin(np.abs(ts - t1)))]
        m = (ts >= t0 - 1e-9) & (ts <= t1 + 1e-9)
        return e[:, m].mean(1)

    t_end = float(max(np.asarray(r["ts"])[-1] for r in evaluations))
    horizons = [(t0, min(t1, t_end)) for t0, t1 in horizons]
    if any(t1 > t_end for _, t1 in horizons):
        print(f"note: horizons clipped to the evaluated rollout length t_end = {t_end:g} s")

    def cell(method, suffix, t0, t1):
        lab = f"{method} ({suffix})"
        rs = [r for r in evaluations if r["label"] == lab and (names is None or r["name"] in names)]
        if not rs:
            return "--"
        v = np.concatenate([per_traj(r, t0, t1) for r in rs])
        c, lo, hi = summarize(v, stat, band)
        return _fmt(c, lo, hi, prec) if show_band else f"{c:.{prec}e}"

    rows = [[m] + [cell(m, suf, t0, t1) for (t0, t1) in horizons for (_, suf) in ic_columns] for m in methods]
    if fmt == "latex":
        ncol = len(ic_columns)
        head1 = " & ".join(f"\\multicolumn{{{ncol}}}{{c}}{{$t \\in [{t0:g},{t1:g}]$}}" for t0, t1 in horizons)
        rules = " ".join(f"\\cmidrule(lr){{{2 + k * ncol}-{1 + (k + 1) * ncol}}}" for k in range(len(horizons)))
        head2 = " & ".join(h for _ in horizons for h, _ in ic_columns)
        body = "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in row) + " \\\\" for row in rows)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption}}}\n"
                + "\\begin{tabular}{l" + "c" * (ncol * len(horizons)) + "}\n\\toprule\n"
                + f"& {head1} \\\\\n{rules}\nMethod & {head2} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
                + f"\\label{{{label}}}\n\\end{{table}}")
    header = ["Method"] + [f"{h}, t in [{t0:g},{t1:g}]" for t0, t1 in horizons for h, _ in ic_columns]
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def obs_hid_table(evaluations, labels=None, horizons=((0.0, 1.0), (0.0, 10.0)), mode="window", names=None, stat="median",
                  band=(10, 90), show_band=False, fmt="latex", prec=2, caption="", label="tab:obs-hid-table"):
    """
    Error table split into observed and unobserved nodes: one row per run label (e.g. the six
    "<method> (true ICs)" / "<method> (learned ICs)" entries of RUNS; `labels` picks rows and order,
    default: every label in `evaluations`), and for every horizon two columns, the normalised error
    over the OBSERVED nodes (err_obs) and over the UNOBSERVED nodes (err_hid).
    The cell is the centre (`stat`: median or mean) over ALL test trajectories of all evaluation
    geometries (or those in `names`) and all training seeds, as in error_table:
      mode="window": averaged over the time steps in [t0, t1];  mode="at": at the step nearest t1.
    show_band appends [low, high] (the `band` percentiles for the median, mean -+ std for the mean).
    A horizon beyond the evaluated rollout is clipped to it (printed as a note). A geometry without
    hidden nodes has no unobserved error and is left out of that column only; "--" if no geometry has one.
    NOTE for learned ICs: the unobserved error is measured in the true coordinates, so it also contains
    any non-uniqueness of the model's own hidden coordinates, not only prediction error.
    fmt "latex" gives the table environment with a two-level header; "markdown" a flat table.
    """
    if labels is None:
        labels = list(dict.fromkeys(r["label"] for r in evaluations))
    t_end = float(max(np.asarray(r["ts"])[-1] for r in evaluations))
    if any(t1 > t_end + 1e-9 for _, t1 in horizons):
        print(f"note: horizons clipped to the evaluated rollout length t_end = {t_end:g} s")
    horizons = [(float(t0), min(float(t1), t_end)) for t0, t1 in horizons]

    def per_traj(r, key, t0, t1):
        ts = np.asarray(r["ts"]); e = np.asarray(r[key])
        if mode == "at":
            return e[:, int(np.argmin(np.abs(ts - t1)))]
        m = (ts >= t0 - 1e-9) & (ts <= t1 + 1e-9)
        return e[:, m].mean(1)

    def cell(lab, key, t0, t1):
        rs = [r for r in evaluations if r["label"] == lab and (names is None or r["name"] in names) and r.get(key) is not None]
        if not rs:
            return "--"
        c, lo, hi = summarize(np.concatenate([per_traj(r, key, t0, t1) for r in rs]), stat, band)
        return _fmt(c, lo, hi, prec) if show_band else f"{c:.{prec}e}"

    cols = (("Observed", "err_obs"), ("Unobserved", "err_hid"))
    rows = [[lab] + [cell(lab, key, t0, t1) for (t0, t1) in horizons for (_, key) in cols] for lab in labels]
    if fmt == "latex":
        ncol = len(cols)
        head1 = " & ".join(f"\\multicolumn{{{ncol}}}{{c}}{{$t \\in [{t0:g},{t1:g}]$}}" for t0, t1 in horizons)
        rules = " ".join(f"\\cmidrule(lr){{{2 + k * ncol}-{1 + (k + 1) * ncol}}}" for k in range(len(horizons)))
        head2 = " & ".join(h for _ in horizons for h, _ in cols)
        body = "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in row) + " \\\\" for row in rows)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption}}}\n"
                + "\\begin{tabular}{l" + "c" * (ncol * len(horizons)) + "}\n\\toprule\n"
                + f"& {head1} \\\\\n{rules}\nModel & {head2} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
                + f"\\label{{{label}}}\n\\end{{table}}")
    header = ["Model"] + [f"{h}, t in [{t0:g},{t1:g}]" for t0, t1 in horizons for h, _ in cols]
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)


def transfer_table_long(evaluations, metrics=(("obs_train", "observed err (train horizon)"), ("hid_train", "hidden err (train horizon)"),
                                  ("obs_full", "observed err (full rollout)"), ("valid_time", "valid time [s]")),
                   stat="median", band=(10, 90), fmt="markdown", labels=None, recon=True):
    """
    Long form of Table 1 (kept for reference): one line per (test geometry, label) with centre [band] of each metric; optionally the
    hidden-IC correlation (q / p) for mode-B evaluations. fmt: "markdown" or "latex". Returns the string.
    """
    labels = labels or sorted({r["label"] for r in evaluations}, key=lambda s: s)
    header = ["geometry", "n", "hidden", "mode"] + [m[1] for m in metrics] + (["hidden-IC corr q / p"] if recon else [])
    lines = []
    order = sorted({(r["kind"], r["n_nodes"], r["name"]) for r in evaluations}, key=lambda t: (t[1], t[0], t[2]))
    for kind, n, name in order:
        for lab in labels:
            r = next((x for x in evaluations if x["name"] == name and x["label"] == lab), None)
            if r is None: continue
            cells = [name, str(n), str(len(r["hidden_nodes"])), lab]
            for key, _ in metrics:
                v = r.get(key)
                cells.append("–" if v is None else _fmt(*summarize(v, stat, band)))
            if recon:
                if r.get("hidden_ic_true") is not None:
                    import io, contextlib
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc = reconstruction_check(r)
                    cells.append(f"{rc['corr_q']:.3f} / {rc['corr_p']:.3f}")
                else:
                    cells.append("–")
            lines.append(cells)
    if fmt == "latex":
        s = "\\begin{tabular}{" + "l" * len(header) + "}\n\\toprule\n" + " & ".join(header) + " \\\\\n\\midrule\n"
        s += "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in ln) + " \\\\" for ln in lines)
        s += "\n\\bottomrule\n\\end{tabular}"
    else:
        s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(ln) + " |" for ln in lines)
    return s


def plot_size_transfer(evaluations, metric="obs_train", train_n=None, stat="median", band=(10, 90), ax=None, labels=None, jitter=0.6):
    """Figure 4: error vs number of nodes; filled circles = random graphs, open squares = regular lattices."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))
    labels = labels or list(dict.fromkeys(r["label"] for r in evaluations))
    colors = {lab: label_color(lab) for lab in labels}
    if train_n:
        ax.axvspan(min(train_n) - 0.5, max(train_n) + 0.5, color="0.9", zorder=0, label="training sizes")
    for li, lab in enumerate(labels):
        for r in [x for x in evaluations if x["label"] == lab and x.get(metric) is not None]:
            c, lo, hi = summarize(r[metric], stat, band)
            x = r["n_nodes"] + (li - (len(labels) - 1) / 2) * jitter
            mk = dict(marker="o", mfc=colors[lab], mec=colors[lab]) if r["kind"] == "random" else dict(marker="s", mfc="white", mec=colors[lab])
            ax.errorbar([x], [c], yerr=[[c - lo], [hi - c]], color=colors[lab], capsize=3, lw=1.2, ms=7, **mk)
    for lab in labels:
        ax.plot([], [], "o", color=colors[lab], label=f"{lab}, random graph")
        ax.plot([], [], "s", mfc="white", mec=colors[lab], color=colors[lab], label=f"{lab}, regular lattice")
    ax.set_yscale("log"); ax.set_xlabel("number of nodes"); ax.set_ylabel({"obs_train": "observed-node error (train horizon)",
        "obs_full": "observed-node error (full rollout)", "hid_train": "hidden-node error (train horizon)"}.get(metric, metric))
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    return ax


def plot_hidden_degradation(evaluations_by_n_hidden, metrics=("obs_train", "hid_train"), labels=None,
                            stat="median", band=(10, 90), ax=None, show_corr=False, corr_label=None):
    """
    Figure 5: error vs number of hidden nodes, one curve per run label (all labels present in
    the dict by default, in order of first appearance; `labels` restricts / orders them).
    evaluations_by_n_hidden: {n_hidden: {label: res, ...}} -- the models evaluated on ONE
    geometry with hide_max = 1, 2, 3, ... (keys = resulting number of hidden nodes).
    metrics: which per-trajectory errors to draw per label -- "obs_train" (observed nodes,
    solid line) and/or "hid_train" (hidden nodes, dashed); any result lacking a metric is
    skipped. Colours from COLORS[label].
    show_corr=True adds a second panel with the hidden-IC correlation of `corr_label` (default: the
    first label whose results carry a reconstruction) (needs `ax`
    to be None or a pair of axes). Returns the axes.
    """
    ks = sorted(evaluations_by_n_hidden)
    if labels is None:
        labels = list(dict.fromkeys(lab for k in ks for lab in evaluations_by_n_hidden[k]))
    if ax is None:
        fig, ax = plt.subplots(1, 2 if show_corr else 1, figsize=(11 if show_corr else 6, 4))
    ax_err = ax[0] if show_corr else ax

    def series(label, key):
        out = []
        for k in ks:
            r = evaluations_by_n_hidden[k].get(label)
            out.append(summarize(r[key], stat, band) if (r is not None and r.get(key) is not None) else (np.nan,) * 3)
        return np.array(out)

    style = {"obs_train": dict(ls="-", marker="o", name="observed"), "hid_train": dict(ls="--", marker="s", name="hidden")}
    for lab in labels:
        for key in metrics:
            srs = series(lab, key)
            if np.all(np.isnan(srs[:, 0])): continue
            st = style.get(key, dict(ls="-", marker="o", name=key))
            ax_err.errorbar(ks, srs[:, 0], yerr=[srs[:, 0] - srs[:, 1], srs[:, 2] - srs[:, 0]], color=label_color(lab),
                            ls=st["ls"], marker=st["marker"], capsize=3, lw=1.4, label=f"{lab}, {st['name']}")
    ax_err.set_yscale("log"); ax_err.set_xlabel("number of hidden nodes"); ax_err.set_ylabel("normalised error (train horizon)")
    ax_err.set_xticks(ks); ax_err.grid(True, alpha=0.3); ax_err.legend(fontsize=8)

    if show_corr:
        import io, contextlib
        ax_c = ax[1]
        cq, cp = [], []
        for k in ks:
            if corr_label is None:
                corr_label = next((lab for lab, rr in evaluations_by_n_hidden[k].items() if rr.get("hidden_ic_true") is not None), None)
            r = evaluations_by_n_hidden[k].get(corr_label)
            if r is None or r.get("hidden_ic_true") is None:
                cq.append(np.nan); cp.append(np.nan); continue
            with contextlib.redirect_stdout(io.StringIO()):
                rc = reconstruction_check(r)
            cq.append(rc["corr_q"]); cp.append(rc["corr_p"])
        ax_c.plot(ks, cq, "o-", color=COLORS["hid"], label="hidden position")
        ax_c.plot(ks, cp, "s--", color=COLORS["hid"], alpha=0.7, label="hidden momentum")
        ax_c.set_ylim(-0.05, 1.05); ax_c.set_xticks(ks); ax_c.set_xlabel("number of hidden nodes")
        ax_c.set_ylabel("hidden-IC correlation with truth"); ax_c.grid(True, alpha=0.3); ax_c.legend(fontsize=8)
    return ax


def save_fig(fig, out_dir, name, dpi=300):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    print("saved", out_dir / f"{name}.pdf")
