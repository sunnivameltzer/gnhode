"""
Evaluation and figure helpers for the pendulum paper figures.

Used by paper_figures.ipynb. Several trained runs (GNHODE in mode A / mode B and
the direct-field baselines) are evaluated on ONE shared test set -- the trained
size, the trained observed/hidden joints, the same initial conditions and the same
masses/lengths for every model -- so the figures compare the models and nothing else.

Pipeline
    load_run(run_dir, label)            -> RunHandle (config, model, mode, training horizon)
    make_test_set(run, n_samples, ...)  -> the shared test pendulums (ICs, masses, lengths)
    evaluate(run, test, ...)            -> dict of per-trajectory arrays for one run
    evaluate_many(runs, ...)            -> {label: result}, one test set for all runs
Figures
    plot_snapshots (Figure 1), plot_error_panels (Figure 2), summary_table

Error metric: the lattice's per-column-normalised rollout error, with the angle
columns compared on the circle -- the residual of each state column (angle
residuals wrapped onto (-pi, pi] first) is squared and divided by that column's
variance over the TRUE test trajectories, then averaged over the columns (1 =
predicting the column's mean). Momenta thus no longer swamp the angles (their
variance is ~100x larger), and the number means the same as in the lattice
figures. The plain angle-wrapped MSE is kept as ``err_full_mse``.

Energy: the TRUE Hamiltonian evaluated along each model's predicted trajectory,
``energy_err = |H(y_pred(t)) - H(y_true(t))| / |H(y_true(t))|``.

Colours, line styles, the summary statistics and the error/energy panel plots are
the lattice ones (experiments/mass_spring_lattice/paper_analysis.py), so the two
systems' figures share one palette and one look.
"""
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.io import load_model
from src.utils import build_model, vector_field_for_model, is_hamiltonian_model
from src.training import seed_initial_conditions, mass_indices_to_state_indices
from src.integration import integrate_vector_field
from src.sampling import sample_node_parameter
from experiments.pendulum.systemparams import PendulumSystemParams
from experiments.pendulum.sample_ic import sample_initial_conditions_pendulum
from experiments.pendulum.vector_fields import true_vector_field, true_hamiltonian, build_pendulum_connectivity
# Shared with the lattice figures: palette, statistics and the Figure-2 panels.
from experiments.mass_spring_lattice.paper_analysis import (          # noqa: F401  (re-exported for the notebook)
    COLOR_PALETTE, COLORS, FALLBACK_COLOR, NODE_EDGE_LW, label_color, label_ls,
    summarize, summarize_t, plot_error_over_time, plot_energy, error_table, save_fig,
)
from experiments.mass_spring_lattice.paper_analysis import plot_error_panels as _lattice_plot_error_panels
from experiments.mass_spring_lattice.paper_analysis import _energy_quantity, _ENERGY_LABELS


# ── Runs ───────────────────────────────────────────────────────────────────────

@dataclass
class RunHandle:
    run_dir: Path
    cfg: object
    model: object             # trained model (LearnedICModelWrapper in mode B, bare model in mode A);
                              # the part that is integrated: getattr(model, "dynamics", model)
    vector_field: object      # Hamiltonian field, or the direct field for the baselines
    hamiltonian: bool
    use_encoder: bool
    history_steps: int        # None in mode A
    dt_train: float
    T_train_steps: int
    t_train: float
    n: int                    # trained system size
    hidden: np.ndarray        # hidden JOINTS at the trained size (empty = fully observed)
    label: str = ""


def _hidden_joints_trained_at(cfg, n):
    """Hidden joints the run used at size n, from its config (single-size or bucket run)."""
    if bool(cfg.data.get("vary_sizes", False)):
        per_size = cfg.data.get("observed_masses_per_size", None)
        if per_size is not None:
            for k, v in per_size.items():
                if int(k) == int(n):
                    return (np.setdiff1d(np.arange(n), np.asarray([int(m) for m in v]))
                            if str(v) != "None" else np.array([], dtype=int))
        return np.array([], dtype=int)
    return (np.setdiff1d(np.arange(n), np.asarray(list(cfg.data.observed_masses)))
            if str(cfg.data.observed_masses) != "None" else np.array([], dtype=int))


def as_run_dirs(x):
    """One run dir or a list of them (seeds) -> list of Paths. None -> []."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [Path(d) for d in x]
    return [Path(x)]


def seed_dirs(method_dir, seeds, verbose=True):
    """
    The run directories method_dir/seed_k for k in `seeds` whose training FINISHED, in the given
    order (same test as the lattice's completed_seeds). A seed is skipped if its directory, its
    saved config or its losses file is missing (a run that crashed in the first stage, or one
    that is still training / not started), or if the losses file holds fewer epochs than the
    configured stages (a run that crashed in a later stage still has the last completed stage's
    checkpoint on disk, so the directory alone is no proof of completion). Skipped seeds are
    printed with the reason, so a crashed seed is left out knowingly -- report it in the paper
    (e.g. "two seeds for GNODE (learned ICs)"). Returns [] when no seed is complete (drop such a
    method from RUNS: RUNS = {lab: dirs for lab, dirs in RUNS.items() if dirs}).
    """
    method_dir = Path(method_dir)
    kept, skipped = [], []
    for k in seeds:
        d = method_dir / f"seed_{int(k)}"
        if not d.is_dir():
            skipped.append((k, "no directory")); continue
        if not (d / ".hydra" / "config.yaml").exists():
            skipped.append((k, "no saved config")); continue
        losses = sorted(d.glob("*_losses.npz"))
        if not losses:
            skipped.append((k, "no losses file: crashed before the first stage finished, or still training")); continue
        L = np.load(losses[0], allow_pickle=True)
        n_done = len(L["train"])
        n_cfg = int(np.sum(L["stage_epochs"])) if "stage_epochs" in L.files else None
        if n_cfg is not None and n_done < n_cfg:
            skipped.append((k, f"incomplete: {n_done}/{n_cfg} epochs (crashed in a later stage, or still training)")); continue
        if not sorted(d.glob("*_model.eqx")):
            skipped.append((k, "no model checkpoint")); continue
        kept.append(d)
    if verbose and skipped:
        print(f"{method_dir.name}: {len(kept)}/{len(list(seeds))} seeds complete; skipped "
              + ", ".join(f"seed_{int(k)} ({why})" for k, why in skipped))
    return kept


def _flatten(d, prefix=""):
    """Nested dicts / lists of dicts -> {"a.b[0].c": value}; plain lists stay whole values."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, list) and any(isinstance(v, (dict, list)) for v in d):
        for i, v in enumerate(d):
            out.update(_flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


def check_data_configs(runs, section="data", ignore=()):
    """
    Compare the `section` block ("data" by default) of every run's saved Hydra config
    (.hydra/config.yaml) with the first run's, and print a WARNING listing every key whose
    value differs (or is missing) in any run, with each run's value. runs: {label: run_dir or
    RunHandle, or a LIST of run dirs (seeds) per label}. Keys in `ignore` (dotted names,
    e.g. "observed_masses") are skipped.
    Returns {key: {label: value}} of the differing keys (empty if all match).
    """
    flat = {}
    for lab, entry in runs.items():
        handles = [entry] if isinstance(entry, RunHandle) else as_run_dirs(entry)
        for r in handles:
            cfg = r.cfg if isinstance(r, RunHandle) else OmegaConf.load(Path(r) / ".hydra" / "config.yaml")
            block = cfg.get(section, None)
            name = lab if len(handles) == 1 else f"{lab} [{Path(r.run_dir if isinstance(r, RunHandle) else r).name}]"
            flat[name] = _flatten(OmegaConf.to_container(block, resolve=True)) if block is not None else {}
    keys = sorted(set().union(*[set(f) for f in flat.values()]) - set(ignore))
    missing = "<missing>"
    diffs = {k: {lab: f.get(k, missing) for lab, f in flat.items()} for k in keys
             if len({repr(f.get(k, missing)) for f in flat.values()}) > 1}
    if not diffs:
        print(f"OK: the '{section}' configs of all {len(flat)} runs match.")
        return diffs
    width = max(len(lab) for lab in flat)
    print(f"WARNING: the '{section}' configs differ between runs in {len(diffs)} key(s):")
    for k, vals in diffs.items():
        print(f"  {section}.{k}")
        for lab, v in vals.items():
            print(f"      {lab:<{width}}  {v}")
    return diffs


def _precision_tag():
    """'_x64' when JAX runs in double precision (jax_enable_x64 on), else ''. Appended to the
    cache file names, so single- and double-precision rollouts are cached side by side."""
    return "_x64" if jax.config.jax_enable_x64 else ""


_CHECKPOINT_DTYPES = {"float64": jnp.float32, "int64": jnp.int32, "uint64": jnp.uint32, "complex128": jnp.complex64}


def _checkpoint_skeleton(model_like):
    """
    The skeleton handed to load_model, with its arrays in the dtypes the checkpoints were SAVED
    in. Training runs in single precision, so the files hold float32 / int32 arrays; with
    jax_enable_x64 on, build_model creates float64 / int64 ones and equinox refuses to load
    ("changed dtype"). Casting the skeleton down first makes the load work. The loaded weights
    stay float32 (their trained values, unchanged); every computation with a float64 state is
    promoted to float64. Without x64 this does nothing.
    """
    def cast(x):
        if isinstance(x, jax.Array) and str(x.dtype) in _CHECKPOINT_DTYPES:
            return x.astype(_CHECKPOINT_DTYPES[str(x.dtype)])
        return x
    return jax.tree_util.tree_map(cast, model_like)


def load_run(run_dir, label=""):
    """Load a pendulum run (config + checkpoint) with the same rules as visualize_results.ipynb."""
    run_dir = Path(run_dir)
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    model_name = cfg.model.name
    use_encoder = bool(cfg.training.get("use_encoder", False))
    model = load_model(model_name=model_name, ckpt_dir=run_dir,
                       model_like=_checkpoint_skeleton(build_model(cfg, jax.random.PRNGKey(0))))
    vary_sizes = bool(cfg.data.get("vary_sizes", False))
    sizes = sorted(int(k) for k in cfg.data.n_nodes_train)
    if len(sizes) != 1:
        raise ValueError(f"{run_dir.name}: trained on sizes {sizes}; these figures are for runs trained on ONE size "
                         "(size transfer has its own section)")
    n = sizes[0]
    dt = float(cfg.data.trajectory_length) / (int(cfg.data.trajectory_steps) - 1)
    T_steps = (int(cfg.data.window_steps) if (bool(cfg.data.get("window_sampling", False)) and not vary_sizes)
               else int(cfg.data.trajectory_steps))
    return RunHandle(run_dir, cfg, model, vector_field_for_model(model_name),
                     bool(is_hamiltonian_model(model_name)), use_encoder,
                     int(cfg.training.get("history_steps", 5)) if use_encoder else None,
                     dt, T_steps, dt * (T_steps - 1), n, _hidden_joints_trained_at(cfg, n), label)


def describe(run):
    mode = "mode B (learned ICs)" if run.use_encoder else "mode A (true ICs)"
    return (f"{run.label or run.run_dir.name}: {run.cfg.model.name}, {mode}, n = {run.n}, hidden joints "
            f"{run.hidden.tolist()}, training horizon {run.t_train:.2f} s ({run.T_train_steps} steps)")


# ── Test set ───────────────────────────────────────────────────────────────────

def make_test_set(run, n_samples=50, seed=42, params_mode="auto"):
    """
    The shared test pendulums, sampled from `run`'s data config at its trained size:
    initial conditions plus per-sample masses and lengths. params_mode: "auto" draws what
    the run varied in training (vary_masses / vary_lengths, from its ranges) and keeps the
    rest at the config values; "fixed" uses the config masses/lengths for every sample;
    "range" draws both. Returns a dict (n, hidden, obs_idx, hid_idx, y0s, masses, lengths,
    per_sample, params).
    """
    cfg, n = run.cfg, run.n
    hidden = run.hidden
    observed = np.setdiff1d(np.arange(n), hidden)
    obs_idx = mass_indices_to_state_indices(observed, n, 1)
    hid_idx = jnp.asarray(np.setdiff1d(np.arange(2 * n), np.asarray(obs_idx)), dtype=int)

    m_fixed = np.asarray(cfg.data.get("masses", None) or np.ones(n), dtype=float)[:n]
    l_fixed = np.asarray(cfg.data.get("lengths", None) or np.ones(n), dtype=float)[:n]
    vary = ({"masses": False, "lengths": False} if params_mode == "fixed" else
            {"masses": True, "lengths": True} if params_mode == "range" else
            {"masses": bool(cfg.data.get("vary_masses", False)), "lengths": bool(cfg.data.get("vary_lengths", False))})
    k_m, k_l, k_ic = jax.random.split(jax.random.PRNGKey(seed), 3)

    def draw(key, lo_key, hi_key, samp_key):
        if cfg.data.get(lo_key) is None or cfg.data.get(hi_key) is None:
            raise ValueError(f"run config has no {lo_key}/{hi_key}; cannot draw them (use params_mode='fixed')")
        return sample_node_parameter(key, n, n_samples, float(cfg.data[lo_key]), float(cfg.data[hi_key]),
                                     str(cfg.data.get(samp_key, "uniform")))
    masses = (draw(k_m, "mass_min", "mass_max", "mass_sampling") if vary["masses"]
              else jnp.broadcast_to(jnp.asarray(m_fixed), (n_samples, n)))
    lengths = (draw(k_l, "length_min", "length_max", "length_sampling") if vary["lengths"]
               else jnp.broadcast_to(jnp.asarray(l_fixed), (n_samples, n)))
    per_sample = {k: v for k, v in (("masses", masses), ("lengths", lengths)) if vary[k]} or None

    params = PendulumSystemParams(masses=jnp.asarray(m_fixed), lengths=jnp.asarray(l_fixed),
                                  gravity=jnp.asarray(float(cfg.data.gravity)), connectivity=build_pendulum_connectivity(n_nodes=n))
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    data_cfg.update(n_nodes_train=[n], masses=m_fixed.tolist(), lengths=l_fixed.tolist())
    y0s = sample_initial_conditions_pendulum(k_ic, OmegaConf.create(data_cfg), n_nodes=n, N_ic=n_samples,
                                             masses=masses, lengths=lengths)
    return dict(n=n, hidden=hidden, obs_idx=obs_idx, hid_idx=hid_idx, y0s=y0s, masses=masses, lengths=lengths,
                per_sample=per_sample, params=params, vary=vary, seed=seed)


# ── Evaluation ─────────────────────────────────────────────────────────────────

def _wrap(d):
    return np.arctan2(np.sin(d), np.cos(d))


def normalised_error(ys_pred, ys_true, n):
    """
    The paper's error, per state column: (ys_pred - ys_true)^2 / var(ys_true column), with the
    angle residuals (first n columns) wrapped onto (-pi, pi] first. ys_pred / ys_true: (N, T, 2n)
    numpy arrays (ys_true may be tiled over seeds). Returns (error (N, T, 2n), wrapped residual d).
    """
    d = np.array(ys_pred - ys_true)
    d[..., :n] = _wrap(d[..., :n])
    var = np.asarray(ys_true).reshape(-1, 2 * n).var(0) + 1e-12
    return d ** 2 / var, d


def evaluate(run, test, horizon_factor=5, rtol=1e-5, atol=1e-7, ys_true=None, ts=None,
             max_steps=4096, true_max_steps=None):
    """
    Roll `run` out on the shared `test` set for horizon_factor x its training horizon (the
    training time step kept). Mode A and the baselines start from the true ICs; mode B seeds the
    hidden joint through the run's encoder from the first history_steps steps, exactly as in
    training. Returns a dict with
      ts (T,), t_train, n, hidden_joints, label, hamiltonian,
      err_full / err_obs / err_hid (N, T): normalised, angle-aware error over all / observed /
          hidden state columns (err_hid None when fully observed),
      err_full_mse (N, T): plain angle-wrapped MSE over all columns,
      H_pred, H_true (N, T): true Hamiltonian along the predicted / true trajectory,
      energy_err (N, T): |H_pred - H_true| / |H_true|,
      ys_true, ys_pred (N, T, 2n), masses, lengths (N, n).
    `ys_true`/`ts` can be passed in to reuse the true rollout across runs (evaluate_many does).
    max_steps: solver step limit of the MODEL rollout, for the whole rollout (one failing
    trajectory aborts the batch). true_max_steps: the same for the true system; None = the
    run's data.data_max_steps. Neither changes a rollout that finishes.
    """
    cfg, n = run.cfg, test["n"]
    if n != run.n or not np.array_equal(test["hidden"], run.hidden):
        raise ValueError(f"{run.label}: trained at n = {run.n} with hidden joints {run.hidden.tolist()}, but the test "
                         f"set has n = {n}, hidden {test['hidden'].tolist()}")
    if ts is None:
        ts = jnp.linspace(0.0, horizon_factor * run.t_train, horizon_factor * (run.T_train_steps - 1) + 1)
    params, per_sample = test["params"], test["per_sample"]
    if ys_true is None:
        integrate_true = integrate_vector_field(ts=ts, vector_field=true_vector_field,
                                                rtol=float(cfg.data.get("data_rtol", 1e-8)), atol=float(cfg.data.get("data_atol", 1e-8)),
                                                max_steps=int(cfg.data.get("data_max_steps", 16384) if true_max_steps is None else true_max_steps))
        ys_true = integrate_true(model=None, params=params, y0s=test["y0s"], per_sample_params=per_sample)
    integrate_model = integrate_vector_field(ts=ts, vector_field=run.vector_field, rtol=rtol, atol=atol, max_steps=int(max_steps))
    y0_model = seed_initial_conditions(run.model, ys_true, test["obs_idx"], hidden_indices=test["hid_idx"],
                                       history_steps=run.history_steps, hidden_prior_fn=None,
                                       system_params=params, per_sample_params=per_sample)
    dynamics_model = getattr(run.model, "dynamics", run.model)   # LearnedICModelWrapper -> its .dynamics; bare model -> itself
    ys_pred = integrate_model(model=dynamics_model, params=params, y0s=y0_model, per_sample_params=per_sample)

    # Errors: angle residuals wrapped, then every column normalised by its variance in the true data
    ytrue, ypred = np.asarray(ys_true), np.asarray(ys_pred)
    error, d = normalised_error(ypred, ytrue, n)                      # (N, T, 2n) each
    obs_cols, hid_cols = np.asarray(test["obs_idx"]), np.asarray(test["hid_idx"])
    err_full = error.mean(-1)
    err_obs = error[..., obs_cols].mean(-1)
    err_hid = error[..., hid_cols].mean(-1) if hid_cols.size else None

    # True energy along both trajectories (per-sample masses/lengths)
    def H_traj(ys_i, m_i, l_i):
        p_i = eqx.tree_at(lambda sp: (sp.masses, sp.lengths), params, (m_i, l_i))
        return jax.vmap(lambda y: true_hamiltonian(y[:n, None], y[n:, None], p_i))(ys_i)   # (n, 1): one scalar angle per joint
    H_along = jax.jit(jax.vmap(H_traj))
    H_pred = np.asarray(H_along(ys_pred, test["masses"], test["lengths"]))
    H_true = np.asarray(H_along(ys_true, test["masses"], test["lengths"]))
    energy_err = np.abs(H_pred - H_true) / (np.abs(H_true) + 1e-12)

    return dict(ts=np.asarray(ts), t_train=run.t_train, n=n, hidden_joints=np.asarray(test["hidden"]),
                label=run.label, hamiltonian=run.hamiltonian, use_encoder=run.use_encoder,
                err_full=err_full, err_obs=err_obs, err_hid=err_hid, err_full_mse=(d ** 2).mean(-1),
                H_pred=H_pred, H_true=H_true, energy_err=energy_err,
                ys_true=ytrue, ys_pred=ypred, masses=np.asarray(test["masses"]), lengths=np.asarray(test["lengths"]),
                example_idx=None)


def _run_id(run_dir):
    """Cache-key name of a run: its path below outputs/ with '/' -> '_' (e.g. 2026-10-08_10-50-50)."""
    parts = Path(run_dir).resolve().parts
    parts = parts[parts.index("outputs") + 1:] if "outputs" in parts else parts[-2:]
    return "_".join(parts)


_CACHE_SCALARS = {"t_train": float, "n": int, "label": str, "hamiltonian": bool, "use_encoder": bool}


def _cache_load(f):
    d = np.load(f, allow_pickle=True)
    res = {k: (None if d[k].dtype == object and d[k].ndim == 0 and d[k].item() is None else d[k]) for k in d.files}
    for k, typ in _CACHE_SCALARS.items():
        res[k] = typ(res[k])
    res["example_idx"] = None
    return res


def _cache_is_stale(res, test, ts):
    """Reason a cached result cannot be used for this test set / rollout grid, or None."""
    if res["n"] != test["n"] or not np.array_equal(res["hidden_joints"], np.asarray(test["hidden"])):
        return "was evaluated with a different size / hidden joints"
    if res["ts"].shape != np.asarray(ts).shape or not np.allclose(res["ts"], np.asarray(ts)):
        return "was evaluated on a different rollout grid"
    if not (np.allclose(res["masses"], np.asarray(test["masses"])) and np.allclose(res["lengths"], np.asarray(test["lengths"]))
            and np.allclose(res["ys_true"][:, 0], np.asarray(test["y0s"]))):
        return "was evaluated on a different test set (ICs / masses / lengths differ)"
    return None


_POOL_KEYS = ("err_full", "err_obs", "err_hid", "err_full_mse", "H_pred", "H_true", "energy_err",
              "ys_true", "ys_pred", "masses", "lengths")


def _pool_seeds(per_seed):
    """
    Results of one label's seeds (same test set) -> one result: per-trajectory arrays stacked
    along the sample axis (seed-major: rows [0, N) are seed 0, [N, 2N) seed 1, ...), so the
    statistics run over trajectories x seeds. Scalars come from the first seed.
    """
    res = dict(per_seed[0])
    if len(per_seed) > 1:
        for k in _POOL_KEYS:
            vals = [r[k] for r in per_seed]
            res[k] = None if vals[0] is None else np.concatenate(vals, axis=0)
    res["n_seeds"] = len(per_seed)
    res["n_samples"] = int(per_seed[0]["err_full"].shape[0])
    return res


def evaluate_many(runs, n_samples=50, horizon_factor=5, seed=42, params_mode="auto", rtol=1e-5, atol=1e-7,
                  example="median", example_at="train", example_ref=None, cache_dir=None,
                  max_steps=4096, true_max_steps=None):
    """
    Evaluate every run in `runs` ({label: run_dir, RunHandle, or a LIST of run dirs = the
    label's model seeds}) on ONE shared test set drawn from the first run's config (same ICs,
    masses and lengths for all models; every run must be trained at that size with those
    hidden joints and the same training horizon). Returns {label: result}; a label with
    several seeds gets one result whose per-trajectory arrays are pooled over the seeds
    (seed-major, `n_seeds` x `n_samples` rows), so every statistic and band runs over
    trajectories x seeds, as in the lattice figures.
    The snapshot example (`example_idx`, the SAME sample in every result) is the sample whose
    error is the median ("median"), or "best" / "worst", or an int index; it is chosen among
    the first `n_samples` rows (the first seed's block, so the index is valid for every model),
    ranked by the first seed of the reference model `example_ref` (a label of `runs`), or by
    the mean over all models' first seeds when example_ref is None. The per-sample error is
    err_full averaged over the training horizon (example_at="train") or taken at the end of
    the rollout ("end").
    cache_dir: results are stored there as .npz per run dir, keyed by run, n_samples,
    horizon_factor, params_mode and seed, and reused on the next call; a cached file whose
    test set (ICs, masses, lengths), size / hidden joints or rollout grid no longer matches
    is re-evaluated. The example index is recomputed from the (cached) errors. In double
    precision (jax_enable_x64 on) the file names end in "_x64", so both precisions keep their
    own cache. Note the random draws depend on the precision: the x64 test set is another
    sample of the same distribution, not the single-precision one in float64.
    max_steps / true_max_steps: solver step limits of the model / true rollouts (see evaluate).
    """
    handles = {}
    for lab, entry in runs.items():
        handles[lab] = [entry] if isinstance(entry, RunHandle) else [load_run(d, label=lab) for d in as_run_dirs(entry)]
        if not handles[lab]:
            raise ValueError(f"{lab!r}: no run directories given")
        for r in handles[lab]:
            r.label = lab
    ref = next(iter(handles.values()))[0]
    test = make_test_set(ref, n_samples=n_samples, seed=seed, params_mode=params_mode)
    for hs in handles.values():
        for r in hs:
            if abs(r.t_train - ref.t_train) > 1e-9 or r.T_train_steps != ref.T_train_steps:
                raise ValueError(f"{r.label} ({r.run_dir.name}): training horizon {r.t_train:.3f} s / {r.T_train_steps} steps "
                                 f"differs from {ref.label}'s ({ref.t_train:.3f} s / {ref.T_train_steps}); the shared rollout grid needs them equal")
    ts = jnp.linspace(0.0, horizon_factor * ref.t_train, horizon_factor * (ref.T_train_steps - 1) + 1)
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"precision: {'double (float64)' if jax.config.jax_enable_x64 else 'single (float32)'} | "
          f"solver step limit: models {int(max_steps)}, true system {'from the run config' if true_max_steps is None else int(true_max_steps)}")
    results, ys_true = {}, None
    for lab, hs in handles.items():
        per_seed = []
        for r in hs:
            f = (cache_dir / f"{_run_id(r.run_dir)}__N{n_samples}_h{horizon_factor}_{params_mode}_seed{seed}{_precision_tag()}.npz"
                 if cache_dir is not None else None)
            res = None
            if f is not None and f.exists():
                res = _cache_load(f)
                why = _cache_is_stale(res, test, ts)
                if why is not None:
                    print(f"cache {f.name} {why}; re-evaluating")
                    f.unlink(); res = None
                else:
                    res["label"] = lab
            if res is None:
                res = evaluate(r, test, horizon_factor=horizon_factor, rtol=rtol, atol=atol, ys_true=ys_true, ts=ts,
                               max_steps=max_steps, true_max_steps=true_max_steps)
                if f is not None:
                    np.savez(f, **{k: (np.array(None, dtype=object) if v is None else v) for k, v in res.items()})
            ys_true = jnp.asarray(res["ys_true"])            # integrated once, reused by every run
            per_seed.append(res)
            print(f"{describe(r)} [{r.run_dir.name}] -> error at {ref.t_train:.2f} s: median "
                  f"{np.median(res['err_full'][:, ref.T_train_steps - 1]):.3e}, at {float(ts[-1]):.2f} s: {np.median(res['err_full'][:, -1]):.3e}")
        results[lab] = _pool_seeds(per_seed)
        results[lab]["run_dirs"] = [str(r.run_dir) for r in hs]
    # Shared example sample, within the first seed's block (valid for every model)
    if isinstance(example, int):
        idx = int(example)
    else:
        T_tr = ref.T_train_steps
        def per_sample(res):
            e = res["err_full"][:res["n_samples"]]
            return e[:, :T_tr].mean(1) if example_at == "train" else e[:, -1]
        if example_ref is not None:
            if example_ref not in results:
                raise KeyError(f"example_ref={example_ref!r} is not one of the run labels {list(results)}")
            v = per_sample(results[example_ref])
        else:
            v = np.mean([per_sample(res) for res in results.values()], axis=0)
        order = np.argsort(v)
        idx = int({"best": order[0], "worst": order[-1], "median": order[len(order) // 2]}[example])
    for res in results.values():
        res["example_idx"] = idx
    basis = f"{example_ref}'s" if example_ref is not None else "the models' mean"
    print(f"snapshot example: sample {idx} ({example} of {basis} {example_at} error, first seed), masses "
          f"{np.round(test['masses'][idx], 2).tolist()}, lengths {np.round(test['lengths'][idx], 2).tolist()}")
    return results


def _plot_error_part(results, key, ylabel, stat="median", band=(10, 90), ax=None, ymin=None, horizon_text=True, fontsize=14,
                     spread="band", floor=None):
    """One error panel for `key`: a result array name ("err_obs" / "err_hid", (N, T)) or a function
    result -> (N, T) array. `stat` over the test trajectories (x seeds) vs time, log y, colours per label.
    spread="band": the `band` percentiles shaded around a solid line for every model. spread="max": no band; the
    centre line is solid for EVERY model and the maximum over the test trajectories x seeds at each time
    is drawn dotted in the same colour. Results without the array (fully observed) are skipped;
    `floor` clips small values (energy panels)."""
    if spread not in ("band", "max"):
        raise ValueError(f"spread must be 'band' or 'max', got {spread!r}")
    get = key if callable(key) else (lambda r: r.get(key))
    results = {lab: r for lab, r in results.items() if r is not None and get(r) is not None}
    for lab, r in results.items():
        arr = np.asarray(get(r)) if floor is None else np.maximum(np.asarray(get(r)), floor)
        m, lo, hi = summarize_t(arr, stat, band)
        if spread == "band":
            ax.plot(r["ts"], m, color=label_color(lab), lw=1.8, ls="-", label=lab)
            ax.fill_between(r["ts"], lo, hi, color=label_color(lab), alpha=0.18, lw=0)
        else:
            ax.plot(r["ts"], m, color=label_color(lab), lw=2.5, ls="-", label=lab)
            ax.plot(r["ts"], arr.max(axis=0), color=label_color(lab), lw=2.0, ls=":")
    if results:
        r = next(iter(results.values()))
        ax.axvline(r["t_train"], color="k", lw=0.9, ls=":", alpha=0.6)
        if horizon_text:
            ax.text(r["t_train"], 0.97, " Training horizon", fontsize=10, va="top", color="0.3",
                    transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("time", fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    ax.grid(True, alpha=0.3)
    return ax


def plot_error_panels(results, quantities=("error",), stat="median", band=(10, 90), figsize=None, suptitle=None,
                      ymin=1e-6, ymin_rollout=None, legend_fontsize=12, panel_width=4.0, height=3.6, fontsize=14,
                      legend_rows=1, legend_height=0.09, horizon_text=True, split=True, sharey_rollout=False,
                      spread="band", **lattice_kwargs):
    """
    Figure 2 of the pendulum. With split=True (default) the rollout error is shown in TWO panels,
    followed by the energy views in `quantities`:
      1) normalised rollout error over the OBSERVED joints  (err_obs),
      2) normalised rollout error over the UNOBSERVED joints (err_hid),
      3...) the lattice's plot_energy for each entry of `quantities` (default: relative error vs the true energy).
    Each curve is `stat` (median) over the test trajectories x seeds of the per-column-normalised squared
    error, averaged over that group's state columns (angles and momenta), with the `band` percentiles
    shaded. For learned ICs the unobserved error is measured in the true coordinates, so it contains
    any constant offset / mirror of the model's own hidden coordinate.
    ymin / ymin_rollout: lower y-limits of the energy / the two rollout panels (None = automatic);
    sharey_rollout=True gives the two rollout panels the same y-range. One legend below the panels
    (legend_rows, legend_height as in the lattice figure). figsize None = (panel_width x panels, height).
    spread: how the spread over the test trajectories x seeds is shown. "band" = the `band` percentiles
    shaded around a solid line. "max" = no band: `stat` as a solid line for
    every model and the MAXIMUM over the test trajectories x seeds at each time as a dotted line of the
    same colour, in all panels; the legend gets a "median" / "maximum" key. The maximum is set by the
    single worst trajectory, so it grows with the number of test trajectories and seeds.
    split=False draws the lattice's two-panel figure instead (full-state rollout error + energy); only
    then are the lattice-only options (inset, ybreak) accepted, via **lattice_kwargs (band only).
    """
    if not split:
        if spread != "band":
            raise ValueError("spread='max' needs split=True (the lattice figure only draws bands)")
        return _lattice_plot_error_panels(results, quantities=quantities, stat=stat, band=band, figsize=figsize,
                                          suptitle=suptitle, ymin=ymin, ymin_rollout=ymin_rollout,
                                          legend_fontsize=legend_fontsize, panel_width=panel_width, height=height,
                                          fontsize=fontsize, legend_rows=legend_rows, legend_height=legend_height,
                                          horizon_text=horizon_text, **lattice_kwargs)
    if lattice_kwargs:
        raise TypeError(f"{sorted(lattice_kwargs)} are only available with split=False (the lattice figure)")
    results = {lab: r for lab, r in results.items() if r is not None}
    if not any(r.get("err_hid") is not None for r in results.values()):
        raise ValueError("no result has an unobserved joint (err_hid is None); use split=False")
    n = 2 + len(quantities)
    fig, axes = plt.subplots(1, n, figsize=figsize or (panel_width * n, height), squeeze=False)
    axes = axes[0]
    _plot_error_part(results, "err_obs", "NMSE, observed", stat=stat, band=band, ax=axes[0],
                     ymin=ymin_rollout, horizon_text=horizon_text, fontsize=fontsize, spread=spread)
    _plot_error_part(results, "err_hid", "NMSE, hidden", stat=stat, band=band, ax=axes[1],
                     ymin=ymin_rollout, horizon_text=False, fontsize=fontsize, spread=spread)
    if sharey_rollout:
        lo = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0]); hi = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
        axes[0].set_ylim(lo, hi); axes[1].set_ylim(lo, hi)
    for k, quantity in enumerate(quantities):
        if spread == "band":
            plot_energy(results, quantity, stat=stat, band=band, ax=axes[2 + k], legend=False, ymin=ymin, horizon_text=False)
        else:               # same quantity and label as plot_energy, drawn as median + maximum
            _plot_error_part(results, lambda r, q=quantity: _energy_quantity(r, q), _ENERGY_LABELS[quantity][0], stat=stat,
                             band=band, ax=axes[2 + k], ymin=ymin, horizon_text=False, fontsize=fontsize, spread=spread,
                             floor=1e-12)
        axes[2 + k].xaxis.label.set_fontsize(fontsize)
        axes[2 + k].yaxis.label.set_fontsize(fontsize)
    handles, labels = axes[0].get_legend_handles_labels()
    if spread == "max":
        handles += [plt.Line2D([], [], color="k", lw=1.8, ls="-"), plt.Line2D([], [], color="k", lw=1.2, ls=":")]
        labels += [stat, "maximum"]
    ncol = int(np.ceil(len(labels) / max(1, int(legend_rows))))
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=legend_fontsize,
               bbox_to_anchor=(0.5, -0.12))
    if suptitle:
        fig.suptitle(suptitle, fontsize=fontsize)
    fig.tight_layout(rect=(0, legend_height, 1, 1))     # leave room for the legend strip
    return fig


def summary_table(results, stat="median", band=(10, 90), prec=2):
    """One line per model: normalised error and relative energy error at the end of the training
    horizon and at the end of the rollout (centre [band] over the test trajectories)."""
    def fmt(x):
        c, lo, hi = summarize(x, stat, band)
        return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]"
    ref = next(iter(results.values()))
    k_tr = int(round(ref["t_train"] / (ref["ts"][1] - ref["ts"][0])))
    print(f"{'model':28s} | {'error @ t_train':34s} | {'error @ end':34s} | {'energy err @ end':34s}")
    for lab, r in results.items():
        name = lab + (f" (x{r['n_seeds']} seeds)" if r.get("n_seeds", 1) > 1 else "")
        print(f"{name:28s} | {fmt(r['err_full'][:, k_tr]):34s} | {fmt(r['err_full'][:, -1]):34s} | {fmt(r['energy_err'][:, -1]):34s}")


def obs_hid_table(results, labels=None, horizons=((0.0, 1.0), (0.0, 5.0)), mode="window", stat="median", band=(10, 90),
                  show_band=False, fmt="markdown", prec=2, caption="", label="tab:pendulum-obs-hid-table"):
    """
    Error table split into observed and unobserved joints: one row per run label (e.g. the six
    "<method> (true ICs)" / "<method> (learned ICs)" entries of RUNS; `labels` picks rows and order),
    and for every horizon two columns, the normalised error over the OBSERVED state columns
    (err_obs) and over the UNOBSERVED (hidden-joint) columns (err_hid). The cell is the centre
    (`stat`: median or mean) over all test trajectories x seeds, averaged over the time steps in
    [t0, t1] (mode="window") or taken at the step nearest t1 (mode="at"); show_band appends
    [low, high] (the `band` percentiles for the median, mean -+ std for the mean). A horizon
    beyond the rollout is clipped to it. A result without hidden joints prints "--".
    NOTE for learned ICs: the unobserved error is measured in the true coordinates, so it includes
    any offset / mirror of the model's own hidden coordinates (the non-uniqueness of the hidden
    state), not only prediction error; the observed error is unaffected by that.
    fmt "latex" gives the table environment with a two-level header; "markdown" a flat table.
    """
    results = {lab: r for lab, r in results.items() if r is not None}
    labels = list(labels) if labels is not None else list(results)
    t_end = float(max(np.asarray(r["ts"])[-1] for r in results.values()))
    if any(t1 > t_end + 1e-9 for _, t1 in horizons):
        print(f"note: horizons clipped to the evaluated rollout length t_end = {t_end:g} s")
    horizons = [(float(t0), min(float(t1), t_end)) for t0, t1 in horizons]

    def cell(lab, key, t0, t1):
        r = results.get(lab)
        if r is None or r.get(key) is None:
            return "--"
        e, ts = np.asarray(r[key]), np.asarray(r["ts"])
        if mode == "at":
            v = e[:, int(np.argmin(np.abs(ts - t1)))]
        else:
            m = (ts >= t0 - 1e-9) & (ts <= t1 + 1e-9)
            v = e[:, m].mean(1)
        c, lo, hi = summarize(v, stat, band)
        return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]" if show_band else f"{c:.{prec}e}"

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


def solver_sensitivity_table(results_by_setting, labels=None, t=None, mode="at", stat="median", band=(10, 90),
                             show_band=False, fmt="markdown", prec=2, caption="", label="tab:pendulum-solver-sensitivity"):
    """
    Sensitivity of the errors to the solver settings of the MODEL rollouts: one row per run label, and
    three column groups, the normalised error over the OBSERVED state columns (err_obs), over the
    UNOBSERVED (hidden-joint) columns (err_hid) and the relative energy error (energy_err,
    |H(y_pred) - H(y_true)| / |H(y_true)| with the TRUE Hamiltonian), each with one column per setting.
    results_by_setting: {column heading: results}, in the order of the columns, where every `results`
    is the output of evaluate_many for the SAME runs, test set and rollout length and only the solver
    tolerance differs, e.g. {"rtol = 1e-5": results, "rtol = 1e-8": results_tight}. The headings are
    printed as given (for fmt="latex" they can contain LaTeX).
    The cell is the centre (`stat`: median or mean) over all test trajectories x seeds, taken at the
    time step nearest t (mode="at"; t=None = the end of the rollout) or averaged over the time steps
    in t = (t0, t1) (mode="window"; t=None = the whole rollout). show_band appends [low, high].
    A result without hidden joints prints "--".
    fmt "latex" gives the table environment with a two-level header; "markdown" a flat table.
    """
    settings = list(results_by_setting)
    first = {lab: r for lab, r in results_by_setting[settings[0]].items() if r is not None}
    labels = list(labels) if labels is not None else list(first)
    for sname in settings[1:]:
        for lab in labels:
            a, b = first.get(lab), results_by_setting[sname].get(lab)
            if a is None or b is None:
                continue
            if a["ys_true"].shape != b["ys_true"].shape or not np.allclose(a["ys_true"][:, 0], b["ys_true"][:, 0]):
                raise ValueError(f"{lab}: the settings {settings[0]!r} and {sname!r} were not evaluated on the same test "
                                 f"set (different number of rows or different initial conditions)")
    ts = np.asarray(next(iter(first.values()))["ts"])

    def cell(sname, lab, key):
        r = results_by_setting[sname].get(lab)
        if r is None or r.get(key) is None:
            return "--"
        e = np.asarray(r[key])
        if mode == "at":
            v = e[:, int(np.argmin(np.abs(ts - (ts[-1] if t is None else float(t)))))]
        else:
            t0, t1 = (ts[0], ts[-1]) if t is None else t
            v = e[:, (ts >= t0 - 1e-9) & (ts <= t1 + 1e-9)].mean(1)
        c, lo, hi = summarize(v, stat, band)
        return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]" if show_band else f"{c:.{prec}e}"

    groups = (("Observed", "err_obs"), ("Unobserved", "err_hid"), ("Energy error", "energy_err"))
    rows = [[lab] + [cell(sname, lab, key) for (_, key) in groups for sname in settings] for lab in labels]
    ns = len(settings)
    if fmt == "latex":
        head1 = " & ".join(f"\\multicolumn{{{ns}}}{{c}}{{{g}}}" for g, _ in groups)
        rules = " ".join(f"\\cmidrule(lr){{{2 + k * ns}-{1 + (k + 1) * ns}}}" for k in range(len(groups)))
        head2 = " & ".join(sname for _ in groups for sname in settings)
        body = "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in row) + " \\\\" for row in rows)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption}}}\n"
                + "\\begin{tabular}{l" + "c" * (ns * len(groups)) + "}\n\\toprule\n"
                + f"& {head1} \\\\\n{rules}\nModel & {head2} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
                + f"\\label{{{label}}}\n\\end{{table}}")
    header = ["Model"] + [f"{g}, {sname}" for g, _ in groups for sname in settings]
    return "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows)


_SEED_COLORS = ("tech_blue", "burnt_peach", "fresh_sky", "light_caramel", "red_ochre", "steel_blue",
                "apricot_cream", "sapphire_sky", "toasted_almond_dark", "baby_blue")


def _seed_blocks(res):
    """[(seed name, row slice)] of a pooled result (seed-major rows, n_samples per seed)."""
    N, S = int(res.get("n_samples", res["ys_pred"].shape[0])), int(res.get("n_seeds", 1))
    dirs = res.get("run_dirs") or [f"seed_{k}" for k in range(S)]
    return [(Path(str(dirs[k])).name.replace("_", " "), slice(k * N, (k + 1) * N)) for k in range(S)]


def _true_block(res, rows):
    """True trajectories matching one seed's rows: ys_true is stored per seed (S*N rows, single-size
    results) or once (N rows, size-transfer results; the test set is the same for every seed)."""
    yt = res["ys_true"]
    return yt[rows] if yt.shape[0] == res["ys_pred"].shape[0] else yt


def hidden_ic_fit(res):
    """
    Per model seed and hidden coordinate, the affine fit  learned = a * true + b  of the hidden
    initial values over the test trajectories, with the correlation: a ~ 1, b ~ 0 = the true
    coordinates; b != 0 a constant offset; a ~ -1 a mirrored coordinate; low |corr| = the hidden
    state is not recovered. Returns a list of dicts (seed, joint, coord, corr, a, b).
    """
    n, out = res["n"], []
    for seed, rows in _seed_blocks(res):
        for j in np.asarray(res["hidden_joints"], dtype=int):
            for coord, col in (("theta", j), ("p", n + j)):
                t, e = _true_block(res, rows)[:, 0, col], res["ys_pred"][rows, 0, col]
                a, b = np.polyfit(t, e, 1) if np.std(t) > 0 else (np.nan, np.nan)
                corr = float(np.corrcoef(t, e)[0, 1]) if np.std(t) > 0 and np.std(e) > 0 else np.nan
                out.append(dict(seed=seed, joint=int(j), coord=coord, corr=corr, a=float(a), b=float(b)))
    return out


def _hidden_scatter_panel(ax, res, j, coord, fontsize=12, markersize=22, show_fit=True):
    """One scatter panel: learned vs true initial value of hidden joint j's angle ("theta") or momentum ("p")."""
    n = res["n"]
    col, sym = (j, rf"\theta_{{{j}}}") if coord == "theta" else (n + j, rf"p_{{{j}}}")
    fits = {(f["seed"], f["joint"], f["coord"]): f for f in hidden_ic_fit(res)}
    lo, hi = np.inf, -np.inf
    for k, (seed, rows) in enumerate(_seed_blocks(res)):
        t, e = _true_block(res, rows)[:, 0, col], res["ys_pred"][rows, 0, col]
        f = fits[(seed, int(j), coord)]
        lab = seed + (f": a = {f['a']:.2f}, b = {f['b']:.2f}, r = {f['corr']:.2f}" if show_fit else "")
        ax.scatter(t, e, s=markersize, color=COLOR_PALETTE[_SEED_COLORS[k % len(_SEED_COLORS)]], alpha=0.8,
                   edgecolors="none", label=lab, zorder=3)
        lo, hi = min(lo, t.min(), e.min()), max(hi, t.max(), e.max())
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.3", lw=1.0, ls="--", zorder=2, label="learned = true")
    ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); ax.set_aspect("equal")
    ax.set_xlabel(rf"true ${sym}(0)$", fontsize=fontsize); ax.set_ylabel(rf"learned ${sym}(0)$", fontsize=fontsize)
    ax.grid(True, alpha=0.3)


def _hidden_traj_panel(ax, res, j, coord, sample, fontsize=12, align_initial=False):
    """One time-series panel: hidden joint j's angle or momentum for one test pendulum, truth + every seed.
    align_initial: subtract each seed's offset at t = 0 (prediction minus truth) from its whole curve."""
    n = res["n"]
    col, sym = (j, rf"\theta_{{{j}}}") if coord == "theta" else (n + j, rf"p_{{{j}}}")
    ts = np.asarray(res["ts"])
    true = res["ys_true"][sample, :, col]
    for k, (seed, rows) in enumerate(_seed_blocks(res)):
        pred = res["ys_pred"][rows][sample, :, col]
        if align_initial:
            pred = pred - (pred[0] - true[0])
        ax.plot(ts, pred, color=COLOR_PALETTE[_SEED_COLORS[k % len(_SEED_COLORS)]], lw=1.6, label=seed)
    ax.plot(ts, true, color="k", lw=1.4, ls="--", label="true")
    ax.axvline(res["t_train"], color="k", lw=0.9, ls=":", alpha=0.6)
    ax.set_ylabel(rf"${sym}$", fontsize=fontsize); ax.grid(True, alpha=0.3)


def plot_hidden_ic_scatter(res, title=None, panel=3.4, fontsize=12, legend_fontsize=9, markersize=22, show_fit=True,
                           legend_y=-0.2):
    """
    Learned vs true INITIAL value of every hidden coordinate over all test trajectories, one colour
    per model seed, with the diagonal (learned = true). One row per hidden joint, two columns:
    hidden angle and hidden momentum. A seed in the true coordinates lies on the diagonal; a
    constant offset is a parallel line; a mirror has slope -1; a diffuse cloud means the hidden
    variable is not the true one. show_fit adds each seed's affine fit (a, b) and correlation to
    the legend, which hangs below each panel (legend_y, in axes units; more negative = lower).
    res: one pooled result of a learned-IC run (e.g. results["GNHODE (learned ICs)"]).
    """
    hid = np.asarray(res["hidden_joints"], dtype=int)
    if hid.size == 0:
        raise ValueError("this result has no hidden joints")
    fig, axes = plt.subplots(len(hid), 2, figsize=(2 * panel, len(hid) * panel * 0.95), squeeze=False)
    for ri, j in enumerate(hid):
        for ci, coord in enumerate(("theta", "p")):
            _hidden_scatter_panel(axes[ri, ci], res, int(j), coord, fontsize=fontsize, markersize=markersize, show_fit=show_fit)
    if title:
        fig.suptitle(title, fontsize=fontsize + 1)
    fig.tight_layout()
    # Legends are added AFTER the layout, hanging below each panel (below the x label), so they
    # neither cover the points nor shrink the axes; savefig(bbox_inches="tight") keeps them.
    for ax in axes.ravel():
        ax.legend(fontsize=legend_fontsize, loc="upper center", bbox_to_anchor=(0.5, legend_y), frameon=False)
    return fig


def plot_hidden_trajectory(res, sample=None, title=None, figsize=None, fontsize=12, legend_fontsize=10,
                           align_initial=False):
    """
    The hidden joint(s) of ONE test pendulum over the whole rollout: true angle and momentum
    (black, dashed) and the prediction of every model seed (one colour per seed). Two columns
    (angle, momentum), one row per hidden joint; the training horizon is the dotted vertical line.
    A constant vertical shift between a seed's curve and the truth is an offset of the model's
    hidden coordinate, not a prediction error. sample: test-trajectory index within a seed's
    block (default: the result's example_idx).
    align_initial=True removes that shift: each seed's curve (angle and momentum separately) is
    moved by its difference to the truth at t = 0, so every curve starts at the true initial
    value and only the SHAPE over time is compared.
    """
    hid = np.asarray(res["hidden_joints"], dtype=int)
    if hid.size == 0:
        raise ValueError("this result has no hidden joints")
    i = int(res["example_idx"] if sample is None else sample)
    fig, axes = plt.subplots(len(hid), 2, figsize=figsize or (10, 3.2 * len(hid)), squeeze=False, sharex=True)
    for ri, j in enumerate(hid):
        for ci, (coord, name) in enumerate((("theta", "hidden angle"), ("p", "hidden momentum"))):
            ax = axes[ri, ci]
            _hidden_traj_panel(ax, res, int(j), coord, i, fontsize=fontsize, align_initial=align_initial)
            ax.set_title(name, fontsize=fontsize)
            if ri == len(hid) - 1:
                ax.set_xlabel("time [s]", fontsize=fontsize)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=legend_fontsize, bbox_to_anchor=(0.5, -0.02))
    if title:
        fig.suptitle(title, fontsize=fontsize + 1)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def plot_hidden_trajectory_pair(res, sample=None, joint=None, title=None, figsize=(10, 5.6), fontsize=12,
                                title_fontsize=None, tick_fontsize=None, legend_fontsize=10, legend_rows=2,
                                row_labels=("as predicted", "initial offset removed"), row_label_fontsize=None,
                                suptitle_fontsize=None, legend_height=0.12, legend_y=-0.01, hspace=0.08, wspace=0.22,
                                panel_labels=None, panel_label_fontsize=None, panel_label_xy=(0.03, 0.94),
                                aligned_ylabels=True, ylims=None):
    """
    plot_hidden_trajectory without and with align_initial in ONE 2 x 2 figure, for one hidden joint of
    one test pendulum: columns = hidden angle, hidden momentum; top row = the seeds' predictions as they
    are, bottom row = each seed's curve moved by its difference to the truth at t = 0 (so only the shape
    over time is compared). Truth black dashed, one colour per model seed, training horizon dotted. The
    time axis is shared (tick numbers and "time [s]" on the bottom row only).
    sample: test-trajectory index within a seed's block (default: the result's example_idx);
    joint: the hidden joint to show (default: the first hidden joint).
    Font sizes, each adjustable on its own: fontsize = axis labels; title_fontsize = the column titles
    (default fontsize); tick_fontsize = the axis numbers (default fontsize - 1); legend_fontsize;
    row_label_fontsize = the row labels at the right edge (default fontsize - 1; row_labels=None = no
    labels); suptitle_fontsize = `title` above the figure (default fontsize + 1).
    Legend below the panels in legend_rows rows, read row by row; legend_height = fraction of the figure
    height reserved for it, legend_y = its vertical position (figure fraction).
    hspace / wspace: gap between the two rows / the two columns, as a fraction of a panel's height /
    width (matplotlib's subplots_adjust). The rows share the time axis, so hspace can be small; wspace
    must leave room for the right column's y-label and tick numbers. None = matplotlib's tight layout.
    panel_labels: None = none; True = "(a)", "(b)", "(c)", "(d)" row by row (top row left to right, then
    the bottom row); or a list of four texts. Bold, at panel_label_xy (axes fractions, default the upper
    left corner) on a light background; size panel_label_fontsize (default fontsize).
    aligned_ylabels: y-axis labels of the BOTTOM row. True = "theta_j - delta_theta" and "p_j - delta_p",
    showing that a constant has been subtracted; False = the same labels as the top row; or a pair of
    two label strings of your own (angle, momentum), e.g. (r"$\\theta_1 - \\delta_\\theta$", r"$p_1 - \\delta_p$").
    ylims: y-limits of INDIVIDUAL panels, only for the ones listed: a dict {panel: (low, high)}, where
    panel is the panel's letter ("a", "b", "c", "d" or "(a)"; counted row by row as for panel_labels,
    whether or not the labels are drawn) or its number (0 = first panel). Use None for a side that
    should stay automatic, e.g. {"a": (None, 0.9), "d": (-3.0, 3.5)}. Panels not listed keep their
    automatic limits.
    """
    hid = np.asarray(res["hidden_joints"], dtype=int)
    if hid.size == 0:
        raise ValueError("this result has no hidden joints")
    j = int(hid[0] if joint is None else joint)
    if j not in hid:
        raise ValueError(f"joint {j} is not hidden in this result (hidden joints: {hid.tolist()})")
    i = int(res["example_idx"] if sample is None else sample)
    title_fontsize = fontsize if title_fontsize is None else title_fontsize
    tick_fontsize = fontsize - 1 if tick_fontsize is None else tick_fontsize
    row_label_fontsize = fontsize - 1 if row_label_fontsize is None else row_label_fontsize
    suptitle_fontsize = fontsize + 1 if suptitle_fontsize is None else suptitle_fontsize

    fig, axes = plt.subplots(2, 2, figsize=figsize, squeeze=False, sharex=True)
    for ri, align in enumerate((False, True)):
        for ci, (coord, name) in enumerate((("theta", "hidden angle"), ("p", "hidden momentum"))):
            ax = axes[ri, ci]
            _hidden_traj_panel(ax, res, j, coord, i, fontsize=fontsize, align_initial=align)
            ax.tick_params(axis="both", which="both", labelsize=tick_fontsize)
            #if ri == 0:
                #ax.set_title(name, fontsize=title_fontsize)
            if ri == 1:
                ax.set_xlabel("time", fontsize=fontsize)
                if aligned_ylabels is True:
                    ax.set_ylabel(rf"$\theta_{{{j}}} - \delta_\theta$" if coord == "theta" else rf"$p_{{{j}}} - \delta_p$",
                                  fontsize=fontsize)
                elif aligned_ylabels:
                    ax.set_ylabel(aligned_ylabels[ci], fontsize=fontsize)
        if row_labels is not None:
            axes[ri, 1].text(1.02, 0.5, row_labels[ri], transform=axes[ri, 1].transAxes, rotation=270,
                             ha="left", va="center", fontsize=row_label_fontsize)
    for key, lim in (ylims or {}).items():
        k = key if isinstance(key, int) else ord(str(key).strip("() ").lower()) - 97
        if not 0 <= k < 4:
            raise ValueError(f"ylims: no panel {key!r} in a figure with 4 panels")
        axes[k // 2, k % 2].set_ylim(*lim)
    if panel_labels:
        texts = [f"({chr(97 + k)})" for k in range(4)] if panel_labels is True else list(panel_labels)
        if len(texts) != 4:
            raise ValueError(f"panel_labels has {len(texts)} entries, the figure has 4 panels")
        for k, text in enumerate(texts):
            ax = axes[k // 2, k % 2]
            ax.text(panel_label_xy[0], panel_label_xy[1], text, transform=ax.transAxes, ha="left", va="top",
                    fontsize=fontsize if panel_label_fontsize is None else panel_label_fontsize, fontweight="bold",
                    zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    rows = max(1, int(legend_rows))
    ncol = int(np.ceil(len(labels) / rows))
    order = [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(labels)]   # matplotlib fills column by column
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", ncol=ncol, frameon=False,
               fontsize=legend_fontsize, bbox_to_anchor=(0.5, legend_y))
    if title:
        fig.suptitle(title, fontsize=suptitle_fontsize)
    fig.tight_layout(rect=(0, legend_height, 1, 1))
    if hspace is not None or wspace is not None:
        fig.subplots_adjust(hspace=hspace, wspace=wspace)
    for ci in range(2):                      # the two y-labels of a column at the same horizontal position
        fig.align_ylabels(list(axes[:, ci]))
    return fig


def _trajectory_gradients(H_fn, ys):
    """Gradient of the scalar function H_fn(y) at every state of ys (T, 2n) -> (dH/dtheta (T, n), dH/dp (T, n)) as numpy."""
    g = np.asarray(jax.jit(jax.vmap(jax.grad(H_fn)))(jnp.asarray(ys)))
    n = g.shape[1] // 2
    return g[:, :n], g[:, n:]


def hamiltonian_gradients(res, sample=None):
    """
    Gradients of the Hamiltonian along ONE test trajectory of a pooled result of a Hamiltonian model
    (e.g. results["GNHODE (learned ICs)"]), with no mixing of coordinates:
      true:    the TRUE Hamiltonian differentiated at the TRUE state, along the true trajectory;
      learned: for every model seed, that seed's LEARNED Hamiltonian differentiated at the seed's OWN
               predicted state, along its own rollout (the cached ys_pred; nothing is integrated again).
    By Hamilton's equations dH/dp_j is the angular velocity of joint j and dH/dtheta_j is minus the rate
    of change of its momentum, so equal gradients mean equal motion, whatever constant offset the
    seed's hidden momentum carries. Because each seed is evaluated on its own rollout, the curves also
    contain the rollout error that builds up over time.
    The seeds' checkpoints are loaded from res["run_dirs"]. sample: test-trajectory index within a
    seed's block (default: the result's example_idx).
    Returns dict(ts, t_train, n, hidden_joints, sample, seeds [names], true = (dH/dtheta, dH/dp),
    learned = [(dH/dtheta, dH/dp) per seed]); every array is (T, n).
    """
    if not res.get("hamiltonian", False):
        raise ValueError("this result is not from a Hamiltonian model (no learned H to differentiate)")
    n = int(res["n"])
    i = int(res["example_idx"] if sample is None else sample)
    seeds = _seed_blocks(res)
    run_dirs = res.get("run_dirs")
    if not run_dirs or len(run_dirs) != len(seeds):
        raise ValueError("the result has no run_dirs for its seeds (use a result of evaluate_many)")
    masses, lengths = jnp.asarray(res["masses"][i]), jnp.asarray(res["lengths"][i])      # this test pendulum's own parameters
    learned, params = [], None
    for (_, rows), run_dir in zip(seeds, run_dirs):
        run = load_run(run_dir)
        if params is None:
            params = PendulumSystemParams(masses=masses, lengths=lengths, gravity=jnp.asarray(float(run.cfg.data.gravity)),
                                          connectivity=build_pendulum_connectivity(n_nodes=n))
        dynamics = getattr(run.model, "dynamics", run.model)       # LearnedICModelWrapper -> the Hamiltonian network
        learned.append(_trajectory_gradients(lambda y, m=dynamics: m(y, params), res["ys_pred"][rows][i]))
    true = _trajectory_gradients(lambda y: true_hamiltonian(y[:n, None], y[n:, None], params), _true_block(res, seeds[0][1])[i])
    return dict(ts=np.asarray(res["ts"]), t_train=res["t_train"], n=n, hidden_joints=np.asarray(res["hidden_joints"], dtype=int),
                sample=i, seeds=[name for name, _ in seeds], true=true, learned=learned)


def plot_hamiltonian_gradients(grads, joints=None, wrt=("p", "theta"), wrt_in_columns=False, title=None, figsize=None,
                               panel=(4.2, 2.6), fontsize=12, title_fontsize=None, tick_fontsize=None, legend_fontsize=10,
                               legend_rows=2, suptitle_fontsize=None, legend_height=0.12, legend_y=-0.01, hspace=0.08,
                               wspace=0.28, panel_labels=None, column_titles=None, panel_label_fontsize=None,
                               panel_label_xy=(0.03, 0.94), ylims=None):
    """
    The gradients from hamiltonian_gradients vs time: true Hamiltonian at the true state (black, dashed)
    and each seed's learned Hamiltonian at its own state (one colour per seed, as in the hidden-trajectory
    figures); the training horizon is the dotted vertical line.
    joints: the joints to show (default: all); wrt: which gradients, "p" (dH/dp_j = angular velocity)
    and / or "theta" (dH/dtheta_j = minus the momentum's rate of change). Default layout: one COLUMN per
    joint and one ROW per entry of `wrt`; wrt_in_columns=True swaps this (e.g. joints=[1] with the two
    gradients side by side). The time axis is shared within a column.
    Sizes: figsize (default: panel = (width, height) per panel), fontsize = axis labels, title_fontsize
    (column titles, default fontsize), tick_fontsize (axis numbers, default fontsize - 1), legend_fontsize,
    suptitle_fontsize (`title`, default fontsize + 1). Legend below the panels in legend_rows rows
    (legend_height = room reserved, legend_y = position, figure fractions); hspace / wspace = gaps between
    rows / columns as in plot_hidden_trajectory_pair.
    panel_labels: None = none; True = "(a)", "(b)", ... on EVERY panel, row by row (top row left to
    right, then the next row); or a list of strings, one per panel in that order. Bold, inside the
    panel at panel_label_xy (axes fractions, default the upper left corner) on a light background so
    they stay readable over the curves; size panel_label_fontsize (default fontsize).
    column_titles: True / False = show / hide the titles above the columns; None (default) = shown
    unless panel_labels are used (the caption then says what each panel is).
    ylims: y-limits of INDIVIDUAL panels, only for the ones listed: a dict {panel: (low, high)}, where
    panel is the panel's letter ("a", "b", ... or "(a)"; counted row by row as for panel_labels,
    whether or not the labels are drawn) or its number (0 = first panel). Use None for a side that
    should stay automatic, e.g. {"a": (None, 8.0), "e": (-3.0, 3.5)}. Panels not listed keep their
    automatic limits.
    """
    n, hid = grads["n"], set(int(j) for j in grads["hidden_joints"])
    joints = list(range(n)) if joints is None else [int(j) for j in joints]
    wrt = [wrt] if isinstance(wrt, str) else list(wrt)
    if any(w not in ("p", "theta") for w in wrt):
        raise ValueError(f"wrt entries must be 'p' or 'theta', got {wrt}")
    title_fontsize = fontsize if title_fontsize is None else title_fontsize
    tick_fontsize = fontsize - 1 if tick_fontsize is None else tick_fontsize
    suptitle_fontsize = fontsize + 1 if suptitle_fontsize is None else suptitle_fontsize
    n_rows, n_cols = (len(joints), len(wrt)) if wrt_in_columns else (len(wrt), len(joints))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize or (panel[0] * n_cols, panel[1] * n_rows + 0.9),
                             squeeze=False, sharex="col")
    ts = grads["ts"]
    for a, w in enumerate(wrt):
        idx = 1 if w == "p" else 0                         # position in the (dH/dtheta, dH/dp) pairs
        for b, j in enumerate(joints):
            ax = axes[b, a] if wrt_in_columns else axes[a, b]
            for k, seed in enumerate(grads["seeds"]):
                ax.plot(ts, grads["learned"][k][idx][:, j], color=COLOR_PALETTE[_SEED_COLORS[k % len(_SEED_COLORS)]], lw=1.6, label=seed)
            ax.plot(ts, grads["true"][idx][:, j], color="k", lw=1.4, ls="--", label="true")
            ax.axvline(grads["t_train"], color="k", lw=0.9, ls=":", alpha=0.6)
            sym = rf"p_{{{j}}}" if w == "p" else rf"\theta_{{{j}}}"
            ax.set_ylabel(rf"$\partial\mathcal{{H}}/\partial {sym}$", fontsize=fontsize)
            ax.tick_params(axis="both", which="both", labelsize=tick_fontsize); ax.grid(True, alpha=0.3)
    for key, lim in (ylims or {}).items():
        k = key if isinstance(key, int) else ord(str(key).strip("() ").lower()) - 97
        if not 0 <= k < n_rows * n_cols:
            raise ValueError(f"ylims: no panel {key!r} in a figure with {n_rows * n_cols} panels")
        axes[k // n_cols, k % n_cols].set_ylim(*lim)
    if column_titles is None:
        column_titles = not panel_labels
    if panel_labels:
        texts = [f"({chr(97 + k)})" for k in range(n_rows * n_cols)] if panel_labels is True else list(panel_labels)
        if len(texts) != n_rows * n_cols:
            raise ValueError(f"panel_labels has {len(texts)} entries, the figure has {n_rows * n_cols} panels")
        for k, text in enumerate(texts):
            ax = axes[k // n_cols, k % n_cols]
            ax.text(panel_label_xy[0], panel_label_xy[1], text, transform=ax.transAxes, ha="left", va="top",
                    fontsize=fontsize if panel_label_fontsize is None else panel_label_fontsize, fontweight="bold",
                    zorder=10, bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
    for r in range(n_rows):
        for c in range(n_cols):
            if r == 0 and column_titles:
                j = joints[r] if wrt_in_columns else joints[c]
                kind = "hidden" if j in hid else "observed"
                head = (("gradient w.r.t. momentum" if wrt[c] == "p" else "gradient w.r.t. angle") if wrt_in_columns
                        else f"joint {j} ({kind})")
                axes[r, c].set_title(head, fontsize=title_fontsize)
            if r == n_rows - 1:
                axes[r, c].set_xlabel("time [s]", fontsize=fontsize)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    rows = max(1, int(legend_rows))
    ncol = int(np.ceil(len(labels) / rows))
    order = [r * ncol + c for c in range(ncol) for r in range(rows) if r * ncol + c < len(labels)]   # matplotlib fills column by column
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", ncol=ncol, frameon=False,
               fontsize=legend_fontsize, bbox_to_anchor=(0.5, legend_y))
    if title:
        fig.suptitle(title, fontsize=suptitle_fontsize)
    fig.tight_layout(rect=(0, legend_height, 1, 1))
    if hspace is not None or wspace is not None:
        fig.subplots_adjust(hspace=hspace, wspace=wspace)
    for c in range(n_cols):
        fig.align_ylabels(list(axes[:, c]))
    return fig


def _size_row_label(res):
    n = res["n"]
    kind = "trained" if n in res.get("train_sizes", ()) else "not trained"
    return f"n = {n} ({kind}), hidden joint {', '.join(map(str, np.asarray(res['hidden_joints']).tolist()))}"


def plot_size_hidden_ic_scatter(size_results, label, sizes=None, title=None, panel=3.2, fontsize=12, legend_fontsize=9,
                                markersize=22, show_fit=True, legend_y=-0.2, hspace=0.75):
    """
    Size-transfer version of plot_hidden_ic_scatter for ONE model `label`: one ROW per test size
    (its first hidden joint), two columns (hidden angle, hidden momentum); learned vs true initial
    value over that size's test pendulums, one colour per model seed, diagonal = learned = true.
    The row title gives the size, whether it was trained on, and the hidden joint evaluated.
    """
    sizes = [n for n in (sizes if sizes is not None else sorted(size_results))
             if label in size_results[n] and np.asarray(size_results[n][label]["hidden_joints"]).size]
    if not sizes:
        raise ValueError(f"{label!r}: no size with hidden joints in size_results")
    fig, axes = plt.subplots(len(sizes), 2, figsize=(2 * panel, len(sizes) * panel * 1.25), squeeze=False)
    for ri, n in enumerate(sizes):
        res = size_results[n][label]
        j = int(np.asarray(res["hidden_joints"])[0])
        for ci, coord in enumerate(("theta", "p")):
            _hidden_scatter_panel(axes[ri, ci], res, j, coord, fontsize=fontsize, markersize=markersize, show_fit=show_fit)
            axes[ri, ci].set_title(_size_row_label(res), fontsize=fontsize - 1)
    if title:
        fig.suptitle(title, fontsize=fontsize + 1)
    fig.tight_layout()
    fig.subplots_adjust(hspace=hspace, top=(0.95 if title else None))   # room for the legend below every panel (and the title)
    for ax in axes.ravel():
        ax.legend(fontsize=legend_fontsize, loc="upper center", bbox_to_anchor=(0.5, legend_y), frameon=False)
    return fig


def plot_size_hidden_trajectory(size_results, label, sizes=None, sample=None, title=None, figsize=None, fontsize=12,
                                legend_fontsize=10):
    """
    Size-transfer version of plot_hidden_trajectory for ONE model `label`: one ROW per test size,
    two columns (hidden angle, hidden momentum) for one test pendulum of that size over the whole
    rollout: truth (black, dashed) and every model seed. sample: None = each size's shown sample
    (example_idx), an int = that index at every size, or a dict {n: index}.
    """
    sizes = [n for n in (sizes if sizes is not None else sorted(size_results))
             if label in size_results[n] and np.asarray(size_results[n][label]["hidden_joints"]).size]
    if not sizes:
        raise ValueError(f"{label!r}: no size with hidden joints in size_results")
    fig, axes = plt.subplots(len(sizes), 2, figsize=figsize or (10, 2.7 * len(sizes)), squeeze=False, sharex=True)
    for ri, n in enumerate(sizes):
        res = size_results[n][label]
        j = int(np.asarray(res["hidden_joints"])[0])
        i = int(res["example_idx"] if sample is None else (sample.get(n, res["example_idx"]) if isinstance(sample, dict) else sample))
        for ci, (coord, name) in enumerate((("theta", "hidden angle"), ("p", "hidden momentum"))):
            ax = axes[ri, ci]
            _hidden_traj_panel(ax, res, j, coord, i, fontsize=fontsize)
            ax.set_title(f"{name}: {_size_row_label(res)}, sample {i}", fontsize=fontsize - 1)
            if ri == len(sizes) - 1:
                ax.set_xlabel("time [s]", fontsize=fontsize)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes[:, 0]), key=lambda hl: len(hl[1]))
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=legend_fontsize, bbox_to_anchor=(0.5, -0.01))
    if title:
        fig.suptitle(title, fontsize=fontsize + 1)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def size_obs_hid_table(size_results, labels=None, sizes=None, horizon=None, mode="window", stat="median", band=(10, 90),
                       show_band=False, train_sizes=(), fmt="markdown", prec=2, caption="", label="tab:pendulum-size-obs-hid-table"):
    """
    Size-transfer error table split into observed and unobserved joints: one row per model label,
    and for every test size n two columns, the normalised error over the OBSERVED state columns
    (err_obs) and over the UNOBSERVED (hidden-joint) columns (err_hid). The cell is the centre
    (`stat`: median or mean) over all test trajectories x seeds, averaged over horizon=(t0, t1)
    (mode="window") or taken at the step nearest t1 (mode="at"); horizon=None = the whole rollout.
    Sizes in `train_sizes` are marked with *. As in obs_hid_table, the unobserved error of a
    learned-IC model is measured in the true coordinates, so it includes any offset / mirror of
    the model's own hidden coordinates. Needs err_obs / err_hid in the results (evaluate_sizes).
    """
    sizes = list(sizes) if sizes is not None else sorted(size_results)
    labels = list(labels) if labels is not None else list(next(iter(size_results.values())))
    ts = np.asarray(next(iter(size_results[sizes[0]].values()))["ts"])
    t0, t1 = (0.0, float(ts[-1])) if horizon is None else (float(horizon[0]), min(float(horizon[1]), float(ts[-1])))

    def cell(n, lab, key):
        r = size_results.get(n, {}).get(lab)
        if r is None or r.get(key) is None:
            return "--"
        e, t = np.asarray(r[key]), np.asarray(r["ts"])
        v = e[:, int(np.argmin(np.abs(t - t1)))] if mode == "at" else e[:, (t >= t0 - 1e-9) & (t <= t1 + 1e-9)].mean(1)
        c, lo, hi = summarize(v, stat, band)
        return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]" if show_band else f"{c:.{prec}e}"

    cols = (("Observed", "err_obs"), ("Unobserved", "err_hid"))
    rows = [[lab] + [cell(n, lab, key) for n in sizes for (_, key) in cols] for lab in labels]
    note = (f"error over t in [{t0:g}, {t1:g}] s" if mode == "window" else f"error at t = {t1:g} s") + ("; * = trained size" if train_sizes else "")
    star = lambda n: " *" if n in train_sizes else ""
    if fmt == "latex":
        head1 = " & ".join(f"\\multicolumn{{2}}{{c}}{{$n = {n}{'^*' if n in train_sizes else ''}$}}" for n in sizes)
        rules = " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(sizes)))
        head2 = " & ".join(h for _ in sizes for h, _ in cols)
        body = "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in row) + " \\\\" for row in rows)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption or note}}}\n"
                + "\\begin{tabular}{l" + "c" * (2 * len(sizes)) + "}\n\\toprule\n"
                + f"& {head1} \\\\\n{rules}\nModel & {head2} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
                + f"\\label{{{label}}}\n\\end{{table}}")
    header = ["Model"] + [f"n = {n}{star(n)}, {h.lower()}" for n in sizes for h, _ in cols]
    return ("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in rows) + f"\n\n({note})")


def size_horizon_table(size_results, labels=None, sizes=None, horizons=((0.0, 1.0), (0.0, 5.0)), mode="window", stat="median",
                       band=(10, 90), show_band=False, train_sizes=(), fmt="markdown", prec=2, caption="",
                       label="tab:pendulum-size-horizon-table"):
    """
    Size-transfer error table with BOTH splits: one block per model label with one row per test size n,
    and for every horizon two columns, the normalised error over the OBSERVED state columns (err_obs)
    and over the HIDDEN-joint columns (err_hid). The cell is the centre (`stat`: median or mean) over
    all test trajectories x seeds in `size_results` (so over the selected seeds when evaluate_sizes was
    given size_models_sel), averaged over the time steps in [t0, t1] (mode="window") or taken at the
    step nearest t1 (mode="at"); show_band appends [low, high]. A horizon beyond the rollout is clipped
    to it (printed as a note). Sizes in `train_sizes` are marked with *; a size without hidden joints
    prints "--" in the hidden columns. As in obs_hid_table, the hidden error of a learned-IC model is
    measured in the true coordinates, so it includes any offset / mirror of the model's own hidden
    coordinates.
    fmt "markdown": a flat table (the model name on the first row of its block). fmt "latex": booktabs
    table with the model name in a multirow cell over its block (a label "X (Y)" is set on two lines,
    X above Y); the document needs the LaTeX packages booktabs and multirow.
    """
    sizes = list(sizes) if sizes is not None else sorted(size_results)
    labels = list(labels) if labels is not None else list(next(iter(size_results.values())))
    t_end = float(np.asarray(next(iter(size_results[sizes[0]].values()))["ts"])[-1])
    if any(t1 > t_end + 1e-9 for _, t1 in horizons):
        print(f"note: horizons clipped to the evaluated rollout length t_end = {t_end:g} s")
    horizons = [(float(t0), min(float(t1), t_end)) for t0, t1 in horizons]

    def cell(n, lab, key, t0, t1):
        r = size_results.get(n, {}).get(lab)
        if r is None or r.get(key) is None:
            return "--"
        e, t = np.asarray(r[key]), np.asarray(r["ts"])
        v = e[:, int(np.argmin(np.abs(t - t1)))] if mode == "at" else e[:, (t >= t0 - 1e-9) & (t <= t1 + 1e-9)].mean(1)
        c, lo, hi = summarize(v, stat, band)
        return f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]" if show_band else f"{c:.{prec}e}"

    cols = (("Observed", "err_obs"), ("Hidden", "err_hid"))
    blocks = {lab: [[cell(n, lab, key, t0, t1) for (t0, t1) in horizons for (_, key) in cols] for n in sizes] for lab in labels}
    note = ("mean over the horizon" if mode == "window" else "value at the end of the horizon") + ("; * = trained size" if train_sizes else "")
    if fmt == "latex":
        ncol = len(cols)
        head1 = " & ".join(f"\\multicolumn{{{ncol}}}{{c}}{{$t \\in [{t0:g},{t1:g}]$}}" for t0, t1 in horizons)
        rules = " ".join(f"\\cmidrule(lr){{{3 + k * ncol}-{2 + (k + 1) * ncol}}}" for k in range(len(horizons)))
        head2 = " & ".join(h for _ in horizons for h, _ in cols)

        def name(lab):
            if lab.endswith(")") and " (" in lab:
                top, sub = lab[:-1].split(" (", 1)
                return f"\\shortstack[l]{{{top}\\\\{sub}}}"
            return lab

        parts = []
        for lab in labels:
            lines = []
            for k, (n, row) in enumerate(zip(sizes, blocks[lab])):
                first = f"\\multirow{{{len(sizes)}}}{{*}}{{{name(lab)}}}" if k == 0 else ""
                n_txt = f"${n}^*$" if n in train_sizes else f"${n}$"
                lines.append(" & ".join([first, n_txt] + [c.replace("[", "{[}").replace("]", "{]}") for c in row]) + " \\\\")
            parts.append("\n".join(lines))
        body = "\n\\midrule\n".join(parts)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption or note}}}\n"
                + "\\begin{tabular}{lc" + "c" * (ncol * len(horizons)) + "}\n\\toprule\n"
                + f"& & {head1} \\\\\n{rules}\nModel & $n$ & {head2} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
                + f"\\label{{{label}}}\n\\end{{table}}")
    header = ["Model", "n"] + [f"{h}, t in [{t0:g},{t1:g}]" for t0, t1 in horizons for h, _ in cols]
    rows = [[lab if k == 0 else "", f"{n}{' *' if n in train_sizes else ''}"] + row
            for lab in labels for k, (n, row) in enumerate(zip(sizes, blocks[lab]))]
    return ("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in rows) + f"\n\n({note})")


def plot_size_error_panels(size_results, sizes=None, labels=None, quantity="error", stat="median", band=(10, 90),
                           panel_width=4.5, row_height=2.9, fontsize=12, legend_fontsize=11, ymin_rollout=None, ymin_energy=1e-6,
                           legend_y=-0.01, sharey=False):
    """
    Size-transfer version of the triple pendulum's error figure: one ROW per test size, two columns,
    the normalised full-state rollout error (left) and the energy quantity (right; "error" =
    |H(y_pred) - H(y_true)| / |H(y_true)| with the TRUE Hamiltonian, as in plot_energy) vs time:
    centre = `stat` over that size's test trajectories x seeds with the `band` shaded, log y,
    training horizon dotted; colours and line styles per model label as in the triple figure
    (the lattice's plot_error_over_time / plot_energy draw the panels). One legend row below.
    Needs H_pred / H_true in the results (evaluate_sizes computes them). NOTE: for learned-IC
    models the energy is evaluated on the model's own hidden coordinates, so an offset or mirror
    of the hidden joint shows up as an energy error even when the observed motion is right.
    ymin_rollout / ymin_energy: lower y-limits (None = automatic); sharey=True gives every row
    the same y-range per column.
    """
    sizes = list(sizes) if sizes is not None else sorted(size_results)
    labels = list(labels) if labels is not None else list(size_results[sizes[0]])
    fig, axes = plt.subplots(len(sizes), 2, figsize=(2 * panel_width, row_height * len(sizes)), squeeze=False,
                             sharex=True, sharey=("col" if sharey else False))
    for ri, n in enumerate(sizes):
        row = {lab: size_results[n].get(lab) for lab in labels}
        ref = next(r for r in row.values() if r is not None)
        plot_error_over_time(row, stat=stat, band=band, ax=axes[ri, 0], ymin=ymin_rollout, horizon_text=(ri == 0), legend=False)
        plot_energy(row, quantity, stat=stat, band=band, ax=axes[ri, 1], legend=False, ymin=ymin_energy, horizon_text=False)
        kind = "trained" if n in ref.get("train_sizes", ()) else "not trained"
        for ax in axes[ri]:
            ax.set_ylabel(ax.get_ylabel(), fontsize=fontsize)
            ax.set_xlabel("time [s]" if ri == len(sizes) - 1 else "", fontsize=fontsize)
        axes[ri, 0].set_title(f"n = {n} ({kind})", fontsize=fontsize, loc="left")
    handles, labs = axes[0, 0].get_legend_handles_labels()
    labs = [l.replace(", all nodes", "") for l in labs]
    fig.legend(handles, labs, loc="lower center", ncol=min(len(labs), 3), frameon=False, fontsize=legend_fontsize,
               bbox_to_anchor=(0.5, legend_y))
    rows_leg = int(np.ceil(len(labs) / 3))
    fig.tight_layout(rect=(0, 0.035 * rows_leg + 0.02, 1, 1))
    return fig


def size_table(size_results, labels=None, sizes=None, horizon=None, mode="window", stat="median", band=(10, 90),
               show_band=True, train_sizes=(), fmt="markdown", prec=2, caption="", label="tab:pendulum-size-table"):
    """
    Size-transfer table: one row per model label, one column per test size n. The cell is the
    `stat` (median, optional [band]) over all test trajectories (x seeds) of the normalised
    full-state error `err_full`, averaged over the time steps in horizon=(t0, t1) (mode="window")
    or taken at the step nearest t1 (mode="at"); horizon=None = the whole rollout. Sizes in
    `train_sizes` are marked with * in the header. size_results: {n: {label: result}} with
    "err_full" (N, T) and "ts" in each result (the notebook's size section builds it).
    """
    sizes = list(sizes) if sizes is not None else sorted(size_results)
    labels = list(labels) if labels is not None else list(next(iter(size_results.values())))
    ts = np.asarray(next(iter(size_results[sizes[0]].values()))["ts"])
    t0, t1 = (0.0, float(ts[-1])) if horizon is None else (float(horizon[0]), min(float(horizon[1]), float(ts[-1])))

    def per_traj(r):
        e, t = np.asarray(r["err_full"]), np.asarray(r["ts"])
        if mode == "at":
            return e[:, int(np.argmin(np.abs(t - t1)))]
        m = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
        return e[:, m].mean(1)

    def cell(n, lab):
        r = size_results.get(n, {}).get(lab)
        if r is None:
            return "--"
        c, lo, hi = summarize(per_traj(r), stat, band)
        return (f"{c:.{prec}e} [{lo:.{prec}e}, {hi:.{prec}e}]" if show_band else f"{c:.{prec}e}")

    head = ["Model"] + [f"n = {n}" + (" *" if n in train_sizes else "") for n in sizes]
    rows = [[lab] + [cell(n, lab) for n in sizes] for lab in labels]
    note = f"error over t in [{t0:g}, {t1:g}] s" if mode == "window" else f"error at t = {t1:g} s"
    note += "; * = trained size" if train_sizes else ""
    if fmt == "latex":
        body = "\n".join(" & ".join(c.replace("[", "{[}").replace("]", "{]}") for c in row) + " \\\\" for row in rows)
        return ("\\begin{table}[tbh]\n\\centering\n" + f"\\caption{{{caption or note}}}\n"
                + "\\begin{tabular}{l" + "c" * len(sizes) + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n"
                + body + "\n\\bottomrule\n\\end{tabular}\n" + f"\\label{{{label}}}\n\\end{{table}}")
    return ("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
            + "\n".join("| " + " | ".join(r) + " |" for r in rows) + f"\n\n({note})")


# ── Figure 1: snapshots ────────────────────────────────────────────────────────

def chain_xy(theta, lengths):
    """(n,) angles -> polyline (n+1,) from the pivot through every bob."""
    x = np.concatenate([[0.0], np.cumsum(lengths * np.sin(theta))])
    y = np.concatenate([[0.0], np.cumsum(-lengths * np.cos(theta))])
    return x, y


def plot_snapshot(res, t, ax=None, reach=None, above=0.4, bob_area=40.0, show_true=True, half_width=None):
    """
    The example pendulum of `res` at time t (nearest rollout step): the true chain in grey, the
    predicted chain in blue with its bobs (observed blue, hidden orange); marker AREA proportional
    to the bob's mass (bob_area = area of a unit mass, points^2). `reach` sets the depth of the
    panel (default: the chain's total length), `above` the room above the pivot, `half_width`
    the horizontal half-extent (default: `reach`, i.e. room for a fully horizontal chain).
    """
    i, n = res["example_idx"], res["n"]
    if i is None:
        raise KeyError("result has no example sample: run evaluate_many (or set res['example_idx'])")
    if ax is None:
        _, ax = plt.subplots(figsize=(2.4, 2.4))
    k = int(np.argmin(np.abs(res["ts"] - t)))
    L, M = res["lengths"][i], res["masses"][i]
    sizes = bob_area * M
    is_hidden = np.isin(np.arange(n), res["hidden_joints"])
    if reach is None:
        reach = float(L.sum())
    if show_true:
        xt, yt = chain_xy(res["ys_true"][i, k, :n], L)
        ax.plot(xt, yt, "-", color=COLORS["true"], lw=2.2, alpha=0.5, zorder=1)
        ax.scatter(xt[1:], yt[1:], color=COLORS["true"], s=sizes, alpha=0.5, zorder=2)
    xp, yp = chain_xy(res["ys_pred"][i, k, :n], L)
    ax.plot(xp, yp, "-", color=COLORS["obs"], lw=1.8, zorder=3)
    ax.scatter(xp[1:][~is_hidden], yp[1:][~is_hidden], c=COLORS["obs"], edgecolors=COLORS["obs_edge"],
               linewidths=NODE_EDGE_LW, s=sizes[~is_hidden], zorder=4)
    if is_hidden.any():
        ax.scatter(xp[1:][is_hidden], yp[1:][is_hidden], c=COLORS["hid"], edgecolors=COLORS["hid_edge"],
                   linewidths=NODE_EDGE_LW, s=sizes[is_hidden], zorder=5)
    ax.plot(0, 0, "ks", ms=4, zorder=6)
    hw = reach if half_width is None else float(half_width)
    ax.set_xlim(-hw - 0.05, hw + 0.05)
    ax.set_ylim(-reach - 0.25, above)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return ax


def plot_snapshots(results, t="end", height=None, x_extent="auto", margin=0.15, above=0.4, bob_area=40.0,
                   title_fontsize=10, show_time=True, legend=True, legend_fontsize=10, wspace=0.06):
    """
    Figure 1: one panel per model, side by side, the shared example pendulum at time `t`
    ("end" = last rollout step). results: {label: result} from evaluate_many (None skipped).
    All panels share limits. Vertically every panel spans the chain's reach (+ `above` above
    the pivot); horizontally:
      x_extent="auto"  just wide enough for the true and predicted chains actually drawn at
                       time t in ANY panel, plus `margin` (data units) on each side;
      a number         that half-width (data units), e.g. 1.5;
      None             the full reach on each side (room for a horizontal chain; old layout).
    height: height of the figure in inches (default: 0.8 x (reach + above), as before). The
    figure WIDTH follows from the panels' data aspect ratio, so narrowing x_extent makes the
    panels narrower without making them shorter. Returns the figure.
    """
    results = {lab: r for lab, r in results.items() if r is not None}
    ref = next(iter(results.values()))
    t = float(ref["ts"][-1]) if t == "end" else float(t)
    i = ref["example_idx"]
    L = ref["lengths"][i]
    reach = float(L.sum())
    n = ref["n"]

    if x_extent == "auto":
        xmax = 0.0
        for res in results.values():
            k = int(np.argmin(np.abs(res["ts"] - t)))
            for ys in (res["ys_true"], res["ys_pred"]):
                x, _ = chain_xy(ys[i, k, :n], L)
                xmax = max(xmax, float(np.max(np.abs(x))))
        half_width = min(xmax + margin, reach)
    elif x_extent is None:
        half_width = reach
    else:
        half_width = float(x_extent)

    left, right, top, bottom = 0.01, 0.99, 0.85, 0.03
    if height is None:
        height = 0.8 * (reach + above)
    data_w = 2 * (half_width + 0.05)
    data_h = reach + 0.25 + above
    n_snapshots = len(results)
    ax_h = height * (top - bottom)                       # inches
    ax_w = ax_h * data_w / data_h                        # equal aspect: width follows the data box
    width = ax_w * (n_snapshots + (n_snapshots - 1) * wspace) / (right - left)

    fig, axes = plt.subplots(1, n_snapshots, figsize=(width, height), squeeze=False)
    for ax, (lab, res) in zip(axes[0], results.items()):
        plot_snapshot(res, t, ax=ax, reach=reach, above=above, bob_area=bob_area, half_width=half_width)
        ax.set_title(lab + (f", t = {t:g} s" if show_time else ""), fontsize=title_fontsize)
    if legend:
        ax0 = axes[0, 0]
        handles = [ax0.plot([], [], "-o", color=COLORS["true"], alpha=0.5, label="true")[0],
                   ax0.plot([], [], "-o", color=COLORS["obs"], markeredgecolor=COLORS["obs_edge"], label="predicted (observed)")[0]]
        if ref["hidden_joints"].size:
            handles.append(ax0.plot([], [], "o", color=COLORS["hid"], markeredgecolor=COLORS["hid_edge"], ls="none",
                                    label="predicted (hidden)")[0])
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=legend_fontsize, frameon=False,
                   markerscale=2.2, bbox_to_anchor=(0.5, -0.2))
    fig.subplots_adjust(wspace=wspace, left=left, right=right, top=top, bottom=bottom)
    return fig


# ── Size transfer: runs trained on several sizes, evaluated on seen and unseen sizes ──────

def _training_horizon(cfg):
    """(steps, seconds, dt) of the training horizon: the window when window sampling was on, else the trajectory."""
    dt = float(cfg.data.trajectory_length) / (int(cfg.data.trajectory_steps) - 1)
    if bool(cfg.data.get("window_sampling", False)) and not bool(cfg.data.get("vary_sizes", False)):
        steps = int(cfg.data.window_steps)
    else:
        steps = int(cfg.data.trajectory_steps)
    return steps, dt * (steps - 1), dt


def _load_size_model(run_dir, label, seed=0):
    c = OmegaConf.load(Path(run_dir) / ".hydra" / "config.yaml")
    enc = bool(c.training.get("use_encoder", False))
    if enc and str(c.training.get("encoder_type", "mlp")).lower() == "mlp":
        raise ValueError(f"{label}: the MLP encoder is locked to one system size; size transfer needs encoder_type graph_pendulum.")
    trained = load_model(model_name=c.model.name, ckpt_dir=Path(run_dir),
                         model_like=_checkpoint_skeleton(build_model(c, jax.random.PRNGKey(seed))))
    return dict(
        cfg=c, model=trained, dynamics_model=getattr(trained, "dynamics", trained),
        vector_field=vector_field_for_model(c.model.name), use_encoder=enc,
        hamiltonian=bool(is_hamiltonian_model(c.model.name)),
        history_steps=int(c.training.get("history_steps", 5)) if enc else None,
        horizon=_training_horizon(c), train_sizes=sorted(int(n) for n in c.data.n_nodes_train), run_dir=Path(run_dir),
    )


def load_size_models(size_runs, horizon_factor=5, seed=42, verbose=True):
    """
    Load the size-transfer runs: size_runs = {label: run_dir or [run_dirs] (seeds)}; None entries
    are skipped. Every run must share the training horizon and time step (checked). Returns
    (size_models, info): size_models = {label: [model dict per seed]} and info with the shared
    rollout grid: ts (horizon_factor x the training horizon, training time step), T_train,
    T_steps_train, dt, cfg (the first run's, defines the test sets), dim.
    """
    size_runs = {lab: as_run_dirs(d) for lab, d in size_runs.items() if d is not None}
    size_runs = {lab: dirs for lab, dirs in size_runs.items() if dirs}      # a method with no finished seed is skipped
    size_models = {lab: [_load_size_model(d, lab, seed) for d in dirs] for lab, dirs in size_runs.items()}
    if verbose:
        for lab, ms in size_models.items():
            m = ms[0]
            print(f"{lab:<24} {m['cfg'].model.name}, {'learned' if m['use_encoder'] else 'true'} ICs, trained sizes "
                  f"{m['train_sizes']}, {len(ms)} seed(s): {[d.name for d in size_runs[lab]]}")
    horizons = {f"{lab}/{m['run_dir'].name}": m["horizon"] for lab, ms in size_models.items() for m in ms}
    if len({(h[0], round(h[2], 12)) for h in horizons.values()}) != 1:
        raise ValueError(f"the runs have different training horizons / time steps: {horizons}")
    T_steps, T_train, dt = next(iter(horizons.values()))
    n_steps = horizon_factor * (T_steps - 1) + 1
    cfg = next(iter(size_models.values()))[0]["cfg"]
    info = dict(ts=jnp.linspace(0.0, horizon_factor * T_train, n_steps), T_train=T_train, T_steps_train=T_steps, dt=dt,
                n_steps=n_steps, horizon_factor=horizon_factor, cfg=cfg, dim=int(cfg.data.dim))
    return size_models, info


def _size_test_sets(info, sizes, n_samples=100, params_mode="auto", mass_range=None, length_range=None,
                    fixed_masses=None, fixed_lengths=None, hidden_per_size=None, seed=42, cache_dir=None,
                    true_max_steps=None):
    """
    The shared test set of every size in `sizes`, one after the other: yields (n, test) with test =
    dict(n, hidden, obs_idx, hid_idx, params, per_sample, ys_true, masses, lengths, y0s, tag). Used by
    evaluate_sizes AND select_consistent_seeds, so both see exactly the same test pendulums (the draws
    depend on `seed` and on the ORDER of `sizes`). Arguments as in evaluate_sizes; the true
    trajectories are cached in cache_dir as size_true__<tag>.npz.
    """
    cfg, dim, ts, n_steps = info["cfg"], info["dim"], info["ts"], info["n_steps"]
    fixed_masses, fixed_lengths = fixed_masses or {}, fixed_lengths or {}
    run_vary = {"masses": bool(cfg.data.get("vary_masses", False)), "lengths": bool(cfg.data.get("vary_lengths", False))}
    vary = ({"masses": False, "lengths": False} if params_mode == "fixed" else
            {"masses": True, "lengths": True} if params_mode == "range" else dict(run_vary))
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    integrate_true = integrate_vector_field(
        ts=ts, vector_field=true_vector_field,
        rtol=float(cfg.data.get("data_rtol", 1e-8)), atol=float(cfg.data.get("data_atol", 1e-8)),
        max_steps=int(cfg.data.get("data_max_steps", 16384) if true_max_steps is None else true_max_steps),
    )

    def hidden_for(n):
        if hidden_per_size is not None:
            return np.asarray(hidden_per_size.get(n, []), dtype=int)
        return _hidden_joints_trained_at(cfg, n)

    def draw(key, n, rng, lo_key, hi_key, samp_key):
        if rng is not None and not (isinstance(rng, (tuple, list)) and len(rng) == 2):
            raise ValueError(f"mass_range / length_range must be None or a (lo, hi) tuple, got {rng!r}")
        if rng is None:
            if cfg.data.get(lo_key) is None or cfg.data.get(hi_key) is None:
                raise ValueError(f"run config has no {lo_key}/{hi_key}; set the range tuple explicitly.")
            rng = (float(cfg.data[lo_key]), float(cfg.data[hi_key]))
        return sample_node_parameter(key, n, n_samples, rng[0], rng[1], str(cfg.data.get(samp_key, "uniform")))

    def tag(n, hidden):
        return f"n{n}_hid{'-'.join(map(str, hidden)) or 'none'}_N{n_samples}_h{info['horizon_factor']}_{params_mode}_seed{seed}{_precision_tag()}"

    def test_set(n, key):
        hidden = hidden_for(n)
        observed = np.setdiff1d(np.arange(n), hidden)
        obs_idx = mass_indices_to_state_indices(observed, n, dim)
        hid_idx = jnp.asarray(np.setdiff1d(np.arange(2 * n * dim), np.asarray(obs_idx)), dtype=int)
        m_fixed = np.asarray(fixed_masses.get(n, np.ones(n)), dtype=float)
        l_fixed = np.asarray(fixed_lengths.get(n, np.ones(n)), dtype=float)
        key_m, key_l, key_ic = jax.random.split(key, 3)
        masses = (draw(key_m, n, mass_range, "mass_min", "mass_max", "mass_sampling") if vary["masses"]
                  else jnp.broadcast_to(jnp.asarray(m_fixed), (n_samples, n)))
        lengths = (draw(key_l, n, length_range, "length_min", "length_max", "length_sampling") if vary["lengths"]
                   else jnp.broadcast_to(jnp.asarray(l_fixed), (n_samples, n)))
        per_sample = {k: v for k, v in (("masses", masses), ("lengths", lengths)) if vary[k]} or None
        params = PendulumSystemParams(masses=jnp.asarray(m_fixed), lengths=jnp.asarray(l_fixed),
                                      gravity=jnp.asarray(float(cfg.data.gravity)), connectivity=build_pendulum_connectivity(n_nodes=n))
        raw = OmegaConf.to_container(cfg.data, resolve=True)
        raw.update(n_nodes_train=[n], masses=m_fixed.tolist(), lengths=l_fixed.tolist())
        y0s = sample_initial_conditions_pendulum(key_ic, OmegaConf.create(raw), n_nodes=n, N_ic=n_samples, masses=masses, lengths=lengths)
        y0s, masses, lengths = np.asarray(y0s), np.asarray(masses), np.asarray(lengths)
        ys_true = None
        f = cache_dir / f"size_true__{tag(n, hidden)}.npz" if cache_dir is not None else None
        if f is not None and f.exists():
            d = np.load(f)
            if (d["ys_true"].shape[1] == n_steps and np.allclose(d["ts"], np.asarray(ts)) and np.allclose(d["y0s"], y0s)
                    and np.allclose(d["masses"], masses) and np.allclose(d["lengths"], lengths)):
                ys_true = d["ys_true"]
            else:
                print(f"cache {f.name} does not match the current test set; re-integrating"); f.unlink()
        if ys_true is None:
            ys_true = np.asarray(integrate_true(model=None, params=params, y0s=jnp.asarray(y0s), per_sample_params=per_sample))
            if f is not None:
                np.savez(f, ys_true=ys_true, ts=np.asarray(ts), y0s=y0s, masses=masses, lengths=lengths)
        return dict(n=n, hidden=hidden, obs_idx=obs_idx, hid_idx=hid_idx, params=params, per_sample=per_sample,
                    ys_true=ys_true, masses=masses, lengths=lengths, y0s=y0s, tag=tag(n, hidden))

    key = jax.random.PRNGKey(seed)
    for n in sizes:
        key, k_n = jax.random.split(key)
        yield n, test_set(n, k_n)


# ── Seed selection: the seeds whose hidden-IC predictions agree most ───────────────────────

def _seed_distance_matrix(per_seed, angle_cols):
    """
    Pairwise difference between the seeds' hidden-IC predictions. per_seed[k][s]: (N, C_s) array, the
    hidden columns (angles, momenta) seed k predicts for the N test pendulums of size number s;
    angle_cols[s]: boolean (C_s,), True for the angle columns (their differences are wrapped).
    Every column is scaled by the typical spread of one seed's predictions over the test pendulums
    (std over the pendulums, mean over the seeds), so angles, momenta and sizes weigh the same and no
    true hidden value is used. D[a, b] = root mean square of the scaled differences (mean over
    pendulums and columns, then over sizes): 0 = identical predictions, c = a constant offset of c
    spreads, about 1.4 = unrelated predictions, about 2 = mirrored predictions.
    """
    S, n_sizes = len(per_seed), len(per_seed[0])
    D2 = np.zeros((S, S))
    for s in range(n_sizes):
        X = np.stack([np.asarray(per_seed[k][s], dtype=float) for k in range(S)])     # (S, N, C)
        scale = X.std(axis=1).mean(axis=0) + 1e-12                                    # (C,)
        ang = np.asarray(angle_cols[s], dtype=bool)
        for a in range(S):
            for b in range(a + 1, S):
                d = X[a] - X[b]
                d[:, ang] = _wrap(d[:, ang])
                D2[a, b] += np.mean((d / scale) ** 2) / n_sizes
    return np.sqrt(D2 + D2.T)


def _most_similar_subset(D, k):
    """Indices of the k seeds with the smallest mean pairwise difference D (all subsets tried), and that mean."""
    S = D.shape[0]
    if S <= k:
        return list(range(S)), (float(D[np.triu_indices(S, 1)].mean()) if S > 1 else 0.0)
    best, best_score = None, np.inf
    for combo in itertools.combinations(range(S), k):
        score = float(np.mean([D[a, b] for a, b in itertools.combinations(combo, 2)])) if k > 1 else 0.0
        if score < best_score:
            best, best_score = combo, score
    return list(best), best_score


def select_consistent_seeds(size_models, info, sizes, n_select=3, n_samples=100, params_mode="auto", mass_range=None,
                            length_range=None, fixed_masses=None, fixed_lengths=None, hidden_per_size=None, seed=42,
                            cache_dir=None, true_max_steps=None, verbose=True):
    """
    Pick n_select seeds per method, BEFORE any model rollout and without using the true hidden state.

    Learned-IC methods: every seed's encoder predicts the hidden joint's initial angle and momentum for
    the shared test pendulums of every size in `sizes` (the test sets of evaluate_sizes; pass the same
    arguments). The n_select seeds whose predictions differ least from each other are kept: of all
    subsets of n_select seeds, the one with the smallest mean pairwise difference (see
    _seed_distance_matrix), all sizes weighted equally. This measures agreement, not correctness: a group
    of seeds that share the same wrong hidden coordinate (e.g. all mirrored) is as consistent as a correct one.
    True-IC methods (no encoder, nothing to compare): the first n_select seeds of the list, i.e. the
    first that finished training (pa.seed_dirs already dropped the crashed ones).
    Each method is treated separately. n_select=None keeps every seed.

    Returns (selected, report): selected = {label: [model dicts]} to pass to evaluate_sizes in place of
    size_models; report = {label: dict(seeds, selected, selected_idx, D, score, score_all, learned)} with
    the seed names, the pairwise difference matrix D (None for true ICs) and the mean pairwise
    difference within the selection (score) and over all seeds (score_all).
    """
    names = {lab: [Path(m["run_dir"]).name.replace("_", " ") for m in ms] for lab, ms in size_models.items()}
    learned = {lab: ms for lab, ms in size_models.items() if ms[0]["use_encoder"]}
    dim = info["dim"]
    preds, angle_cols = {lab: [[] for _ in ms] for lab, ms in learned.items()}, []
    if n_select is not None and learned:
        test_sets = _size_test_sets(info, sizes, n_samples=n_samples, params_mode=params_mode, mass_range=mass_range,
                                    length_range=length_range, fixed_masses=fixed_masses, fixed_lengths=fixed_lengths,
                                    hidden_per_size=hidden_per_size, seed=seed, cache_dir=cache_dir, true_max_steps=true_max_steps)
        for n, test in test_sets:
            hid = np.asarray(test["hid_idx"])
            if hid.size == 0:                     # fully observed size: no hidden IC is predicted
                continue
            angle_cols.append(hid < n * dim)
            ys_true = jnp.asarray(test["ys_true"])
            for lab, ms in learned.items():
                for k, m in enumerate(ms):        # the encoder only (same call as the rollout's seeding); no integration
                    y0 = seed_initial_conditions(m["model"], ys_true, test["obs_idx"], hidden_indices=test["hid_idx"],
                                                 history_steps=m["history_steps"], hidden_prior_fn=None,
                                                 system_params=test["params"], per_sample_params=test["per_sample"])
                    preds[lab][k].append(np.asarray(y0)[:, hid])
    selected, report = {}, {}
    for lab, ms in size_models.items():
        D = score = score_all = None
        if n_select is None:
            idx = list(range(len(ms)))
        elif lab in learned and angle_cols:
            D = _seed_distance_matrix(preds[lab], angle_cols)
            idx, score = _most_similar_subset(D, int(n_select))
            score_all = float(D[np.triu_indices(len(ms), 1)].mean()) if len(ms) > 1 else 0.0
        else:
            idx = list(range(min(int(n_select), len(ms))))
        selected[lab] = [ms[i] for i in idx]
        report[lab] = dict(seeds=names[lab], selected=[names[lab][i] for i in idx], selected_idx=idx, D=D,
                           score=score, score_all=score_all, learned=lab in learned)
        if verbose:
            how = (f"most similar hidden ICs: mean pairwise difference {score:.2f} (all {len(ms)} seeds: {score_all:.2f})"
                   if D is not None else "all seeds" if n_select is None else "first finished seeds")
            print(f"{lab:<24} {len(idx)} of {len(ms)} seeds: {', '.join(report[lab]['selected'])}  [{how}]")
    return selected, report


def plot_seed_consistency(report, labels=None, panel=3.8, fontsize=11, annotate=True):
    """
    The pairwise difference matrices of select_consistent_seeds, one panel per learned-IC method: cell
    (a, b) = difference between the hidden-IC predictions of seeds a and b in units of their spread
    (0 = identical, about 1.4 = unrelated, about 2 = mirrored). The selected seeds are framed and their
    tick labels bold. Groups of seeds that agree with each other show as dark blocks.
    """
    labels = [lab for lab in (labels or report) if report[lab]["D"] is not None]
    if not labels:
        raise ValueError("no learned-IC method with a difference matrix in this report")
    vmax = max(float(report[lab]["D"].max()) for lab in labels) or 1.0
    fig, axes = plt.subplots(1, len(labels), figsize=(panel * len(labels) + 0.8, panel + 0.5), squeeze=False)
    for ax, lab in zip(axes[0], labels):
        r = report[lab]
        D, S = r["D"], len(r["seeds"])
        im = ax.imshow(D, cmap="viridis", vmin=0.0, vmax=vmax)
        short = [s.replace("seed ", "") for s in r["seeds"]]
        ax.set_xticks(range(S)); ax.set_yticks(range(S))
        ax.set_xticklabels(short, fontsize=fontsize - 1); ax.set_yticklabels(short, fontsize=fontsize - 1)
        for i in r["selected_idx"]:
            ax.get_xticklabels()[i].set_fontweight("bold"); ax.get_yticklabels()[i].set_fontweight("bold")
            for j in r["selected_idx"]:
                if i != j:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="w", lw=2.0))
        if annotate:
            for i in range(S):
                for j in range(S):
                    if i != j:
                        ax.text(j, i, f"{D[i, j]:.1f}", ha="center", va="center", fontsize=max(fontsize - 5, 5),
                                color="w" if D[i, j] < 0.6 * vmax else "k")
        ax.set_title(f"{lab}\nselected: {', '.join(r['selected'])}", fontsize=fontsize)
        ax.set_xlabel("seed", fontsize=fontsize); ax.set_ylabel("seed", fontsize=fontsize)
    cbar = fig.colorbar(im, ax=list(axes[0]), fraction=0.03, pad=0.02)
    cbar.set_label("difference between hidden-IC predictions\n(in units of their spread)", fontsize=fontsize - 1)
    return fig


def evaluate_sizes(size_models, info, sizes, n_samples=100, params_mode="auto", mass_range=None, length_range=None,
                   fixed_masses=None, fixed_lengths=None, hidden_per_size=None, sample_pick="median", example_ref=None,
                   seed=42, rtol=1e-5, atol=1e-7, cache_dir=None, verbose=True, max_steps=4096, true_max_steps=None,
                   example_at="train"):
    """
    Roll every model out at every size in `sizes` on one shared test set per size (n_samples true
    pendulums: ICs, masses, lengths drawn from the first run's data config). Returns
    size_results = {n: {label: result}} with the keys pa.plot_snapshot / size_table read (ys_true,
    ys_pred pooled seed-major, err over the training horizon, err_full normalised (S*N, T), masses,
    lengths, hidden_joints, example_idx, ...).

    params_mode: "auto" draws what the runs varied in training, "fixed" uses fixed_masses /
    fixed_lengths ({n: list}, unit when missing), "range" draws both; mass_range / length_range
    None = the training ranges, or (lo, hi). hidden_per_size: None = the hidden joints of the first
    run's config at each size, or {n: [hidden joints]}. The shown sample per size (example_idx,
    the same for every model) is sample_pick ("median" / "best" / "worst" or an int) of
    example_ref's per-IC error (mean over its seeds). example_at says which error ranks the samples:
    "train" (default) = the error over the training horizon; "full" = the normalised full-state error
    (err_full) averaged over the WHOLE rollout; "end" = err_full at the last time step. It only changes
    which sample is shown (example_idx); no rollout or cached file depends on it.
    cache_dir: true trajectories and model rollouts are cached there as .npz and reused when the
    test set (ICs, masses, lengths, grid) is unchanged. In double precision (jax_enable_x64 on)
    the file names end in "_x64" (own cache per precision; the x64 test set is another draw).
    max_steps / true_max_steps: solver step limits of the model / true rollouts over the whole
    rollout; true_max_steps None = the run's data.data_max_steps.
    """
    cfg, dim, ts = info["cfg"], info["dim"], info["ts"]
    n_steps, T_steps_train, T_train = info["n_steps"], info["T_steps_train"], info["T_train"]
    if example_ref is None:
        example_ref = next(iter(size_models))
    if example_ref not in size_models:
        raise KeyError(f"example_ref={example_ref!r} is not one of the size-transfer runs {list(size_models)}")
    if example_at not in ("train", "full", "end"):
        raise ValueError(f"example_at={example_at!r}: use 'train', 'full' or 'end'")
    cache_dir = Path(cache_dir) if cache_dir is not None else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"precision: {'double (float64)' if jax.config.jax_enable_x64 else 'single (float32)'} | "
          f"solver step limit: models {int(max_steps)}, true system {'from the run config' if true_max_steps is None else int(true_max_steps)}")

    def rollout(m, test):
        f = cache_dir / f"size_pred__{_run_id(m['run_dir'])}__{test['tag']}.npz" if cache_dir is not None else None
        if f is not None and f.exists():
            d = np.load(f)
            if (d["ys_pred"].shape[1] == n_steps and np.allclose(d["y0s"], test["y0s"])
                    and np.allclose(d["masses"], test["masses"]) and np.allclose(d["lengths"], test["lengths"])):
                return d["ys_pred"], d["err"]
            print(f"cache {f.name} does not match the current test set; re-evaluating"); f.unlink()
        y0_model = seed_initial_conditions(m["model"], jnp.asarray(test["ys_true"]), test["obs_idx"], hidden_indices=test["hid_idx"],
                                           history_steps=m["history_steps"], hidden_prior_fn=None,
                                           system_params=test["params"], per_sample_params=test["per_sample"])
        integrate_model = integrate_vector_field(ts=ts, vector_field=m["vector_field"], rtol=rtol, atol=atol, max_steps=int(max_steps))
        ys_pred = np.asarray(integrate_model(model=m["dynamics_model"], params=test["params"], y0s=y0_model,
                                             per_sample_params=test["per_sample"]))
        n = test["n"]
        d = np.array(ys_pred[:, :T_steps_train] - test["ys_true"][:, :T_steps_train])     # plain angle-wrapped MSE over the training horizon
        d[..., :n * dim] = _wrap(d[..., :n * dim])
        err = (d ** 2).mean(axis=(1, 2))
        if f is not None:
            np.savez(f, ys_pred=ys_pred, err=err, y0s=test["y0s"], masses=test["masses"], lengths=test["lengths"])
        return ys_pred, err

    def pick(err):
        if isinstance(sample_pick, int):
            return int(sample_pick)
        order = np.argsort(err)
        return int({"best": order[0], "worst": order[-1], "median": order[len(order) // 2]}[sample_pick])

    train_sizes = size_models[example_ref][0]["train_sizes"]
    size_results = {}
    test_sets = _size_test_sets(info, sizes, n_samples=n_samples, params_mode=params_mode, mass_range=mass_range,
                                length_range=length_range, fixed_masses=fixed_masses, fixed_lengths=fixed_lengths,
                                hidden_per_size=hidden_per_size, seed=seed, cache_dir=cache_dir, true_max_steps=true_max_steps)
    for n, test in test_sets:
        preds = {}
        for lab, ms in size_models.items():
            outs = [rollout(m, test) for m in ms]
            preds[lab] = (np.concatenate([o[0] for o in outs], axis=0), np.concatenate([o[1] for o in outs], axis=0))
        obs_cols, hid_cols = np.asarray(test["obs_idx"]), np.asarray(test["hid_idx"])
        def errors(ys_pred):
            """Normalised error (S*N, T) over all / observed / hidden state columns (hidden: None if fully observed)."""
            S = ys_pred.shape[0] // n_samples
            e = normalised_error(ys_pred, np.tile(test["ys_true"], (S, 1, 1)), n)[0]      # (S*N, T, 2n)
            return e.mean(-1), e[..., obs_cols].mean(-1), (e[..., hid_cols].mean(-1) if hid_cols.size else None)
        errs = {lab: errors(ys_pred) for lab, (ys_pred, _) in preds.items()}
        # Error of example_ref that ranks the test pendulums: per IC, mean over example_ref's seeds
        if example_at == "train":
            err_ref = preds[example_ref][1].reshape(-1, n_samples).mean(0)
        else:
            e_ref = errs[example_ref][0]                                    # err_full (S*N, T)
            err_ref = (e_ref.mean(1) if example_at == "full" else e_ref[:, -1]).reshape(-1, n_samples).mean(0)
        s = pick(err_ref)                                                   # the SAME sample for every model at this size
        # True Hamiltonian along the true and every predicted trajectory (each test pendulum with its own masses / lengths)
        def H_traj(ys_i, m_i, l_i):
            p_i = eqx.tree_at(lambda sp: (sp.masses, sp.lengths), test["params"], (m_i, l_i))
            return jax.vmap(lambda y: true_hamiltonian(y[:n, None], y[n:, None], p_i))(ys_i)
        H_along = jax.jit(jax.vmap(H_traj))
        m_j, l_j = jnp.asarray(test["masses"]), jnp.asarray(test["lengths"])
        H_true = np.asarray(H_along(jnp.asarray(test["ys_true"]), m_j, l_j))                     # (N, T)
        def H_of(ys_pred):
            S = ys_pred.shape[0] // n_samples
            return np.asarray(H_along(jnp.asarray(ys_pred), jnp.tile(m_j, (S, 1)), jnp.tile(l_j, (S, 1))))   # (S*N, T)
        H_preds = {lab: H_of(ys_pred) for lab, (ys_pred, _) in preds.items()}
        size_results[n] = {lab: dict(n=n, ts=np.asarray(ts), t_train=T_train, hidden_joints=test["hidden"], label=lab,
                                     ys_true=test["ys_true"], ys_pred=ys_pred, err=err, err_full=errs[lab][0],
                                     err_obs=errs[lab][1], err_hid=errs[lab][2],
                                     H_pred=H_preds[lab], H_true=np.tile(H_true, (len(size_models[lab]), 1)),
                                     hamiltonian=size_models[lab][0]["hamiltonian"],
                                     run_dirs=[str(m["run_dir"]) for m in size_models[lab]],
                                     n_seeds=len(size_models[lab]), n_samples=n_samples, train_sizes=train_sizes,
                                     masses=test["masses"], lengths=test["lengths"], example_idx=s)
                           for lab, (ys_pred, err) in preds.items()}
        if verbose:
            kind = "trained" if n in train_sizes else "transfer"
            print(f"n={n} ({kind}, hidden {test['hidden'].tolist()}): shown sample {s} ({sample_pick} of {example_ref}, ranked by {'the training-horizon' if example_at == 'train' else 'the full-rollout' if example_at == 'full' else 'the final-time'} error) "
                  f"| masses {np.round(test['masses'][s], 2).tolist()} lengths {np.round(test['lengths'][s], 2).tolist()}")
            for lab, (_, err) in preds.items():
                print(f"      {lab:<24} error over {T_train:.2f} s: median {np.median(err):.3e} (over {len(size_models[lab])} seed(s)) "
                      f"| shown sample {err[s]:.3e}")
    return size_results


def plot_size_transfer(size_results, sizes=None, labels=None, t="end", panel_w=1.8, bob_area=40.0, x_margin=0.15,
                       shared_extent=True, above=0.4, title_fontsize=11, label_fontsize=11, suptitle=True,
                       legend=True, legend_fontsize=11, legend_markersize=None, legend_y=-0.04, wspace=0.05, hspace=0.05,
                       y_scale=1.0, y_margin=None):
    """
    Figure: one row per test size, one column per model; every panel shows that size's shared
    sample at time t ("end" = last rollout step): true chain grey, prediction blue, hidden joints
    orange. The horizontal extent of a row follows the TRUE chain only (a diverged prediction runs
    out of its panel instead of rescaling the figure); shared_extent gives every row the same
    extent. Row heights follow each row's chain reach. y_scale: length of a vertical metre relative
    to a horizontal one; 1 = true proportions (aspect equal), below 1 compresses every panel
    vertically, so the figure gets shorter but the chains look shorter and more swung out than they
    are (true and predicted chain alike). The bobs stay round.
    y_margin: room below the lowest node, the vertical counterpart of x_margin. None (default) = the
    old layout: every panel reaches 0.25 m below a chain hanging straight down (its full length),
    whatever the chain's actual shape. A number = the panel ends y_margin [m] below the lowest node
    of the TRUE chain in that row's shown sample (like the horizontal extent, the prediction is not
    used, so a predicted chain hanging lower than the true one can run out of the panel; the depth
    is never more than the full length + y_margin). Smaller values give shorter rows. Returns the figure.
    """
    sizes = list(sizes) if sizes is not None else sorted(size_results)
    labels = list(labels) if labels is not None else list(size_results[sizes[0]])
    ref = size_results[sizes[0]][labels[0]]
    t_snap = float(ref["ts"][-1]) if t == "end" else float(t)
    train_sizes = ref.get("train_sizes", ())

    def x_extent(row):
        xmax = 0.0
        for res in row.values():
            i, k = res["example_idx"], int(np.argmin(np.abs(res["ts"] - t_snap)))
            x, _ = chain_xy(res["ys_true"][i, k, :res["n"]], res["lengths"][i])
            xmax = max(xmax, float(np.max(np.abs(x))))
        return xmax + x_margin

    reach_rows = {n: float(np.sum(size_results[n][labels[0]]["lengths"][size_results[n][labels[0]]["example_idx"]])) for n in sizes}
    x_half = {n: min(x_extent(size_results[n]), reach_rows[n]) for n in sizes}
    if shared_extent:
        shared = max(x_half.values()); x_half = {n: shared for n in sizes}

    def y_depth(row, n):
        """Depth of the row's panels below the pivot [m]."""
        if y_margin is None:
            return reach_rows[n] + 0.25
        low = 0.0
        for res in row.values():
            i, k = res["example_idx"], int(np.argmin(np.abs(res["ts"] - t_snap)))
            _, y = chain_xy(res["ys_true"][i, k, :res["n"]], res["lengths"][i])
            low = max(low, float(-np.min(y)))
        return min(low, reach_rows[n]) + float(y_margin)

    depth = {n: y_depth(size_results[n], n) for n in sizes}
    row_h = [float(y_scale) * panel_w * (depth[n] + above) / (2 * (x_half[n] + 0.05)) for n in sizes]

    fig, axes = plt.subplots(len(sizes), len(labels), figsize=(panel_w * len(labels), sum(row_h)),
                             squeeze=False, gridspec_kw={"height_ratios": row_h})
    for ri, n in enumerate(sizes):
        for ci, lab in enumerate(labels):
            ax = axes[ri, ci]
            plot_snapshot(size_results[n][lab], t_snap, ax=ax, reach=reach_rows[n], above=above, bob_area=bob_area, half_width=x_half[n])
            ax.set_ylim(-depth[n], above)        # plot_snapshot uses reach + 0.25; y_margin may shorten it
            ax.set_aspect(float(y_scale))        # plot_snapshot sets "equal" (= 1); below 1 squeezes the vertical direction
            if ri == 0:
                ax.set_title(lab, fontsize=title_fontsize)
        #kind = "trained" if n in train_sizes else "not trained"
        axes[ri, 0].set_ylabel(f"n = {n}", fontsize=label_fontsize+2)
    if legend:
        ms = dict(ms=legend_markersize) if legend_markersize is not None else {}
        ax0 = axes[0, 0]
        handles = [ax0.plot([], [], "-o", color=COLORS["true"], alpha=0.5, label="true", **ms)[0],
                   ax0.plot([], [], "-o", color=COLORS["obs"], markeredgecolor=COLORS["obs_edge"], label="predicted (observed)", **ms)[0]]
        if any(size_results[n][labels[0]]["hidden_joints"].size for n in sizes):
            handles.append(ax0.plot([], [], "o", color=COLORS["hid"], markeredgecolor=COLORS["hid_edge"], ls="none",
                                    label="predicted (hidden)", **ms)[0])
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=legend_fontsize, frameon=False,
                   bbox_to_anchor=(0.5, legend_y))
    if suptitle:
        hf = float(ref["ts"][-1]) / ref["t_train"]
        fig.suptitle(f"t = {t_snap:g} s ({hf:g} x the training horizon of {ref['t_train']:g} s)", fontsize=title_fontsize + 1)
    plt.tight_layout()
    plt.subplots_adjust(wspace=wspace, hspace=hspace)
    return fig
