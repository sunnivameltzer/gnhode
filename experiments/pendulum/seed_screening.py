"""
Seed screening for the varying-size pendulum experiment.

Idea: train MANY model seeds for curriculum stage 1 only (scripts/slurm/screening.slurm, PHASE=stage1),
then choose which seeds to train to the end WITHOUT looking at any true hidden state and without rolling
out any model. The seeds are compared through what their IC encoders predict for the hidden joint's
initial angle and momentum on a shared set of test pendulums.

Selection rule (fixed before the runs):
  * the seeds are split into consecutive groups (seeds 0-9, 10-19, ..., 90-99);
  * within a group, among the seeds whose stage-1 run FINISHED, the three whose predictions differ
    least from each other are the candidates (smallest mean pairwise difference over all triples);
  * the winner of the group is the candidate that is closest to the other two;
  * every group's winner is kept, whether or not the winners of different groups agree with each other.

Functions
    load_stage1_models(method_dir, seeds, ...)       -> (models, seed_ids, info)
    predict_hidden_ics(models, info, sizes, ...)     -> (preds, angle_cols): encoder predictions only
    screen_seeds(preds, angle_cols, seed_ids, ...)   -> result dict: per group candidates / winner / differences
    difference_matrix(preds, angle_cols, which)      -> pairwise differences between any chosen models
    save_selection(result, out_dir, method)          -> <method>.json (everything) and <method>.txt (winners for sbatch --array)
    plot_groups(result) / plot_matrix(D, names)      -> figures

The difference measure and the search for the most similar seeds are the ones of paper_analysis.py
(_seed_distance_matrix, _most_similar_subset), and the test pendulums are built by its _size_test_sets,
so they are the pendulums of the paper figures when the same settings are passed.
"""
import json
from pathlib import Path

import numpy as np
import jax.numpy as jnp
import equinox as eqx
import matplotlib.pyplot as plt

import experiments.pendulum.paper_analysis as pa
from src.training import seed_initial_conditions


# ── Loading ────────────────────────────────────────────────────────────────────

def load_stage1_models(method_dir, seeds, horizon_factor=5, seed=42, label=None):
    """
    Load the runs method_dir/seed_k for k in `seeds` whose training finished (pa.seed_dirs: the skipped
    ones are printed with the reason). Works for stage-1 runs and for final models alike.
    Returns (models, seed_ids, info): models = list of model dicts as in pa.load_size_models, seed_ids =
    the seed number of each loaded model (same order), info = the shared grid / config (defines the test sets).
    """
    method_dir = Path(method_dir)
    dirs = pa.seed_dirs(method_dir, seeds)
    if not dirs:
        raise FileNotFoundError(f"no finished run below {method_dir} for the seeds {list(seeds)[:5]}...")
    label = label or method_dir.name
    size_models, info = pa.load_size_models({label: dirs}, horizon_factor=horizon_factor, seed=seed, verbose=False)
    models = size_models[label]
    if not models[0]["use_encoder"]:
        raise ValueError(f"{method_dir}: these runs have no IC encoder (true ICs), so there is no hidden-IC prediction to compare")
    seed_ids = [int(Path(m["run_dir"]).name.split("_")[-1]) for m in models]
    print(f"{label}: loaded {len(models)} of {len(list(seeds))} seeds from {method_dir}")
    return models, seed_ids, info


# ── Hidden-IC predictions (encoder only) ───────────────────────────────────────

def predict_hidden_ics(models, info, sizes, n_samples=500, params_mode="auto", mass_range=None, length_range=None,
                       fixed_masses=None, fixed_lengths=None, hidden_per_size=None, seed=42, cache_dir=None,
                       true_max_steps=None, jit=True, verbose=True):
    """
    Every model's predicted initial state of the hidden joint(s) for the shared test pendulums of every
    size in `sizes`. Only the IC encoders are evaluated (on the first history_steps of the OBSERVED true
    motion, exactly as a rollout is seeded); no model is rolled out and no true hidden value is used.
    The test pendulums come from pa._size_test_sets with the given settings (the paper figures' test sets
    when the settings match; their true trajectories are cached in cache_dir).
    Returns (preds, angle_cols): preds[i][s] = (n_samples, C_s) array for model i at size number s (the
    hidden columns: angle(s), momentum/momenta), angle_cols[s] = boolean (C_s,), True for the angle columns.
    jit=True compiles the encoder call once per size and reuses it for all models (much faster for many
    seeds); if that fails for some reason the plain call is used instead.
    """
    dim = info["dim"]
    preds, angle_cols = [[] for _ in models], []
    test_sets = pa._size_test_sets(info, sizes, n_samples=n_samples, params_mode=params_mode, mass_range=mass_range,
                                   length_range=length_range, fixed_masses=fixed_masses, fixed_lengths=fixed_lengths,
                                   hidden_per_size=hidden_per_size, seed=seed, cache_dir=cache_dir, true_max_steps=true_max_steps)
    for n, test in test_sets:
        hid = np.asarray(test["hid_idx"])
        if hid.size == 0:                          # fully observed size: nothing is predicted
            continue
        angle_cols.append(hid < n * dim)
        K = max(int(m["history_steps"]) for m in models)
        history = jnp.asarray(test["ys_true"][:, :K])          # the encoders read the first history_steps only

        def seed_fn(model, ys, history_steps, _test=test):
            return seed_initial_conditions(model, ys, _test["obs_idx"], hidden_indices=_test["hid_idx"],
                                           history_steps=history_steps, hidden_prior_fn=None,
                                           system_params=_test["params"], per_sample_params=_test["per_sample"])
        fast = eqx.filter_jit(seed_fn) if jit else None
        for i, m in enumerate(models):
            y0 = None
            if fast is not None:
                try:
                    y0 = fast(m["model"], history, int(m["history_steps"]))
                except Exception as e:             # fall back to the plain (uncompiled) call
                    print(f"note: compiled encoder call failed ({type(e).__name__}); using the plain call")
                    fast = None
            if y0 is None:
                y0 = seed_fn(m["model"], history, int(m["history_steps"]))
            preds[i].append(np.asarray(y0)[:, hid])
        if verbose:
            print(f"  n = {n}: hidden joint(s) {np.asarray(test['hidden']).tolist()}, {len(models)} models x {n_samples} test pendulums")
    return preds, angle_cols


def difference_matrix(preds, angle_cols, which=None):
    """Pairwise differences (pa._seed_distance_matrix: 0 = identical predictions, about 1.4 = unrelated,
    about 2 = mirrored) between the models with list positions `which` (default: all). The scale that
    makes angle and momentum comparable is computed from the chosen models only."""
    which = list(range(len(preds))) if which is None else list(which)
    if len(which) < 2:
        return np.zeros((len(which), len(which)))
    return pa._seed_distance_matrix([preds[i] for i in which], angle_cols)


# ── Selection ──────────────────────────────────────────────────────────────────

def screen_seeds(preds, angle_cols, seed_ids, all_seeds=range(100), group_size=10, n_candidates=3):
    """
    Apply the selection rule of this module (see the top of the file) to the predictions.
    all_seeds: every seed that was SUBMITTED (default 0..99); it defines the groups (consecutive blocks
    of group_size) and the number of unfinished runs per group (= submitted but not in seed_ids).
    Per group, with the finished seeds only: the n_candidates seeds with the smallest mean pairwise
    difference are the candidates (all of them if fewer finished); the winner is the candidate with the
    smallest mean difference to the other candidates (ties: the lowest seed number). A group with no
    finished seed has no winner.
    Returns dict(group_size, n_candidates, groups=[...], winners=[seed, ...]) where each group holds
    seeds_submitted, seeds_finished, n_unfinished, candidates, winner, D (differences between its finished
    seeds, in the order of seeds_finished), candidate_difference (mean pairwise difference of the
    candidates), winner_difference (mean difference of the winner to the other candidates) and
    group_difference (mean pairwise difference of all finished seeds, for comparison).
    """
    all_seeds = [int(s) for s in all_seeds]
    pos = {int(s): i for i, s in enumerate(seed_ids)}
    groups = []
    for g0 in range(0, len(all_seeds), int(group_size)):
        submitted = all_seeds[g0:g0 + int(group_size)]
        finished = [s for s in submitted if s in pos]
        entry = dict(seeds_submitted=submitted, seeds_finished=finished, n_unfinished=len(submitted) - len(finished),
                     candidates=[], winner=None, D=None, candidate_difference=None, winner_difference=None, group_difference=None)
        if finished:
            D = difference_matrix(preds, angle_cols, [pos[s] for s in finished])
            idx, score = pa._most_similar_subset(D, int(n_candidates)) if len(finished) > 1 else ([0], 0.0)
            idx = sorted(idx)
            to_others = [float(np.mean([D[a, b] for b in idx if b != a])) if len(idx) > 1 else 0.0 for a in idx]
            w = idx[int(np.argmin(to_others))]                   # argmin takes the first on a tie = the lowest seed
            entry.update(D=D, candidates=[finished[a] for a in idx], winner=finished[w],
                         candidate_difference=float(score), winner_difference=float(min(to_others)),
                         group_difference=float(D[np.triu_indices(len(finished), 1)].mean()) if len(finished) > 1 else 0.0)
        groups.append(entry)
    return dict(group_size=int(group_size), n_candidates=int(n_candidates), groups=groups,
                winners=[g["winner"] for g in groups if g["winner"] is not None])


def print_selection(result, method=""):
    """One line per group: finished / unfinished runs, the candidates, the winner and the differences."""
    print(f"{method}  ({result['n_candidates']} candidates per group of {result['group_size']})")
    print(f"{'group':>9} | {'finished':>8} | {'candidates':<16} | {'winner':>6} | {'candidates':>10} | {'whole group':>11}")
    for g in result["groups"]:
        name = f"{g['seeds_submitted'][0]}-{g['seeds_submitted'][-1]}"
        if g["winner"] is None:
            print(f"{name:>9} | {0:>8} | {'-- no finished run --':<16}")
            continue
        print(f"{name:>9} | {len(g['seeds_finished']):>5}/{len(g['seeds_submitted']):<2} | {str(g['candidates']):<16} | {g['winner']:>6} | "
              f"{g['candidate_difference']:>10.3f} | {g['group_difference']:>11.3f}")
    n_unf = sum(g["n_unfinished"] for g in result["groups"])
    print(f"winners: {result['winners']}   | unfinished runs in total: {n_unf}\n")


def save_selection(result, out_dir, method, extra=None):
    """
    Write out_dir/<method>.json (groups with finished / unfinished seeds, candidates, winner, difference
    matrices; plus `extra`, e.g. the test-set settings) and out_dir/<method>.txt (the winners as
    "3,17,22,..." for `sbatch --array=$(cat <method>.txt)%4`). Returns the two paths.
    """
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    groups = [{k: (np.asarray(v).round(6).tolist() if k == "D" and v is not None else v) for k, v in g.items()}
              for g in result["groups"]]
    payload = dict(method=method, rule=("per group of consecutive seeds: among the finished runs, the n_candidates seeds with "
                                        "the smallest mean pairwise difference of the encoders' hidden-IC predictions; winner = "
                                        "the candidate closest to the other candidates; every group's winner is kept"),
                   group_size=result["group_size"], n_candidates=result["n_candidates"], winners=result["winners"],
                   n_unfinished_total=int(sum(g["n_unfinished"] for g in result["groups"])), groups=groups)
    if extra:
        payload["settings"] = extra
    f_json, f_txt = out_dir / f"{method}.json", out_dir / f"{method}.txt"
    f_json.write_text(json.dumps(payload, indent=1))
    f_txt.write_text(",".join(str(int(s)) for s in result["winners"]) + "\n")
    print(f"saved {f_json} and {f_txt}")
    return f_json, f_txt


# ── Figures ────────────────────────────────────────────────────────────────────

def plot_matrix(D, names, ax=None, frame=(), bold=(), star=None, vmax=2.0, fontsize=10, annotate=True, title=None,
                tick_fontsize=None, title_fontsize=None, annot_fontsize=None, star_size=None, cmap="viridis",
                tick_every=1):
    """One difference matrix as a heat map (0 = identical, about 1.4 = unrelated, about 2 = mirrored,
    above 2 = further apart than a mirror, e.g. a constant offset of several spreads).
    names: tick labels; frame: positions whose mutual cells get a white frame (the candidates); bold:
    positions with bold tick labels; star: position marked with a star on the diagonal (the winner).
    vmax: upper end of the colour range (values above it get the top colour); None = the largest value in D.
    annotate: write the value in every cell. Font sizes: fontsize is the base; tick_fontsize (default
    fontsize - 1), title_fontsize (default fontsize), annot_fontsize (default fontsize - 4) and star_size
    (default fontsize + 3) override it for the single elements."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.8))
    tick_fontsize = fontsize - 1 if tick_fontsize is None else tick_fontsize
    title_fontsize = fontsize if title_fontsize is None else title_fontsize
    annot_fontsize = max(fontsize - 4, 5) if annot_fontsize is None else annot_fontsize
    star_size = fontsize + 3 if star_size is None else star_size
    if vmax is None:
        vmax = float(np.max(D)) if np.size(D) and float(np.max(D)) > 0 else 1.0
    S = len(names)
    im = ax.imshow(D, cmap=cmap, vmin=0.0, vmax=vmax)
    ax.set_xticks(range(S)); ax.set_yticks(range(S))
    if int(tick_every) > 1:
        # Write only every tick_every-th label: by the seed NUMBER when the names are numbers (so 2 = the
        # even seeds, also when a seed is missing from the group), otherwise by position. The small tick
        # marks stay at every row and column, so the unlabelled seeds can still be counted.
        def _keep(k, name):
            try:
                return int(name) % int(tick_every) == 0
            except ValueError:
                return k % int(tick_every) == 0
        names = [name if _keep(k, name) else "" for k, name in enumerate(names)]
    ax.set_xticklabels(names, fontsize=tick_fontsize); ax.set_yticklabels(names, fontsize=tick_fontsize)
    for i in bold:
        ax.get_xticklabels()[i].set_fontweight("bold"); ax.get_yticklabels()[i].set_fontweight("bold")
    for i in frame:
        for j in frame:
            if i != j:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="w", lw=1.8))
    if annotate:
        for i in range(S):
            for j in range(S):
                if i != j:
                    ax.text(j, i, f"{D[i, j]:.1f}", ha="center", va="center", fontsize=annot_fontsize,
                            color="w" if D[i, j] < 0.6 * vmax else "k")
    if star is not None:
        ax.text(star, star, "★", ha="center", va="center", fontsize=star_size, color="w")
    if title:
        ax.set_title(title, fontsize=title_fontsize)
    return im


def plot_groups(result, title=None, ncols=5, panel=3.3, fontsize=10, vmax=None, annotate=True, tick_fontsize=None,
                title_fontsize=None, annot_fontsize=None, cbar_fontsize=None, suptitle_fontsize=None, star_size=None,
                cbar_label="difference between hidden-IC predictions", h_pad=1.6, w_pad=None, cmap="viridis",
                cbar_width=0.012, cbar_pad=0.015, tick_every=1, bold_ticks=None):
    """
    All groups of one method: one difference matrix per group (finished seeds only), the candidates
    framed and bold, the winner marked with a star. Returns the figure.
    vmax: upper end of the SHARED colour range; None (default) = the largest difference in any group, so
    the colour bar covers the actual range of the numbers. annotate=False leaves the numbers out of the
    cells (the colours and the colour bar then carry the values).
    Font sizes: fontsize is the base; tick_fontsize (seed numbers), title_fontsize (panel titles),
    annot_fontsize (numbers in the cells), cbar_fontsize (colour-bar label and ticks), suptitle_fontsize
    (`title` above the figure) and star_size override it for the single elements.
    cbar_label: text next to the colour bar. h_pad / w_pad: vertical / horizontal padding between the
    panels in units of the font size (tight_layout); raise h_pad if a title touches the row above.
    The colour bar spans the full height of the panels (bottom of the lowest row to top of the highest);
    cbar_width = its width and cbar_pad = its distance from the panels, in fractions of the figure width.
    tick_every: write only every tick_every-th seed number on the axes (2 = the even seeds).
    bold_ticks: write the candidates' seed numbers in bold. None (default) = only when every number is
    shown (tick_every = 1); True / False = always / never. The frames and the star are drawn either way.
    """
    if bold_ticks is None:
        bold_ticks = int(tick_every) == 1
    groups = [g for g in result["groups"] if g["D"] is not None]
    cbar_fontsize = fontsize if cbar_fontsize is None else cbar_fontsize
    suptitle_fontsize = fontsize + 2 if suptitle_fontsize is None else suptitle_fontsize
    if vmax is None:
        vmax = max(float(np.max(g["D"])) for g in groups) or 1.0
    nrows = int(np.ceil(len(groups) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel * ncols + 0.8, panel * nrows + 0.5), squeeze=False)
    im = None
    for ax, g in zip(axes.ravel(), groups):
        fin = g["seeds_finished"]
        cand = [fin.index(s) for s in g["candidates"]]
        im = plot_matrix(g["D"], [str(s) for s in fin], ax=ax, frame=cand, bold=cand if bold_ticks else (), star=fin.index(g["winner"]), vmax=vmax,
                         fontsize=fontsize, annotate=annotate, tick_fontsize=tick_fontsize, title_fontsize=title_fontsize,
                         annot_fontsize=annot_fontsize, star_size=star_size, cmap=cmap, tick_every=tick_every,
                         #title=f"s. {g['seeds_submitted'][0]}-{g['seeds_submitted'][-1]}: winner {g['winner']}"
                              # + (f" ({g['n_unfinished']} unfinished)" if g["n_unfinished"] else "")
                            )
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=suptitle_fontsize)
    fig.tight_layout(rect=(0, 0, 0.94, 0.97 if title else 1), h_pad=h_pad, w_pad=w_pad)
    if im is not None:
        boxes = [ax.get_position() for ax in axes.ravel()[:len(groups)]]       # final panel positions (after tight_layout)
        y0, y1 = min(b.y0 for b in boxes), max(b.y1 for b in boxes)
        x0 = max(b.x1 for b in boxes) + float(cbar_pad)
        cbar = fig.colorbar(im, cax=fig.add_axes([x0, y0, float(cbar_width), y1 - y0]))
        cbar.set_label(cbar_label, fontsize=cbar_fontsize)
        cbar.ax.tick_params(labelsize=cbar_fontsize)
    return fig
