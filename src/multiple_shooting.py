"""
Multiple shooting with an amortised initial state (lattice experiments, mode B).

Plain ("single") shooting rolls the model out over a whole training trajectory and
compares with the data; on chaotic dynamics the loss landscape degrades quickly with
the horizon. Multiple shooting cuts every trajectory into K consecutive windows of W
steps, rolls each window out separately from its OWN starting state, and adds a
continuity penalty that the end of window k must match the start of window k+1.
Classically the starting states are free variables fitted per window; here they are
AMORTISED: every window is seeded exactly as the ordinary training does --
true observed nodes plus the hidden-IC encoder's estimate of the hidden nodes from
the window's own first ``history_steps`` -- so the continuity term pulls the learned
dynamics and the encoder towards agreeing with each other, on ALL nodes, hidden ones
included. That is a direct consistency signal for the hidden-node dynamics, which
the observed-only loss never gives.

Data layout. A bucket's trajectories are generated with K*(W-1)+1 steps (K windows
of W steps sharing their boundary points) and stay 3-D, (N, K*(W-1)+1, D), in the
bucket dict; ``split_into_windows`` turns them into (N, K, W, D) inside the training
loop. Consecutive windows share the boundary step, so the rollout of window k at its
last point and the seeded start of window k+1 refer to the same instant.

Used by ``src.training.train_curriculum_buckets(multiple_shooting=...)``.
"""
import jax
import jax.numpy as jnp

from src.training import angle_aware_mse, _wrap_to_pi


def n_windows_from_length(total_steps, window_steps):
    """K such that total_steps == K * (window_steps - 1) + 1 (raises if it does not fit)."""
    K, rem = divmod(int(total_steps) - 1, int(window_steps) - 1)
    if rem != 0 or K < 1:
        raise ValueError(f"trajectory length {total_steps} is not K*(W-1)+1 for window_steps W={window_steps}")
    return K


def split_into_windows(ys, window_steps):
    """(N, K*(W-1)+1, D) -> (N, K, W, D): consecutive windows sharing their boundary step."""
    W = int(window_steps)
    K = n_windows_from_length(ys.shape[1], W)
    starts = jnp.arange(K) * (W - 1)
    idx = starts[:, None] + jnp.arange(W)[None, :]            # (K, W)
    return ys[:, idx]                                          # (N, K, W, D)


def flatten_windows(ys_w):
    """(B, K, W, D) -> (B*K, W, D): every window becomes its own rollout."""
    B, K = ys_w.shape[:2]
    return ys_w.reshape(B * K, *ys_w.shape[2:])


def repeat_sample_params(sample_params, n_windows):
    """Per-trajectory parameter overrides (N, ...) -> (N*K, ...), window-major like flatten_windows."""
    if sample_params is None:
        return None
    return jax.tree_util.tree_map(lambda a: jnp.repeat(a, n_windows, axis=0), sample_params)


def multiple_shooting_terms(y0_flat, pred_flat, ys_w, obs_idx, angle_mask, weights, col_scale, col_scale_all,
                            full_window, angle_mask_all=None):
    """
    The two loss terms of amortised multiple shooting for one batch.

    y0_flat:   (B*K, D) seeded starting states of every window (true observed + encoder hidden)
    pred_flat: (B*K, H, D) model rollouts of every window over the current horizon H <= W
    ys_w:      (B, K, H, D) true windows (already cut to the horizon)
    obs_idx, angle_mask, weights, col_scale: as in the ordinary observed-only loss
    col_scale_all: (D,) per-column scales for the continuity term over ALL columns (None = raw)
    full_window: True when H == W, i.e. the rollout reaches the next window's start; the
                 continuity term is only defined then (0 otherwise).
    angle_mask_all: (D,) bool, True for PERIODIC columns (pendulum angles) over ALL state
                 columns; their boundary mismatch is wrapped onto (-pi, pi] before squaring,
                 exactly as angle_aware_mse does for the observed loss (theta = 3.1 and
                 theta = -3.1 are the same configuration, not 6.2 rad apart). None = no
                 periodic columns (spring systems): plain difference.

    Returns (observed_loss, continuity_loss): the observed-node MSE over all windows (the
    same quantity the ordinary training uses, so losses stay comparable) and the mean
    normalised squared mismatch between the end of window k and the start of window k+1.
    """
    B, K = ys_w.shape[:2]
    pred_w = pred_flat.reshape(B, K, *pred_flat.shape[1:])                    # (B, K, H, D)
    observed = angle_aware_mse(pred_w[..., obs_idx], ys_w[..., obs_idx], angle_mask, weights, col_scale)
    if not full_window or K < 2:
        return observed, jnp.zeros(())
    y0_w = y0_flat.reshape(B, K, -1)                                           # (B, K, D)
    end_k, start_k1 = pred_w[:, :-1, -1, :], y0_w[:, 1:, :]                    # (B, K-1, D) each
    diff = end_k - start_k1
    if angle_mask_all is not None:
        diff = jnp.where(jnp.asarray(angle_mask_all), _wrap_to_pi(diff), diff)
    if col_scale_all is not None:
        diff = diff / col_scale_all
    return observed, jnp.mean(diff ** 2)
