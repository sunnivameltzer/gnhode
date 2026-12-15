import warnings

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from src.models.ic_encoder import GraphICEncoder
from src.models.lattice_ic_encoder import LatticeGraphICEncoder
from src.models.pendulum_ic_encoder import PendulumGraphICEncoder


def _wrap_to_pi(x):
    """
    Fold an angle onto (-pi, pi].
    """
    return jnp.arctan2(jnp.sin(x), jnp.cos(x))


def angle_aware_mse(predicted, target, angle_col_mask=None, weights=None, col_scale=None):
    """
    MSE between two (..., n_obs) blocks, with PERIODIC columns compared on the circle.

    ``angle_col_mask`` is a boolean (n_obs,) array, True for the columns that are
    angles. Those columns' residual is wrapped onto (-pi, pi] before squaring; every
    other column (momenta, and — when the mask is None — all columns) uses the plain
    residual. With ``angle_col_mask=None`` this is exactly ``mse``, so callers that
    pass nothing (the mass-spring chain/grid) are unaffected.

    ``weights`` is an optional (n_obs,) array of per-column weights (see
    ``_observed_column_weights``). When given, the reduction is a WEIGHTED mean over
    the column axis (averaged normally over the leading batch/time axes) and is
    normalised by ``sum(weights)`` so its scale stays comparable to the unweighted
    mean. With ``weights=None`` the reduction is exactly ``jnp.mean(diff ** 2)``, so
    callers that pass nothing are unaffected.

    ``col_scale`` is an optional (n_obs,) array of per-column scales (typically the
    training-set standard deviation of each observed column, see
    ``compute_column_scales``). When given, each column's residual is DIVIDED by its
    scale before squaring, so every column contributes in units of its own spread:
    a loss of 1.0 then means "as good as predicting the mean" in every column, and
    high-variance columns (e.g. the pendulum's momenta, whose variance is ~100x that
    of the angles) no longer dominate the loss and the gradient. With
    ``col_scale=None`` the residual is used as-is (unchanged behaviour).
    """
    diff = predicted - target
    if angle_col_mask is not None:
        diff = jnp.where(angle_col_mask, _wrap_to_pi(diff), diff)
    if col_scale is not None:
        diff = diff / col_scale                                # (..., n_obs) / (n_obs,)
    diff_sq = diff ** 2
    if weights is None:
        return jnp.mean(diff_sq)
    w = jnp.broadcast_to(weights, diff_sq.shape)          # (n_obs,) -> (..., n_obs)
    return jnp.sum(w * diff_sq) / jnp.sum(w)


def compute_column_scales(train_data, observed_indices, eps=1e-3, angle_col_mask=None):
    """
    Per-observed-column standard deviation of the TRAINING data, used to normalise
    the loss (see ``angle_aware_mse(col_scale=...)``).

    Computed once, on the full-length training windows, so the metric is identical
    across curriculum stages and ``val_full`` stays comparable. Floored at ``eps`` so
    a near-constant column cannot blow the loss up.

    ``angle_col_mask`` (boolean (n_obs,), True for periodic columns) makes the angle
    columns' std consistent with the wrapped residual the loss uses: the stored
    trajectories are UNWRAPPED, so once a bob loops over (|theta| > pi) the raw std
    of that column is inflated by the accumulated turns and would silently
    down-weight exactly the column that matters. Angle columns are therefore folded
    onto (-pi, pi] before the std is taken. For swings that never reach pi this is
    identical to the plain std. None -> plain std.

    Args:
        train_data:       (N, T, state_dim) training trajectories/windows.
        observed_indices: (n_obs,) observed state indices (the loss columns).
        eps:              lower bound on the returned scales.
        angle_col_mask:   optional (n_obs,) bool, True where the observed column is an angle.

    Returns:
        (n_obs,) array of positive scales aligned with ``observed_indices``.
    """
    observed_indices = jnp.asarray(observed_indices)
    x = train_data[..., observed_indices].reshape(-1, int(observed_indices.shape[0]))
    if angle_col_mask is not None:
        x = jnp.where(jnp.asarray(angle_col_mask), _wrap_to_pi(x), x)
    return jnp.maximum(x.std(axis=0), eps)


def per_column_mse(predicted, target, angle_col_mask=None):
    """
    UNnormalised per-column MSE, shape (n_obs,), averaged over batch and time
    (angle columns wrapped like in ``angle_aware_mse``). Logged as a diagnostic so
    the raw error split between e.g. angles and momenta stays visible even when
    the training loss itself is column-normalised.
    """
    diff = predicted - target
    if angle_col_mask is not None:
        diff = jnp.where(angle_col_mask, _wrap_to_pi(diff), diff)
    return jnp.mean(diff ** 2, axis=tuple(range(diff.ndim - 1)))


def _observed_column_weights(node_weights, observed_indices, n_nodes, dim):
    """
    Expand a per-NODE weight vector to per-observed-COLUMN weights aligned with
    ``observed_indices``, ready to hand to ``angle_aware_mse``.

    ``node_weights`` is a full-length (n_nodes,) array indexed by absolute node id:
    node i's weight applies to BOTH its position and momentum columns (weighting is
    per node, not per column). Only OBSERVED nodes' weights ever enter the loss,
    because the gather below indexes ``node_weights`` through ``observed_indices``;
    a hidden node is never in that index set, so its weight has no effect no matter
    what it is. A non-neutral (!= 1) weight on a node that is not observed usually
    signals a mistake, so a warning is emitted for it.

    Returns None when ``node_weights`` is None (caller then uses an unweighted mean).
    """
    if node_weights is None:
        return None
    node_weights = jnp.asarray(node_weights, dtype=float)
    observed_indices = jnp.asarray(observed_indices)
    # Flat state layout [q_0..q_{n-1}, p_0..p_{n-1}] with ``dim`` comps per node:
    # the node owning flat index s is (s mod (n*dim)) // dim (the mod strips the
    # momentum-block offset so q_i and p_i map to the same node i).
    node_of_col = (observed_indices % (n_nodes * dim)) // dim
    observed_nodes = {int(n) for n in jnp.unique(node_of_col)}
    for i in range(n_nodes):
        if i not in observed_nodes and float(node_weights[i]) != 1.0:
            warnings.warn(
                f"node_weights[{i}] = {float(node_weights[i])} but node {i} is not "
                f"observed; this weight is ignored (hidden nodes never enter the loss).",
                stacklevel=2,
            )
    return node_weights[node_of_col]


def mass_indices_to_state_indices(mass_indices, n_nodes, dim):
    """
    Map a list of *mass* indices to the flat *state-vector* indices that hold
    both the position and momentum components of those masses.

    The state vector is laid out as
        [q_0, ..., q_{n_nodes-1}, p_0, ..., p_{n_nodes-1}]
    where each q_i and p_i is a contiguous ``dim``-dimensional block (see
    ``src.sampling``). For a mass ``m`` the observed components are therefore:
        positions: m*dim + k                    for k in 0..dim-1
        momenta:   n_nodes*dim + m*dim + k      for k in 0..dim-1

    Example (chain: dim=1, n_nodes=5, mass_indices=[0, 2, 4]):
        -> [0, 2, 4, 5, 7, 9]     (q0,q2,q4, p0,p2,p4)
    Example (grid:  dim=2, n_nodes=6, mass_indices=[0, 2]):
        -> [0, 1, 4, 5, 12, 13, 16, 17]

    Args:
        mass_indices: iterable of mass indices to observe (e.g. [0, 2, 4]).
        n_nodes:     total number of masses in the system.
        dim:          spatial dimension per mass (1 for chain, 2 for grid/ring).

    Returns:
        jnp.ndarray of sorted flat state indices (dtype int), observing both
        q and p for every requested mass.
    """
    mass_indices = jnp.asarray(mass_indices, dtype=int)
    offsets = jnp.arange(dim)                                    # (dim,)
    pos = mass_indices[:, None] * dim + offsets[None, :]                  # positions
    mom = n_nodes * dim + mass_indices[:, None] * dim + offsets[None, :]  # momenta
    return jnp.sort(jnp.concatenate([pos.reshape(-1), mom.reshape(-1)]))


def create_optimizer(learning_rate, lr_schedule, n_train_samples, batch_size, epochs,
                     max_grad_norm=1.0):

    def _wrap(opt):
        # Clip the global gradient norm BEFORE the Adam update. Without this a
        # diverging model grows H (and hence ∇H) unboundedly, making the learned
        # ODE field stiff/explosive and unintegrable (the max-steps solver errors).
        # Set max_grad_norm to None/0 to disable.
        if max_grad_norm is not None and max_grad_norm > 0:
            return optax.chain(optax.clip_by_global_norm(max_grad_norm), opt)
        return opt

    if lr_schedule is None:
        return _wrap(optax.adam(learning_rate=learning_rate)), None
    
    schedule_type = lr_schedule.get('type', 'step_decay')
    decay_rate = lr_schedule.get('decay_rate', 0.5)
    decay_epochs = lr_schedule.get('decay_epochs', 200)
    
    steps_per_epoch = n_train_samples // batch_size
    decay_steps = decay_epochs * steps_per_epoch
    
    if schedule_type == 'exponential_decay':
        schedule = optax.exponential_decay(
            init_value=learning_rate,
            transition_steps=decay_steps,
            decay_rate=decay_rate,
            staircase=True
        )
    elif schedule_type == 'step_decay':
        schedule = optax.piecewise_constant_schedule(
            init_value=learning_rate,
            boundaries_and_scales={
                i * decay_steps: decay_rate 
                for i in range(1, epochs // decay_epochs + 1)
            }
        )
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")
    
    return _wrap(optax.adam(learning_rate=schedule)), schedule


def seed_initial_conditions(model, trajectories, observed_indices,
                            hidden_indices=None, history_steps=None,
                            hidden_prior_fn=None, system_params=None,
                            per_sample_params=None):
    """
    Build the rollout's initial condition for a batch of trajectories.

    Mode A (``model`` has no ``.encoder``): the true full initial state,
    ``trajectories[:, 0]``.

    Mode B (``model`` is a LearnedICModelWrapper, so it has ``.encoder``): observed nodes keep
    their TRUE t=0 values; the hidden nodes' t=0 values are reconstructed as
    ``hidden_prior_fn(y0) + encoder(...)`` — a physics prior plus the encoder's
    learned correction. The true hidden values are never read. Two encoder types:
      - HiddenICEncoder (flat MLP): fed the flat observed history.
      - GraphICEncoder / LatticeGraphICEncoder / PendulumGraphICEncoder (message
        passing): fed per-node
        histories + the graph (``system_params``); size-agnostic. Needs
        system_params to be passed in.

    ``per_sample_params``: None, or the dict ``{field: (B, ...)}`` of per-trajectory
    overrides of ``system_params`` (the same object the integrator receives, e.g.
    ``{"masses": (B, n_nodes), "lengths": (B, n_nodes)}``). The graph encoders read
    masses / lengths / m_cumul as node and edge features, so each trajectory's
    history is encoded with ITS OWN parameters — the ones its rollout uses — rather
    than the shared ``system_params``. None = every trajectory uses ``system_params``.

    This is shared by training and by evaluation (the notebook) so the two cannot
    drift. ``trajectories`` has shape (B, T, state_dim); returns (B, state_dim).
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:                                  # mode A
        return trajectories[:, 0]

    y0_true = trajectories[:, 0]
    prior = jax.vmap(hidden_prior_fn)(y0_true) if hidden_prior_fn is not None else 0.0

    if isinstance(encoder, (GraphICEncoder, LatticeGraphICEncoder, PendulumGraphICEncoder)):
        # ── Graph encoder (spring or pendulum): per-node (q, p) via message passing ─
        n_nodes   = int(jnp.asarray(system_params.masses).shape[0])
        state_dim = trajectories.shape[-1]
        dim       = state_dim // (2 * n_nodes)
        # A node is observed iff its position state-index (node*dim) is observed.
        q_state_of_node = jnp.arange(n_nodes) * dim
        observed_mask = jnp.isin(q_state_of_node, jnp.asarray(observed_indices)).astype(y0_true.dtype)

        def _reconstruct(traj, overrides):
            # This trajectory's system params: the shared ones, with any per-sample
            # fields (masses, lengths, ...) swapped in — same rule as run_batch.
            params_i = system_params
            if overrides is not None:
                for name, value in overrides.items():
                    params_i = eqx.tree_at(lambda sp: getattr(sp, name), params_i, value)
            W = traj[:history_steps]                                          # (K, state_dim)
            q_win = W[:, :n_nodes * dim].reshape(history_steps, n_nodes, dim).transpose(1, 0, 2)
            p_win = W[:, n_nodes * dim:].reshape(history_steps, n_nodes, dim).transpose(1, 0, 2)
            node_hist = jnp.concatenate([q_win, p_win], axis=-1)             # (n_nodes, K, 2*dim)
            node_hist = node_hist * observed_mask[:, None, None]            # zero HIDDEN rows (unknown)
            out = encoder(node_hist, observed_mask, params_i)               # (n_nodes, 2*dim)
            # per-node (q, p) -> a full flat state, then read the hidden slots.
            return jnp.concatenate([out[:, :dim].reshape(-1), out[:, dim:].reshape(-1)])
        if per_sample_params is None:
            full = jax.vmap(lambda traj: _reconstruct(traj, None))(trajectories)
        else:
            full = jax.vmap(_reconstruct)(trajectories, per_sample_params)   # dict mapped over axis 0
        correction = full[:, hidden_indices]                                 # (B, n_hidden)
        hidden_ic = prior + correction
    else:
        # ── Flat MLP encoder (size-specific) ──────────────────────────────────
        obs_history = trajectories[:, :history_steps][..., observed_indices]  # (B, K, n_obs)
        hidden_ic = prior + jax.vmap(encoder)(obs_history)                    # (B, n_hidden)

    def _assemble(y0t, h):
        y0 = jnp.zeros_like(y0t)
        y0 = y0.at[observed_indices].set(y0t[observed_indices])  # observed = TRUE (allowed)
        return y0.at[hidden_indices].set(h)                      # hidden = prior + encoder
    return jax.vmap(_assemble)(y0_true, hidden_ic)


def train(
    batch_size, 
    epochs, 
    key, 
    run_fn, 
    system_params, 
    model_params, 
    model_static, 
    train_data, 
    val_data,
    learning_rate=1e-3,
    lr_schedule=None,
    max_grad_norm=1.0,
    optimizer=None,
    optimizer_state=None,
    schedule=None,
    global_step_offset=0,
    return_optimizer_state=False,
    observed_indices=None,
    per_sample_params=None,
    val_per_sample_params=None,
    print_every=25,
    history_steps=None,
    hidden_indices=None,
    hidden_prior_fn=None,
    angle_indices=None,
    node_weights=None,
    run_fn_full=None,
    val_data_full=None,
    loss_normalization="none",
    col_scale=None,
):
    """
    ``loss_normalization``: "none" (plain MSE, original behaviour) or "column_std"
    (each observed column's residual divided by its training-set std, see
    ``compute_column_scales``). ``col_scale`` lets the caller (``train_curriculum``)
    pass precomputed scales so that all stages share one metric; when it is None and
    normalisation is requested, the scales are computed here from ``train_data``.

    ``per_sample_params`` / ``val_per_sample_params``: None, or a dict
    ``{field_name: (N, ...) array}`` of per-trajectory overrides of
    ``system_params`` fields (e.g. ``{"masses": (N, n_nodes)}``), aligned with
    ``train_data`` / ``val_data`` along axis 0. Sliced per minibatch and forwarded
    to ``run_fn`` so every trajectory is rolled out with its own parameters.

    Besides the losses, the returned ``losses`` dict now also carries per-epoch
    optimizer diagnostics: ``grad_norm_mean`` / ``grad_norm_max`` (global gradient
    norm BEFORE clipping) and ``clip_frac`` (fraction of steps whose norm exceeded
    ``max_grad_norm``, i.e. how often clipping was active), plus ``val_per_column``
    (unnormalised per-observed-column validation MSE, one row per epoch).
    """

    if observed_indices is None:
        observed_indices = jnp.arange(val_data.shape[-1])  # default: all state components are observed

    # Which columns of the observed block are ANGLES (periodic). When angle_indices
    # is given (the pendulum), those columns' loss residual is wrapped onto (-pi, pi]
    # so a swing past +-pi is not miscounted as a huge error. None (chain/grid) ->
    # the loss is the plain MSE, unchanged.
    angle_col_mask = None
    if angle_indices is not None:
        angle_col_mask = jnp.isin(jnp.asarray(observed_indices), jnp.asarray(angle_indices))

    # Per-column loss normalisation (see angle_aware_mse / compute_column_scales).
    if loss_normalization not in ("none", "column_std"):
        raise ValueError(
            f"Unknown loss_normalization '{loss_normalization}'; expected 'none' or 'column_std'."
        )
    if loss_normalization == "column_std" and col_scale is None:
        col_scale = compute_column_scales(train_data, observed_indices, angle_col_mask=angle_col_mask)
    if loss_normalization == "none":
        col_scale = None


    # Optional per-node loss weighting. ``node_weights`` is a full-length (n_nodes,)
    # vector (node i's weight covers both its q and p columns); expand it to the
    # observed-column layout once here. None -> unweighted mean, unchanged behaviour.
    n_nodes = int(jnp.asarray(system_params.masses).shape[0])
    dim = val_data.shape[-1] // (2 * n_nodes)
    loss_col_weights = _observed_column_weights(node_weights, observed_indices, n_nodes, dim)

    def _seed_initial_conditions(model, trajectories, sample_params=None):
        """Thin wrapper over the module-level seed_initial_conditions, capturing this
        run's observed/hidden indices, history length K, and prior function.
        ``sample_params`` is the batch's slice of per_sample_params (or None)."""
        return seed_initial_conditions(
            model, trajectories, observed_indices,
            hidden_indices=hidden_indices,
            history_steps=history_steps,
            hidden_prior_fn=hidden_prior_fn,
            system_params=system_params,
            per_sample_params=sample_params,
        )

    # Optimizer/schedule/state: use the ones passed in (so Adam moments and the
    # LR-schedule step can be carried ACROSS curriculum stages), or build a fresh
    # one here when none is given (standalone / legacy per-stage use).
    if optimizer is None:
        optimizer, schedule = create_optimizer(
            learning_rate=learning_rate,
            lr_schedule=lr_schedule,
            n_train_samples=len(train_data),
            batch_size=batch_size,
            epochs=epochs,
            max_grad_norm=max_grad_norm,
        )
        optimizer_state = optimizer.init(model_params)
    
    @eqx.filter_jit
    def predict_trajectories(model_params, model_static, initial_conditions, sample_params=None):
        """
        Predict full state trajectories from initial conditions.

        ``sample_params`` (None, or a dict of (N, ...) per-trajectory parameter
        overrides aligned with ``initial_conditions``) is forwarded to the
        integrator so each trajectory can be rolled out with its own parameters.
        """
        model = eqx.combine(model_params, model_static)
        dynamics_model = getattr(model, "dynamics", model)   # LearnedICModelWrapper -> its .dynamics; bare model -> itself
        return run_fn(dynamics_model, system_params, initial_conditions, sample_params)

    # Optional full-horizon rollout, used only to log a full-length validation
    # loss (val_full) each epoch — independent of the current curriculum stage's
    # shorter run_fn above. Only built when run_fn_full is provided.
    predict_full = None
    if run_fn_full is not None:
        @eqx.filter_jit
        def predict_full(model_params, model_static, initial_conditions, sample_params=None):
            model = eqx.combine(model_params, model_static)
            dynamics_model = getattr(model, "dynamics", model)
            return run_fn_full(dynamics_model, system_params, initial_conditions, sample_params)

    @eqx.filter_value_and_grad
    def compute_loss(model_params, model_static, batch_trajectories, batch_params=None):
        """
        Compute MSE loss on observed state components only.

        The rollout is seeded by ``_seed_initial_conditions``: the true full state
        in mode A, or (mode B) the true observed nodes plus encoder-reconstructed
        hidden nodes. The loss is masked to ``observed_indices`` either way.
        """
        model = eqx.combine(model_params, model_static)
        initial_conditions = _seed_initial_conditions(model, batch_trajectories, batch_params)
        predicted_trajectories = predict_trajectories(
            model_params, model_static, initial_conditions, batch_params
        )

        predicted_observed = predicted_trajectories[..., observed_indices]
        target_observed = batch_trajectories[..., observed_indices]

        return angle_aware_mse(predicted_observed, target_observed, angle_col_mask, loss_col_weights, col_scale)

    @eqx.filter_jit
    def training_step(model_params, model_static, optimizer_state, batch_trajectories, batch_params=None):
        """Perform one gradient update step. Also returns the global gradient norm
        measured BEFORE the optimizer (i.e. before any clipping inside it)."""
        loss, gradients = compute_loss(model_params, model_static, batch_trajectories, batch_params)
        grad_norm = optax.global_norm(gradients)
        updates, optimizer_state = optimizer.update(
            gradients, optimizer_state, model_params
        )
        model_params = eqx.apply_updates(model_params, updates)
        return model_params, optimizer_state, loss, grad_norm
    
    # Training loop
    if lr_schedule:
        print(f"LR schedule: {lr_schedule['type']}, decay={lr_schedule['decay_rate']} every {lr_schedule['decay_epochs']} epochs")
    
    # --- Loss logging ---
    train_losses = []
    val_losses = []
    val_full_losses = []  # full-horizon val loss (run_fn_full), independent of stage horizon
    lrs = []  # will stay empty if schedule is None
    grad_norm_means, grad_norm_maxs, clip_fracs = [], [], []   # pre-clip gradient-norm diagnostics
    val_per_column_hist = []                                   # unnormalised per-column val MSE per epoch
    clip_threshold = max_grad_norm if (max_grad_norm is not None and max_grad_norm > 0) else None

    for epoch in range(1, epochs + 1):
        # Shuffle training data for this epoch
        key, subkey = jax.random.split(key)
        
        batch_losses = []
        batch_gnorms = []
        # Train on all batches. We permute by index so that per-sample parameters
        # (if any) stay aligned with their trajectories inside each minibatch.
        N = train_data.shape[0]
        perm_idx = jax.random.permutation(subkey, N)
        for i in range(0, N, batch_size):
            idx = perm_idx[i:i + batch_size]
            batch = train_data[idx]
            # Slice every per-sample array (dict of (N, ...) arrays) by the same indices.
            batch_params = (None if per_sample_params is None
                            else jax.tree_util.tree_map(lambda a: a[idx], per_sample_params))
            model_params, optimizer_state, train_loss, grad_norm = training_step(
                model_params, model_static, optimizer_state, batch, batch_params
            )
            batch_losses.append(train_loss)
            batch_gnorms.append(grad_norm)
        
        # Mean epoch train loss (convert JAX scalars -> Python float)
        train_loss_epoch = float(jnp.mean(jnp.stack(batch_losses)))
        train_losses.append(train_loss_epoch)

        # Gradient-norm diagnostics (pre-clip). clip_frac = how often clipping fired;
        # ~0 means the clip is a rare spike guard, ~1 means it is active on every step.
        gnorms = jnp.stack(batch_gnorms)
        grad_norm_means.append(float(jnp.mean(gnorms)))
        grad_norm_maxs.append(float(jnp.max(gnorms)))
        clip_fracs.append(float(jnp.mean(gnorms > clip_threshold)) if clip_threshold is not None else 0.0)

        # Compute validation loss. Seed the val ICs the SAME way as training
        # (mode A: true IC; mode B: encoder-reconstructed hidden nodes), using the
        # current weights — so this is recomputed each epoch as the encoder learns.
        val_model = eqx.combine(model_params, model_static)
        val_initial_conditions = _seed_initial_conditions(val_model, val_data, val_per_sample_params)
        val_predictions = predict_trajectories(
            model_params, model_static, val_initial_conditions, val_per_sample_params
        )
        val_loss = angle_aware_mse(
            val_predictions[..., observed_indices],
            val_data[..., observed_indices],
            angle_col_mask,
            loss_col_weights,
            col_scale,
        )
        
        val_loss_epoch = float(val_loss)
        val_losses.append(val_loss_epoch)

        # Unnormalised per-column val MSE (diagnostic: which columns carry the error).
        val_per_column_hist.append([
            float(v) for v in per_column_mse(
                val_predictions[..., observed_indices], val_data[..., observed_indices], angle_col_mask
            )
        ])

        # Full-horizon validation loss: roll the model out over the ENTIRE
        # window/trajectory (run_fn_full + untruncated val_data_full), regardless
        # of this stage's shorter horizon, so the "val_full" curve is comparable
        # ACROSS curriculum stages. Guarded: an under-trained model can make the
        # full rollout stiff/unintegrable in early stages, and this is only a
        # diagnostic, so a failed rollout is logged as NaN rather than crashing.
        val_full_epoch = None
        if predict_full is not None and val_data_full is not None:
            try:
                vfull_ics = _seed_initial_conditions(val_model, val_data_full, val_per_sample_params)
                vfull_pred = predict_full(
                    model_params, model_static, vfull_ics, val_per_sample_params
                )
                vfull = angle_aware_mse(
                    vfull_pred[..., observed_indices],
                    val_data_full[..., observed_indices],
                    angle_col_mask,
                    loss_col_weights,
                    col_scale,
                )
                val_full_epoch = float(vfull)
            except Exception:
                val_full_epoch = float("nan")
            val_full_losses.append(val_full_epoch)

        # --- track LR  ---
        current_lr = None
        if schedule is not None:
            current_step = global_step_offset + epoch * (len(train_data) // batch_size)
            current_lr = float(schedule(current_step))
            lrs.append(current_lr)

        # Print progress
        if epoch % print_every == 0 or epoch == 1:
            if schedule is not None:
                current_step = global_step_offset + epoch * (len(train_data) // batch_size)
                current_lr = schedule(current_step)
                print(
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Train Loss: {float(train_loss):.6f} | "
                    f"Val Loss: {float(val_loss):.6f} | "
                    f"LR: {float(current_lr):.2e}"
                )
            else:
                print(
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Train Loss: {float(train_loss):.6f} | "
                    f"Val Loss: {float(val_loss):.6f}"
                )
            if val_full_epoch is not None:
                print(
                    f"           Val Loss (full horizon): {val_full_epoch:.6f}"
                )
            print(
                f"           grad norm (pre-clip) mean {grad_norm_means[-1]:.3e} | "
                f"max {grad_norm_maxs[-1]:.3e} | clipped {100 * clip_fracs[-1]:.0f}% of steps"
                + (f" (clip = {clip_threshold})" if clip_threshold is not None else "")
            )
            n_nonfinite = int(jnp.sum(~jnp.isfinite(gnorms)))
            if n_nonfinite:
                # A non-finite global norm makes clip_by_global_norm scale the update by
                # clip/inf = 0, i.e. the parameters silently FREEZE for that step.
                print(f"           WARNING: {n_nonfinite} step(s) this epoch had a non-finite "
                      "gradient norm (update skipped by the clip -> parameters frozen on those steps)")
    
    losses = {
        "train": train_losses,
        "val": val_losses,
        "grad_norm_mean": grad_norm_means,
        "grad_norm_max": grad_norm_maxs,
        "clip_frac": clip_fracs,
        "val_per_column": val_per_column_hist,
    }
    if val_full_losses:
        losses["val_full"] = val_full_losses
    if schedule is not None:
        losses["lr"] = lrs

    print("\nTraining complete!")
    if return_optimizer_state:
        return model_params, model_static, optimizer_state, losses
    return model_params, model_static, losses


def epochs_per_stage(epochs, n_stages):
    """
    Normalise the ``epochs`` setting to one integer per curriculum stage.

    ``epochs`` may be a single int (every stage trains that many epochs — the
    original behaviour) or a sequence with exactly one entry per stage, so that
    later, longer-horizon stages can get more epochs than the early ones (e.g.
    ``[30, 30, 50, 80, 150]``). A sequence of the wrong length raises, because
    the number of stages is derived from ``curriculum_fractions`` (duplicates are
    removed and the full horizon is always appended) and silently recycling
    entries would hide a mismatch.
    """
    if isinstance(epochs, (int, float)) and not isinstance(epochs, bool):
        return [int(epochs)] * n_stages
    per_stage = [int(e) for e in epochs]
    if len(per_stage) != n_stages:
        raise ValueError(
            f"training.epochs has {len(per_stage)} entries but the curriculum has "
            f"{n_stages} stages (after de-duplicating curriculum_fractions and appending "
            f"the full horizon). Give one entry per stage or a single number."
        )
    if any(e < 1 for e in per_stage):
        raise ValueError(f"every entry of training.epochs must be >= 1, got {per_stage}.")
    return per_stage


def fractions_to_horizons(curriculum_fractions, total_steps):
    """
    Convert a list of fractions (e.g. [0.2, 0.6, 1.0]) into integer rollout
    horizons (numbers of time steps), given the full trajectory length.

    Each horizon is at least 2 steps and at most total_steps. Duplicates are
    removed, the result is sorted ascending, and the full horizon (total_steps)
    is always included as the final stage.

    Example: fractions=[0.2, 0.6, 1.0], total_steps=101 -> [20, 61, 101].
    """
    horizons = sorted({
        min(total_steps, max(2, int(round(f * total_steps))))
        for f in curriculum_fractions
    })
    if not horizons or horizons[-1] != total_steps:
        horizons.append(total_steps)
    return horizons


def train_curriculum(
    *,
    ts,
    build_run_fn,
    train_data,
    val_data,
    system_params,
    model_params,
    model_static,
    key,
    batch_size,
    epochs,
    learning_rate,
    curriculum_fractions,
    lr_schedule=None,
    max_grad_norm=1.0,
    observed_indices=None,
    per_sample_params=None,
    val_per_sample_params=None,
    print_every=25,
    save_checkpoint=None,
    history_steps=None,
    hidden_indices=None,
    hidden_prior_fn=None,
    angle_indices=None,
    node_weights=None,
    reset_optimizer_per_stage=False,
    loss_normalization="none",
):
    """
    Rollout-horizon curriculum: train on an increasing fraction of the trajectory,
    warm-starting each stage from the parameters of the previous stage.

    Stages are derived from ``curriculum_fractions`` (fractions of the number of
    time steps in ``ts``). Use ``curriculum_fractions=[1.0]`` for a single
    full-horizon stage, i.e. no curriculum.

    Args:
        ts:                   Full time grid, shape (total_steps,).
        build_run_fn:         Callable ts_stage -> run_fn. Lets this helper stay
                              independent of the specific integrator / vector field
                              (e.g. lambda t: integrate_vector_field(t, vf)).
        train_data, val_data: Trajectory batches, shape (N, total_steps, state_dim).
        system_params:        System parameters passed through to run_fn.
        model_params/_static: Equinox partitioned model (warm-started across stages).
        key:                  JAX PRNG key.
        batch_size:           Minibatch size.
        epochs:               Epochs per stage: a single int (same for every stage) or
                              a list with one entry per stage, e.g. [30, 30, 50, 80, 150]
                              to spend most of the budget on the long-horizon stages.
                              See ``epochs_per_stage``. Recorded in ``losses["stage_epochs"]``.
        learning_rate:        Base learning rate.
        curriculum_fractions: List of fractions of total_steps, e.g. [0.2, 0.6, 1.0].
        lr_schedule:          Optional schedule dict (see create_optimizer); the
                              optimizer (and its schedule) is reset at each stage.
        observed_indices:     Observed state components (None = fully observed).
        node_weights:         Optional (n_nodes,) per-node loss weights, forwarded to
                              ``train``. Node i's weight covers its q and p columns;
                              entries for hidden (unobserved) nodes are ignored.
        loss_normalization:   "none" (plain MSE) or "column_std": divide every observed
                              column's residual by its training-set std, computed ONCE
                              here on the full-length training windows so that every
                              stage (and val_full) uses the same metric. The scales are
                              returned in ``losses["col_scale"]`` so the evaluation code
                              can reproduce the training metric exactly.
        print_every:          Print cadence inside each stage.
        save_checkpoint:      Optional callable
                              ``fn(model_params, model_static, losses_so_far, stage, horizon)``
                              invoked after EACH completed stage. Lets the caller
                              persist the model as training progresses, so that a
                              crash in a later stage (e.g. the solver hitting
                              max_steps at the full horizon) still leaves the last
                              good model on disk instead of losing the whole run.

    Returns:
        (model_params, model_static, losses) where ``losses`` keeps the same schema
        as ``train`` — {"train": [...], "val": [...]} plus "lr" if a schedule is used —
        with the per-stage curves concatenated in stage order.
    """
    total_steps = int(ts.shape[0])
    horizons = fractions_to_horizons(curriculum_fractions, total_steps)
    stage_epochs = epochs_per_stage(epochs, len(horizons))

    # Mode B needs the first `history_steps` observed steps available in EVERY
    # stage, so K must fit inside the shortest curriculum horizon.
    if history_steps is not None and history_steps > horizons[0]:
        raise ValueError(
            f"history_steps (K={history_steps}) exceeds the shortest curriculum "
            f"horizon ({horizons[0]} steps). Reduce K or raise curriculum_fractions[0]."
        )

    losses = {"train": [], "val": [], "val_full": [],
              "grad_norm_mean": [], "grad_norm_max": [], "clip_frac": [], "val_per_column": [],
              "stage_epochs": list(stage_epochs)}   # epochs per stage (for stage boundaries in plots)
    lrs = []

    # Per-column loss scales, computed once on the FULL training windows (not per
    # stage) so that the loss/val/val_full metric is identical in every stage.
    obs_for_scale = observed_indices if observed_indices is not None else jnp.arange(train_data.shape[-1])
    angle_mask_for_scale = (jnp.isin(jnp.asarray(obs_for_scale), jnp.asarray(angle_indices))
                            if angle_indices is not None else None)
    col_scale = (compute_column_scales(train_data, obs_for_scale, angle_col_mask=angle_mask_for_scale)
                 if loss_normalization == "column_std" else None)
    if col_scale is not None:
        print("Loss normalisation: column_std | per-observed-column scales:",
              [f"{float(c):.3g}" for c in col_scale])
        losses["col_scale"] = [float(c) for c in col_scale]

    # Full time grid rollout, reused every epoch to log val_full (comparable across stages).
    run_fn_full = build_run_fn(ts)

    # LR / optimizer handling across curriculum stages:
    #  - Continuous (default): build ONE optimizer + schedule spanning the whole run
    #    and carry its state (Adam moments + schedule step) across stages -> no hot LR
    #    reset or moment reset at stage boundaries.
    #  - Legacy (reset_optimizer_per_stage=True): rebuild a fresh optimizer + schedule
    #    each stage (previous behaviour), kept for A/B comparison.
    steps_per_epoch = max(1, len(train_data) // batch_size)
    optimizer = optimizer_state = schedule = None
    global_step_offset = 0
    if not reset_optimizer_per_stage:
        optimizer, schedule = create_optimizer(
            learning_rate=learning_rate, lr_schedule=lr_schedule,
            n_train_samples=len(train_data), batch_size=batch_size,
            epochs=sum(stage_epochs), max_grad_norm=max_grad_norm,
        )
        optimizer_state = optimizer.init(model_params)

    for stage, (horizon, n_epochs) in enumerate(zip(horizons, stage_epochs), start=1):
        print(
            f"\n=== Curriculum stage {stage}/{len(horizons)} | "
            f"horizon {horizon}/{total_steps} steps | {n_epochs} epochs ==="
        )
        run_fn = build_run_fn(ts[:horizon])

        if reset_optimizer_per_stage:
            optimizer, schedule = create_optimizer(
                learning_rate=learning_rate, lr_schedule=lr_schedule,
                n_train_samples=len(train_data), batch_size=batch_size,
                epochs=n_epochs, max_grad_norm=max_grad_norm,
            )
            optimizer_state = optimizer.init(model_params)
            global_step_offset = 0

        key, subkey = jax.random.split(key)
        model_params, model_static, optimizer_state, stage_losses = train(
            batch_size=batch_size,
            epochs=n_epochs,
            key=subkey,
            run_fn=run_fn,
            system_params=system_params,
            model_params=model_params,
            model_static=model_static,
            train_data=train_data[:, :horizon],
            val_data=val_data[:, :horizon],
            optimizer=optimizer,
            optimizer_state=optimizer_state,
            schedule=schedule,
            global_step_offset=global_step_offset,
            max_grad_norm=max_grad_norm,   # for the clip_frac diagnostic (the optimizer above already clips at this value)
            return_optimizer_state=True,
            observed_indices=observed_indices,
            per_sample_params=per_sample_params,
            val_per_sample_params=val_per_sample_params,
            print_every=print_every,
            history_steps=history_steps,
            hidden_indices=hidden_indices,
            hidden_prior_fn=hidden_prior_fn,
            angle_indices=angle_indices,
            node_weights=node_weights,
            run_fn_full=run_fn_full,
            val_data_full=val_data,
            loss_normalization=loss_normalization,
            col_scale=col_scale,
        )
        losses["train"] += stage_losses["train"]
        losses["val"] += stage_losses["val"]
        losses["val_full"] += stage_losses.get("val_full", [])
        for k in ("grad_norm_mean", "grad_norm_max", "clip_frac", "val_per_column"):
            losses[k] += stage_losses.get(k, [])
        if "lr" in stage_losses:
            lrs += stage_losses["lr"]
        global_step_offset += n_epochs * steps_per_epoch
        print(
            f"--- stage {stage} done (horizon {horizon}): "
            f"final val loss {stage_losses['val'][-1]:.6f}"
        )

        # Checkpoint after every completed stage. If a later stage crashes (e.g.
        # the solver hits max_steps at the full horizon), the last good model is
        # already on disk instead of the whole run being lost.
        if save_checkpoint is not None:
            losses_so_far = {k: list(v) for k, v in losses.items()}
            if lrs:
                losses_so_far["lr"] = list(lrs)
            save_checkpoint(model_params, model_static, losses_so_far, stage, horizon)

    if lrs:
        losses["lr"] = lrs

    return model_params, model_static, losses


def train_curriculum_buckets(
    *,
    ts,
    build_run_fn,
    buckets,
    model_params,
    model_static,
    key,
    batch_size,
    epochs,
    learning_rate,
    curriculum_fractions,
    lr_schedule=None,
    max_grad_norm=1.0,
    print_every=25,
    save_checkpoint=None,
    loss_normalization="none",
    history_steps=None,
    hidden_prior_fn=None,
    multiple_shooting=None,
    drop_failed_rollouts=False,
    start_stage=1,
    stop_after_stage=None,
):
    """
    Rollout-horizon curriculum over a mix of system sizes.

    A single shared model is trained on several fixed-size "buckets" at once.
    Each minibatch contains trajectories of one size (so the rectangular vmap in
    the integrator works), but minibatches from different sizes are interleaved
    within every epoch, so the optimizer sees a mix of sizes as it steps. Because
    the model is size-agnostic (extensive decode-then-sum readout), one set of
    weights covers all sizes.

    Args:
        ts:                   Full time grid, shape (total_steps,).
        build_run_fn:         Callable ts_stage -> run_fn (e.g. lambda t:
                              integrate_vector_field(t, vf)). run_fn must accept
                              (model, params, y0s, per_sample_params).
        buckets:              List of dicts, one per size, each with keys:
                                "n"            int (nodes, for logging)
                                "params"       SystemParams (shared geometry)
                                "obs_idx"      (n_obs,) int array of observed state indices
                                "train_ys"     (N_tr, total_steps, D) true trajectories
                                "val_ys"       (N_va, total_steps, D)
                                "train_params" dict {field: (N_tr, ...)} or None — per-
                                               trajectory overrides of ``params`` fields
                                               (e.g. {"masses": (N_tr, n)})
                                "val_params"   dict {field: (N_va, ...)} or None
                                "node_weights" (n,) or None (optional per-node loss
                                               weights; node i's weight covers its q
                                               and p columns, ignored on hidden nodes)
                                "hidden_prior_fn" (optional, mode B) this bucket's own
                                               hidden-IC prior ``prior(y0) -> (n_hidden,)``;
                                               overrides the global ``hidden_prior_fn``
                                               below. Needed when the prior depends on
                                               the size/shape (e.g. the lattice
                                               displacement prior).
        model_params/_static: Equinox partitioned model (warm-started across stages).
        key:                  JAX PRNG key.
        batch_size, epochs:   Per-stage batch size and epoch count.
        learning_rate:        Base learning rate.
        curriculum_fractions: Fractions of total_steps, e.g. [0.1, 0.4, 1.0].
        lr_schedule:          Optional schedule dict (reset per stage).
        print_every:          Print cadence inside each stage.
        history_steps:        Mode B only: number of initial observed steps the
                              hidden-IC encoder reads (K). Required when the model is
                              a LearnedICModelWrapper; ignored for a bare model.
        hidden_prior_fn:      Mode B only: optional physics prior ``prior(y0) ->
                              (n_hidden,)`` added to the encoder's output, used for
                              every bucket that does not carry its own
                              "hidden_prior_fn". A prior built for one size (e.g.
                              the lattice displacement prior) must be given per
                              bucket instead; leave this None then.

        drop_failed_rollouts: False (unchanged behaviour): a training rollout that the
                              solver cannot finish (max_steps reached, stiff / diverging
                              field) raises and aborts the run. True: ``build_run_fn``
                              must then build its integrator with ``throw=False`` (it
                              returns ``(ys, ok)``); trajectories with ``ok`` False are
                              excluded from the loss of that step (their predictions are
                              replaced by their targets, so they contribute neither loss
                              nor gradient), the number of dropped rollouts is counted per
                              epoch in ``losses["dropped_train"]`` / ``losses["dropped_val"]``,
                              and a step whose loss or gradient is still non-finite (the
                              backward pass through a failed solve can produce NaNs) is
                              skipped -- parameters and optimizer state are left unchanged
                              -- and counted in ``losses["skipped_steps"]``. Validation
                              averages over the successful trajectories only.
        multiple_shooting:    None (unchanged behaviour) or a dict
                              {"continuity_weight": float} switching on amortised
                              multiple shooting (src/multiple_shooting.py): every
                              bucket's trajectories must then be K*(W-1)+1 steps long
                              with W = len(ts); they are cut into K consecutive windows,
                              each seeded and rolled out like an ordinary trajectory,
                              and the training loss is observed-MSE over all windows +
                              continuity_weight * mismatch(end of window k, seeded start
                              of window k+1) on ALL columns, active in stages whose
                              horizon is the full window. Validation reports the
                              observed-MSE over the windows (comparable to ordinary runs)
                              and the continuity term separately ("val_continuity").

        start_stage:          First curriculum stage to run (1-based; default 1 = all).
                              With start_stage > 1 the earlier stages are skipped; the
                              caller passes ``model_params`` loaded from the checkpoint
                              written at the end of stage start_stage - 1. Every stage
                              builds a fresh optimizer and learning-rate schedule (see
                              below), so only the model weights carry over between
                              stages: a run stopped after stage k and continued from its
                              checkpoint with start_stage = k + 1 follows the same
                              protocol as one uninterrupted run (the batch order differs).
        stop_after_stage:     Last curriculum stage to run (1-based); None (default) =
                              through the final stage. The usual per-stage checkpoint is
                              written before stopping. ``losses["stage_epochs"]`` lists
                              the epochs of the stages that were actually run, and
                              ``losses["stages_run"]`` = [first, last] is added when the
                              run does not cover all stages.

    Mode A / mode B: every rollout (training minibatch, validation, in every
    bucket) is seeded through ``seed_initial_conditions`` with that bucket's
    observed/hidden state indices, its system params and its per-trajectory
    parameter overrides — exactly as ``train`` does on the single-size path. A
    bare model gets the true full initial state (mode A, unchanged); a LearnedICModelWrapper
    gets the true observed nodes plus encoder-reconstructed hidden nodes (mode B).
    The graph encoders are weight-tied across nodes, so one encoder serves all
    sizes; the flat MLP encoder is size-locked and cannot be used with buckets.

    Returns:
        (model_params, model_static, losses) with the same schema as ``train``.
        Losses are averaged across buckets each epoch.
    """
    total_steps = int(ts.shape[0])
    horizons = fractions_to_horizons(curriculum_fractions, total_steps)
    stage_epochs = epochs_per_stage(epochs, len(horizons))   # int or one entry per stage
    n_train_total = int(sum(b["train_ys"].shape[0] for b in buckets))
    # Partial runs: only stages first_stage..last_stage are executed (see start_stage / stop_after_stage).
    n_stages = len(horizons)
    first_stage = int(start_stage)
    last_stage = n_stages if stop_after_stage is None else int(stop_after_stage)
    if not 1 <= first_stage <= last_stage <= n_stages:
        raise ValueError(f"start_stage={start_stage}, stop_after_stage={stop_after_stage}: need "
                         f"1 <= start_stage <= stop_after_stage <= {n_stages} (the number of curriculum stages)")

    # Multiple shooting: cut every bucket's long trajectories into K windows of W = total_steps
    # (see src/multiple_shooting.py). bucket_train_w / bucket_val_w are (N, K, W, D).
    ms_on = multiple_shooting is not None
    if ms_on:
        from src.multiple_shooting import (split_into_windows, flatten_windows, repeat_sample_params,
                                           multiple_shooting_terms, n_windows_from_length)
        ms_weight = float(multiple_shooting.get("continuity_weight", 1.0))
        bucket_train_w = [split_into_windows(b["train_ys"], total_steps) for b in buckets]
        bucket_val_w   = [split_into_windows(b["val_ys"], total_steps) for b in buckets]
        ms_K = n_windows_from_length(buckets[0]["train_ys"].shape[1], total_steps)
        print(f"Multiple shooting: K={ms_K} windows of W={total_steps} steps per trajectory, "
              f"continuity_weight={ms_weight}")

    # Mode B needs the first K observed steps in EVERY stage (see train_curriculum).
    if history_steps is not None and history_steps > horizons[0]:
        raise ValueError(
            f"history_steps (K={history_steps}) exceeds the shortest curriculum "
            f"horizon ({horizons[0]} steps). Reduce K or raise curriculum_fractions[0]."
        )

    # Per-bucket HIDDEN state indices = the complement of the observed ones (empty
    # for a fully observed bucket). Used by seed_initial_conditions in mode B.
    bucket_hidden_idx = []
    for b in buckets:
        state_dim = int(b["train_ys"].shape[-1])
        hidden_mask = jnp.ones((state_dim,), dtype=bool).at[jnp.asarray(b["obs_idx"])].set(False)
        bucket_hidden_idx.append(jnp.where(hidden_mask)[0])
    # Per-bucket hidden-IC prior: the bucket's own if it has one, else the global one.
    # Passed into the jitted seed/step as an argument; eqx.filter_jit treats a Python
    # callable as static, so each bucket's prior is baked into that bucket's compiled
    # step (one compile per bucket anyway, since the sizes differ).
    bucket_prior_fn = [b.get("hidden_prior_fn", hidden_prior_fn) for b in buckets]

    losses = {"train": [], "val": [], "grad_norm_mean": [], "grad_norm_max": [], "clip_frac": [],
              "stage_epochs": list(stage_epochs[first_stage - 1:last_stage])}   # the stages this run executes
    if (first_stage, last_stage) != (1, n_stages):
        losses["stages_run"] = [first_stage, last_stage]
    # Per-bucket validation loss (the mean "val" hides which size carries the
    # error, e.g. a fully observed bucket next to partially observed ones). Keyed
    # by the bucket's "tag" (e.g. a lattice shape "3x3" or a graph name), else by n.
    bucket_tags = [str(b["tag"]) if b.get("tag") is not None else f"n{int(b['n'])}" for b in buckets]
    for tag in bucket_tags:
        losses[f"val_{tag}"] = []
    lrs = []
    clip_threshold = max_grad_norm if (max_grad_norm is not None and max_grad_norm > 0) else None

    # Per-bucket, per-observed-column loss scales (see train_curriculum). Computed once
    # on each bucket's full training windows; None -> unnormalised (unchanged).
    bucket_col_scales = [
        (compute_column_scales(
            b["train_ys"], b["obs_idx"],
            angle_col_mask=(jnp.isin(jnp.asarray(b["obs_idx"]), jnp.asarray(b["angle_idx"]))
                            if b.get("angle_idx") is not None else None),
        ) if loss_normalization == "column_std" else None)
        for b in buckets
    ]
    if loss_normalization == "column_std":
        # One key per bucket (sizes differ, so a single ragged array would not save).
        for b, cs in zip(buckets, bucket_col_scales):
            losses[f"col_scale_n{int(b['n'])}"] = [float(c) for c in cs]
    # Multiple shooting: scales for ALL columns (the continuity term includes the hidden nodes).
    bucket_col_scales_all = [
        (compute_column_scales(b["train_ys"], jnp.arange(b["train_ys"].shape[-1]))
         if (ms_on and loss_normalization == "column_std") else None)
        for b in buckets
    ]
    # Multiple shooting: which of ALL state columns are periodic angles (pendulum buckets
    # declare "angle_idx"); their boundary mismatch is wrapped like the observed loss.
    # None for buckets without angles (spring systems): plain difference.
    bucket_angle_masks_all = [
        (jnp.isin(jnp.arange(b["train_ys"].shape[-1]), jnp.asarray(b["angle_idx"]))
         if (ms_on and b.get("angle_idx") is not None) else None)
        for b in buckets
    ]
    if ms_on:
        losses["val_continuity"] = []
    drop_on = bool(drop_failed_rollouts)
    if drop_on:
        losses["dropped_train"] = []      # failed training rollouts per epoch (excluded from the loss)
        losses["dropped_val"] = []        # failed validation rollouts per epoch (excluded from the mean)
        losses["skipped_steps"] = []      # optimizer steps skipped because loss/gradient were non-finite
        print("Failed rollouts are dropped from the loss (drop_failed_rollouts=True): the integrator does not "
              "raise; trajectories that do not integrate are excluded and counted.")

    for stage, (horizon, n_epochs) in enumerate(zip(horizons, stage_epochs), start=1):
        if stage < first_stage:
            print(f"\n=== Curriculum stage {stage}/{len(horizons)} skipped (start_stage={first_stage}: "
                  f"continuing from a checkpoint) ===")
            continue
        print(
            f"\n=== Curriculum stage {stage}/{len(horizons)} | "
            f"horizon {horizon}/{total_steps} steps | {len(buckets)} sizes | {n_epochs} epochs ==="
        )
        run_fn = build_run_fn(ts[:horizon])

        # Per-bucket angle-column mask (True where an observed column is an angle),
        # for buckets that declare an "angle_idx" (the pendulum). Buckets without it
        # (chain/grid) get None -> plain MSE, unchanged.
        bucket_angle_masks = [
            (jnp.isin(jnp.asarray(b["obs_idx"]), jnp.asarray(b["angle_idx"]))
             if b.get("angle_idx") is not None else None)
            for b in buckets
        ]

        # Per-bucket per-observed-column loss weights, expanded from each bucket's
        # optional (n,) "node_weights". Buckets without it get None -> unweighted.
        bucket_loss_weights = [
            _observed_column_weights(
                b.get("node_weights"), b["obs_idx"], b["n"],
                b["train_ys"].shape[-1] // (2 * b["n"]),
            )
            for b in buckets
        ]

        optimizer, schedule = create_optimizer(
            learning_rate=learning_rate,
            lr_schedule=lr_schedule,
            n_train_samples=n_train_total,
            batch_size=batch_size,
            epochs=n_epochs,
            max_grad_norm=max_grad_norm,
        )
        optimizer_state = optimizer.init(model_params)

        def seed(model_params, ys, obs_idx, hidden_idx, params, sample_params, prior_fn):
            """Initial conditions for one (single-size) batch: true full state (mode A)
            or true observed + encoder-reconstructed hidden nodes (mode B), each
            trajectory encoded with its own per-sample parameters and seeded with
            this bucket's prior (static under jit)."""
            model = eqx.combine(model_params, model_static)
            return seed_initial_conditions(
                model, ys, obs_idx,
                hidden_indices=hidden_idx, history_steps=history_steps,
                hidden_prior_fn=prior_fn, system_params=params,
                per_sample_params=sample_params,
            )

        def predict(model_params, params, y0s, sample_params):
            """Forward rollout for one (single-size) batch from the given ICs. Returns
            (predicted, ok): ok is the per-trajectory success flag when the integrator was
            built with throw=False (drop_failed_rollouts), else all True."""
            model = eqx.combine(model_params, model_static)
            dynamics_model = getattr(model, "dynamics", model)   # LearnedICModelWrapper -> its .dynamics; bare model -> itself
            out = run_fn(dynamics_model, params, y0s, sample_params)
            if drop_on:
                if not (isinstance(out, tuple) and len(out) == 2):
                    raise ValueError("drop_failed_rollouts=True needs build_run_fn to build the integrator with "
                                     "throw=False (integrate_vector_field(..., throw=False) returns (ys, ok)).")
                return out
            return out, jnp.ones((y0s.shape[0],), dtype=bool)

        def _mask_failed(predicted, ok, targets):
            """Replace the rollouts flagged as failed by their targets (zero residual, zero
            gradient); a no-op when every rollout succeeded."""
            if not drop_on:
                return predicted
            keep = ok.reshape((-1,) + (1,) * (predicted.ndim - 1))
            return jnp.where(keep, predicted, jax.lax.stop_gradient(targets))

        seed_jit    = eqx.filter_jit(seed)     # used for validation
        predict_jit = eqx.filter_jit(predict)

        full_window = (horizon == total_steps)     # multiple shooting: continuity only over full windows

        @eqx.filter_jit
        def training_step(model_params, optimizer_state, ys_batch, params_batch, params, obs_idx, hidden_idx, angle_mask, weights, col_scale, prior_fn,
                          col_scale_all=None, angle_mask_all=None):
            """One gradient step on a single-size minibatch. Recompiles per size.
            Multiple shooting: ys_batch is (B, K, H, D); every window is seeded and rolled
            out as its own trajectory and the continuity term is added (src/multiple_shooting.py)."""
            @eqx.filter_value_and_grad(has_aux=True)
            def loss_fn(mp):
                if ms_on:
                    K = ys_batch.shape[1]
                    ys_flat = flatten_windows(ys_batch)
                    pb_flat = repeat_sample_params(params_batch, K)
                    y0 = seed(mp, ys_flat, obs_idx, hidden_idx, params, pb_flat, prior_fn)
                    predicted, ok = predict(mp, params, y0, pb_flat)
                    predicted = _mask_failed(predicted, ok, ys_flat)
                    observed, continuity = multiple_shooting_terms(
                        y0, predicted, ys_batch, obs_idx, angle_mask, weights, col_scale, col_scale_all, full_window,
                        angle_mask_all=angle_mask_all)
                    return observed + ms_weight * continuity, jnp.sum(~ok)
                y0 = seed(mp, ys_batch, obs_idx, hidden_idx, params, params_batch, prior_fn)
                predicted, ok = predict(mp, params, y0, params_batch)
                predicted = _mask_failed(predicted, ok, ys_batch)
                return angle_aware_mse(predicted[..., obs_idx], ys_batch[..., obs_idx], angle_mask, weights, col_scale), jnp.sum(~ok)

            (loss, n_failed), gradients = loss_fn(model_params)
            grad_norm = optax.global_norm(gradients)        # pre-clip
            new_updates, new_opt_state = optimizer.update(gradients, optimizer_state, model_params)
            new_params = eqx.apply_updates(model_params, new_updates)
            if drop_on:
                # The backward pass through a failed solve can still be NaN even though the
                # failed rollout is masked out of the loss: skip the step (keep parameters AND
                # optimizer state) instead of writing NaNs into the model.
                finite = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
                keep = lambda new, old: jnp.where(finite, new, old)
                model_params = jax.tree_util.tree_map(keep, new_params, model_params)
                optimizer_state = jax.tree_util.tree_map(keep, new_opt_state, optimizer_state)
                return model_params, optimizer_state, loss, grad_norm, n_failed, ~finite
            return new_params, new_opt_state, loss, grad_norm, n_failed, jnp.zeros((), dtype=bool)

        for epoch in range(1, n_epochs + 1):
            key, subkey = jax.random.split(key)

            # Build an interleaved plan of (bucket_index, index_slice) across all
            # buckets, then shuffle the plan so sizes alternate within the epoch.
            plan = []
            for bi, b in enumerate(buckets):
                Nb = int(b["train_ys"].shape[0])
                perm = jax.random.permutation(jax.random.fold_in(subkey, bi), Nb)
                for i in range(0, Nb, batch_size):
                    plan.append((bi, perm[i:i + batch_size]))
            order = jax.random.permutation(jax.random.fold_in(subkey, 10_000), len(plan))
            plan = [plan[int(o)] for o in order]

            batch_losses = []
            batch_gnorms = []
            n_dropped_train, n_skipped = 0, 0
            for bi, idx in plan:
                b = buckets[bi]
                ys_b = (bucket_train_w[bi][idx, :, :horizon] if ms_on else b["train_ys"][idx, :horizon])
                params_b = (None if b["train_params"] is None
                            else jax.tree_util.tree_map(lambda a: a[idx], b["train_params"]))
                model_params, optimizer_state, train_loss, grad_norm, n_failed, skipped = training_step(
                    model_params, optimizer_state, ys_b, params_b, b["params"], b["obs_idx"], bucket_hidden_idx[bi],
                    bucket_angle_masks[bi], bucket_loss_weights[bi], bucket_col_scales[bi], bucket_prior_fn[bi],
                    bucket_col_scales_all[bi], bucket_angle_masks_all[bi],
                )
                if drop_on:
                    n_dropped_train += int(n_failed)
                    if bool(skipped):
                        n_skipped += 1
                        continue                  # a skipped step has no loss / grad norm to record
                batch_losses.append(train_loss)
                batch_gnorms.append(grad_norm)

            if not batch_losses:
                raise RuntimeError("every optimizer step of this epoch was skipped (non-finite loss or gradient); "
                                   "the model is not integrable on the training data")
            train_loss_epoch = float(jnp.mean(jnp.stack(batch_losses)))
            losses["train"].append(train_loss_epoch)
            gnorms = jnp.stack(batch_gnorms)
            losses["grad_norm_mean"].append(float(jnp.mean(gnorms)))
            losses["grad_norm_max"].append(float(jnp.max(gnorms)))
            losses["clip_frac"].append(float(jnp.mean(gnorms > clip_threshold)) if clip_threshold is not None else 0.0)
            if drop_on:
                losses["dropped_train"].append(n_dropped_train)
                losses["skipped_steps"].append(n_skipped)

            # Validation: mean observed-MSE across all buckets. Seeded the same way as
            # training (mode B: with the CURRENT encoder, so it tracks the encoder).
            val_terms = []
            val_cont = []
            n_dropped_val = 0
            for bi, b in enumerate(buckets):
                if ms_on:
                    ys_w = bucket_val_w[bi][:, :, :horizon]
                    K = ys_w.shape[1]
                    vp_flat = repeat_sample_params(b["val_params"], K)
                    y0_val = seed_jit(model_params, flatten_windows(ys_w), b["obs_idx"], bucket_hidden_idx[bi],
                                      b["params"], vp_flat, bucket_prior_fn[bi])
                    predicted, ok = predict_jit(model_params, b["params"], y0_val, vp_flat)
                    n_dropped_val += int(jnp.sum(~ok))
                    predicted = _mask_failed(predicted, ok, flatten_windows(ys_w))
                    observed, continuity = multiple_shooting_terms(
                        y0_val, predicted, ys_w, b["obs_idx"], bucket_angle_masks[bi], bucket_loss_weights[bi],
                        bucket_col_scales[bi], bucket_col_scales_all[bi], full_window,
                        angle_mask_all=bucket_angle_masks_all[bi])
                    val_terms.append(observed); val_cont.append(continuity)
                    continue
                y0_val = seed_jit(model_params, b["val_ys"][:, :horizon], b["obs_idx"], bucket_hidden_idx[bi],
                                  b["params"], b["val_params"], bucket_prior_fn[bi])
                predicted, ok = predict_jit(model_params, b["params"], y0_val, b["val_params"])
                targets = b["val_ys"][:, :horizon]
                if drop_on:
                    # mean over the SUCCESSFUL validation rollouts only (per-trajectory MSE, then masked mean)
                    n_dropped_val += int(jnp.sum(~ok))
                    per_traj = jax.vmap(lambda p, t: angle_aware_mse(
                        p[..., b["obs_idx"]], t[..., b["obs_idx"]], bucket_angle_masks[bi], bucket_loss_weights[bi], bucket_col_scales[bi]
                    ))(_mask_failed(predicted, ok, targets), targets)
                    val_terms.append(jnp.sum(jnp.where(ok, per_traj, 0.0)) / jnp.maximum(jnp.sum(ok), 1))
                    continue
                val_terms.append(
                    angle_aware_mse(predicted[..., b["obs_idx"]], targets[..., b["obs_idx"]],
                                     bucket_angle_masks[bi], bucket_loss_weights[bi], bucket_col_scales[bi])
                )
            val_loss_epoch = float(jnp.mean(jnp.stack(val_terms)))
            losses["val"].append(val_loss_epoch)
            if drop_on:
                losses["dropped_val"].append(n_dropped_val)
            if ms_on:
                losses["val_continuity"].append(float(jnp.mean(jnp.stack(val_cont))))
            for tag, vt in zip(bucket_tags, val_terms):
                losses[f"val_{tag}"].append(float(vt))

            if schedule is not None:
                current_step = epoch * (n_train_total // batch_size)
                lrs.append(float(schedule(current_step)))

            if epoch % print_every == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:4d}/{n_epochs} | "
                    f"Train Loss: {train_loss_epoch:.6f} | Val Loss: {val_loss_epoch:.6f}"
                )
                print("           val per bucket: " + " | ".join(
                    f"{tag} {float(vt):.3e}" for tag, vt in zip(bucket_tags, val_terms)))
                if ms_on:
                    print(f"           continuity (val, {'active' if full_window else 'inactive: partial window'}): "
                          f"{losses['val_continuity'][-1]:.3e}")
                print(
                    f"           grad norm (pre-clip) mean {losses['grad_norm_mean'][-1]:.3e} | "
                    f"max {losses['grad_norm_max'][-1]:.3e} | clipped {100 * losses['clip_frac'][-1]:.0f}% of steps"
                )
                if drop_on and (n_dropped_train or n_dropped_val or n_skipped):
                    print(f"           failed rollouts dropped: {n_dropped_train} train / {n_dropped_val} val | "
                          f"optimizer steps skipped (non-finite): {n_skipped}")

        print(
            f"--- stage {stage} done (horizon {horizon}): "
            f"final val loss {losses['val'][-1]:.6f}"
        )

        # Checkpoint after every completed stage (see train_curriculum): a crash in
        # a later stage still leaves the last good model on disk.
        if save_checkpoint is not None:
            losses_so_far = {k: list(v) for k, v in losses.items()}
            if lrs:
                losses_so_far["lr"] = list(lrs)
            save_checkpoint(model_params, model_static, losses_so_far, stage, horizon)

        if stage >= last_stage and last_stage < n_stages:
            print(f"\n=== Stopping after stage {stage}/{n_stages} (stop_after_stage={last_stage}) ===")
            break

    if lrs:
        losses["lr"] = lrs

    print("\nTraining complete!")
    return model_params, model_static, losses