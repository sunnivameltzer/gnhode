# Working with the GNHODE code

This repository trains graph neural Hamiltonian ODEs (GNHODE) and two baselines (GNODE, GCDE) on partially observed physical systems, and reproduces the experiments of the accompanying paper. Models are trained with `experiments/<experiment>/train.py`, configured through Hydra files in `configs/`, and evaluated in the `paper_figures` notebooks, which use the functions in `experiments/<experiment>/paper_analysis.py`.

The current code covers two families of systems: nonlinear mass–spring lattices in two and three dimensions, and planar $n$-pendulums. The graph (which nodes are connected) and all physical parameters (masses, spring constants, rod lengths) are assumed known, also for the hidden nodes; only the states of the hidden nodes are unobserved. These assumptions can be extended deliberately, with corresponding changes to the implementation and documentation.

## Start with your task

- For installation and basic use, see the [README](README.md).
- For the scientific context, model definitions and experiments, read the paper, "Learning Hamiltonian dynamics on graphs with unobserved nodes".
- Before changing the loss, the normalisation or the curriculum, read `src/training.py`; before changing how hidden initial states are inferred, read `src/models/ic_encoder.py` and the experiment's own encoder file.
- For complete examples from trained models to figures and tables, use the `paper_figures` notebooks in the two experiment folders. The functions they call, such as `load_run` and `evaluate_many`, are in `experiments/<experiment>/paper_analysis.py`.
- The paper explains why hidden coordinates are not unique (the section on identifiability) and how model seeds were screened for the varying-size pendulum (the appendix on seed screening).

## Find the implementation

| Change | Starting point | How to check |
|---|---|---|
| True system: Hamiltonian, vector field, parameters | `experiments/<experiment>/vector_fields.py`, `experiments/<experiment>/systemparams.py` | `true_hamiltonian` is constant along trajectories of `true_vector_field` |
| Initial conditions and training data | `experiments/<experiment>/sample_ic.py`, `src/sampling.py`, `configs/data/` | `check_data_configs` in `experiments/pendulum/paper_analysis.py` compares the data settings of runs |
| Lattice geometries and hidden-node selection | `experiments/mass_spring_lattice/geometry.py` | Geometry gallery in `experiments/mass_spring_lattice/paper_figures_2d.ipynb` and `paper_figures_3d.ipynb` |
| Model architecture | `src/models/` (one model per file), `configs/model/` | Train a short run and compare it with an existing run in a `paper_figures` notebook |
| Initial-condition GNN and priors | `src/models/ic_encoder.py`, `src/models/lattice_ic_encoder.py`, `src/models/pendulum_ic_encoder.py`, `experiments/mass_spring_lattice/priors.py` | Hidden-state scatter and trajectory figures in `experiments/pendulum/paper_figures.ipynb` |
| Loss, curriculum, optimiser, varying system sizes | `src/training.py`, `configs/training/` | Training log (`train.log`) and saved loss curves of a run |
| Numerical integration | `src/integration.py` | Solver-tolerance table in `experiments/pendulum/paper_figures.ipynb` |
| Saving and loading models | `src/io.py`, `src/utils.py` (`build_model`) | The notebooks load every run with `load_run` |
| Evaluation, figures and tables | `experiments/<experiment>/paper_analysis.py` | Rerun the notebook; rollouts are cached, figures and tables are recomputed |
| Seed screening | `experiments/pendulum/seed_screening.py` | `experiments/pendulum/seed_screening.ipynb`, on runs trained for the first curriculum stage only (`+training.stop_after_stage=1`) |

There is no automated test suite. Changes are checked by training a short run and comparing it with an existing run in the notebooks.

## Extend the code

Start with existing settings: the model and its size (`configs/model/`), the number of message passing rounds, the training settings (`configs/training/`), and which nodes are hidden (`configs/data/`). Most variations of the paper's experiments are Hydra overrides and need no code changes.

To add a new physical system, create a new folder under `experiments/` with the same files as the existing ones: `systemparams.py`, `vector_fields.py` (true Hamiltonian and vector field), `sample_ic.py` and `train.py`, plus a data config in `configs/data/`. The true system is only used to generate data and to evaluate the energy of predictions; the models receive only observed trajectories and the known physical parameters.

To add a new model, add one file in `src/models/` (one class per file), a config in `configs/model/`, and register it in `build_model` in `src/utils.py`. A Hamiltonian model returns a scalar energy as a sum of per-node and per-edge contributions; a vector-field model returns the time derivative of every node.

The following are not existing configuration options and need changes to the model and data handling: unknown graph structure, unknown physical parameters, dissipation and external forces, and hidden nodes that differ between trajectories of the same system.

## Important behavior to preserve

- The loss is evaluated on the observed state variables only, normalised by the standard deviation of each variable in the training data. Hidden nodes never enter the loss.
- The initial-condition GNN and the dynamics model are trained jointly and form a matched pair. Hidden coordinates are only determined up to transformations that leave the observed dynamics unchanged, so a model must be evaluated with its own initial-condition GNN, and predicted hidden states of different seeds are not directly comparable.
- `seed` fixes the training data and `model_seed` the model initialisation. Seeds of one method are trained on identical data.
- A Hamiltonian model outputs one scalar, summed over nodes and edges, and the dynamics come from its gradient. Do not add outputs that bypass the gradient, since energy conservation of the learned system depends on it.
- Lattice models receive positions only as relative positions of connected nodes. This is what gives conservation of total linear momentum.
- Pendulum models receive angles as sine and cosine and relative angles on the edges, and angle errors are wrapped to $(-\pi, \pi]$. The cumulative mass below each node is an input, which distinguishes the top of the chain from the bottom.
- The GCDE baseline follows the original paper: absolute node states, no edge features and no physical parameters.
- In the varying-size training, every curriculum stage builds a new optimiser and learning-rate schedule, so a run continued from a stage checkpoint is identical to an uninterrupted run.
- Evaluation keeps only runs whose training finished, and reports the ones it skips. Cached rollouts are keyed by run, test set and precision, but not by solver tolerance: use a new cache folder when changing the tolerance.
- The seed-selection rule is fixed and uses no true hidden states. Do not select seeds by their test error.

## Check a change

Use a Python ≥ 3.9.6 environment with the packages in `requirements.txt`. From the repository root, a short training run is the quickest check that a change works end to end:

```
python experiments/pendulum/train.py data=pendulum model=graph_hnn_pendulum training=default training.use_encoder=true +model_seed=0 "training.epochs=[1,1,1]"
```

`training.epochs` gives the number of epochs per curriculum stage, so this trains for one epoch in each of the three stages.

Then load the run in the experiment's `paper_figures` notebook and compare its error and energy curves with an existing run of the same method.

Keep changes focused. `src/` and `configs/training/` are shared by all experiments, so a change there must be checked on both the lattice and the pendulum. Keep one class per file. Keep trained models, cached rollouts and figures out of commits (see `.gitignore`); the models used in the paper are archived on Zenodo ([10.5281/zenodo.25481439](https://doi.org/10.5281/zenodo.25481439)).
