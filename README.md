# GNHODE: Graph Neural Hamiltonian Ordinary Differential Equations

This repository contains the code for the paper "Learning Hamiltonian dynamics on graphs with unobserved nodes". The code is structured as a collection of experiment scripts with a shared training and model library, rather than a general-purpose package. It is intended to support reproducibility of the results reported in the paper.

---

## Repository structure

```
gnhode/
├── src/            # Shared code: models, training loop, integration, saving/loading
├── configs/        # Hydra configuration files (data, model, training)
├── experiments/    # One subdirectory per system: mass_spring_lattice, pendulum
├── scripts/        # Example Slurm script
├── AGENTS.md       # Guide for extending the code
├── requirements.txt
└── README.md
```

---

## Installation

The code requires Python ≥ 3.9.6 and is based on [JAX](https://github.com/google/jax), [Equinox](https://github.com/patrick-kidger/equinox), and [Diffrax](https://github.com/patrick-kidger/diffrax), with [Hydra](https://hydra.cc) for configuration.


### Using conda

```bash
conda create -n gnhode python=3.9.6
conda activate gnhode
pip install -r requirements.txt
```

---

## Quick start

All commands are run from the repository root. Each system has its own training script, and the data, model and training settings are chosen on the command line. The general pattern is:

```bash
python experiments/<system>/train.py data=<data_config> model=<model_config> training.use_encoder=<true|false> +model_seed=<k>
```

For example, to train a GNHODE model on the triple pendulum with learned initial conditions for the hidden node:

```bash
python experiments/pendulum/train.py data=pendulum model=graph_hnn_pendulum training=default training.use_encoder=true +model_seed=0
```

The configuration files specify training hyperparameters, model architecture and data generation settings. See the `.yaml` files under `configs/` for all options.

### Running on a cluster (Slurm)

An example Slurm submission script is provided in [scripts/slurm_example.slurm](scripts/slurm_example.slurm). Change the `PROJECT_ROOT` and `CONDA_ENV` variables, and create a folder for the Slurm output files before submitting:

```bash
mkdir -p logs
EXP=pendulum DATA=pendulum sbatch scripts/slurm_example.slurm model=graph_hnn_pendulum training=default training.use_encoder=true +model_seed=0
```

`EXP` is the experiment folder and `DATA` the data config, and the options after the script name are passed on to `train.py`. The header of the script has more examples.

---

## Reproducing paper results

The trained models are evaluated in one notebook per experiment, which produces the figures and tables of the paper. The evaluation and plotting functions are in `experiments/<system>/paper_analysis.py`, and the seed screening is implemented in `experiments/pendulum/seed_screening.py`.

| Experiment | Notebook |
|---|---|
| Mass–spring lattice, 2D | `experiments/mass_spring_lattice/paper_figures_2d.ipynb` |
| Mass–spring lattice, 3D | `experiments/mass_spring_lattice/paper_figures_3d.ipynb` |
| Triple pendulum and varying-size pendulum | `experiments/pendulum/paper_figures.ipynb` |
| Seed screening (varying-size pendulum) | `experiments/pendulum/seed_screening.ipynb` |

The trained models used for the results in the paper are archived on Zenodo: [10.5281/zenodo.25481439](https://doi.org/10.5281/zenodo.25481439). Download the archive with the trained models and unpack it in the repository root. The models are then placed in the folders the notebooks read them from, with one subfolder per method and model seed (`<method>/seed_<k>/`):

| Models | Folder |
|---|---|
| Mass–spring lattice, 2D | `experiments/mass_spring_lattice/outputs/2d/final_models/` |
| Mass–spring lattice, 3D | `experiments/mass_spring_lattice/outputs/3d/final_models/` |
| Triple pendulum | `experiments/pendulum/outputs/triple/final_models/` |
| Varying-size pendulum, true initial conditions | `experiments/pendulum/outputs/sizes/final_models/` |
| Varying-size pendulum, learned initial conditions | `experiments/pendulum/outputs/sizes_screened/final_models/` |
| Seed screening, models after the first curriculum stage | `experiments/pendulum/outputs/sizes_screened/stage1/` |

The notebooks cache the model rollouts in the `outputs/` folders, so later runs only recompute the figures and tables.

---

## Model variants

| Config name | Model | Description |
|---|---|---|
| `graph_hnn_transferable` | GNHODE (lattice) | Graph network that learns the Hamiltonian $\mathcal{H}(\mathbf{q}, \mathbf{p})$ as a sum of node and edge energies. |
| `graph_hnn_pendulum` | GNHODE (pendulum) | Same, with node and edge features for the $n$-pendulum. |
| `graph_ode_transferable` | GNODE (lattice) | Baseline with the same architecture, but predicts $(\dot{\mathbf{q}}, \dot{\mathbf{p}})$ of each node directly. |
| `graph_ode_pendulum` | GNODE (pendulum) | Same, for the $n$-pendulum. |
| `gcde` | GCDE | Graph convolutional baseline of Poli et al., without physical structure. |

Each model is trained in two variants, set by `training.use_encoder`:

- `false` — the true initial state of the hidden nodes is given ("true ICs").
- `true` — the initial state of the hidden nodes is inferred by an initial-condition GNN ("learned ICs").

---

## Data, checkpoints, and saved outputs

Training data is generated at runtime; no external datasets are required. The data is fixed by `seed` in `configs/config.yaml`, while `model_seed` sets the model initialisation. The trained model, losses, training log and the full configuration of each run are written to the run directory (`outputs/<date>/<time>_<model>_<data>/` by default, or the directory given with `hydra.run.dir=<path>`).

The trained models used for the results in the paper, together with the version of the code used for the paper, are archived on Zenodo: [10.5281/zenodo.25481439](https://doi.org/10.5281/zenodo.25481439).

---

## Hardware

- All training jobs were run on a single GPU. The full set of experiments requires significant compute and is intended to be distributed across cluster nodes using the provided Slurm script as a template.
- CPU-only training is supported but will be substantially slower for the larger experiments.

---

## Agent guide

The agent guide helps users and coding agents find their way in the code and extend it, for example by adding a new physical system, changing the model architecture, or evaluating the trained models on other test systems. See [AGENTS.md](AGENTS.md) for the guide.

---
