#!/bin/bash
#SBATCH --job-name=gnhode
#SBATCH --time=30:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ---------------------------------------------------------------------
# Example Slurm script for running one GNHODE training job.
#
# Before using:
#   1. Replace PROJECT_ROOT with the path to your local clone of this repository.
#   2. Replace CONDA_ENV with the name of your conda environment.
#   3. Create the folder for the Slurm output files and submit from the
#      repository root:
#        mkdir -p logs
#        EXP=<experiment> DATA=<data_config> sbatch scripts/slurm_example.slurm [options]
#
# EXP is the experiment folder under experiments/ (pendulum or
# mass_spring_lattice) and DATA is the data config under configs/data/.
# Everything after the script name is passed on to train.py as options,
# in the same way as when train.py is run directly.
#
# Examples:
#   # GNHODE on the 2D mass-spring lattices, learned initial conditions, model seed 0
#   EXP=mass_spring_lattice DATA=mass_spring_lattice_2d sbatch scripts/slurm_example.slurm \
#       model=graph_hnn_transferable training=lattice training.use_encoder=true +model_seed=0
#
#   # GNHODE on the triple pendulum, learned initial conditions, model seed 0
#   EXP=pendulum DATA=pendulum sbatch scripts/slurm_example.slurm \
#       model=graph_hnn_pendulum training=default training.use_encoder=true +model_seed=0
# ---------------------------------------------------------------------

set -euo pipefail

PROJECT_ROOT="$HOME/gnhode"
CONDA_ENV="gnhode"

. "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

cd "$PROJECT_ROOT"

EXP="${EXP:?set EXP, e.g. EXP=pendulum or EXP=mass_spring_lattice}"
DATA="${DATA:?set DATA, e.g. DATA=pendulum or DATA=mass_spring_lattice_2d}"

echo "==================================================="
echo "STARTING AT $(date)"
echo "==================================================="
echo ""

srun python -u "experiments/${EXP}/train.py" "data=${DATA}" "$@"

echo ""
echo "==================================================="
echo "FINISHED AT $(date)"
echo "==================================================="
