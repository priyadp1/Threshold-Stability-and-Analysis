#!/bin/bash
#SBATCH --job-name=algorithm_1
#SBATCH --output=algorithm_1_%j.out
#SBATCH --error=algorithm_1_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -e

# Initialize Conda
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate Python 3.12 environment
conda activate py312

# Verify Python
python --version

# One thread per process so the parallel runs don't oversubscribe the 4 allocated CPUs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Run Algorithm 1 (greedy, optimal, hybrid, binary_search) in parallel, one CPU each.
# To run a subset: sbatch --export=ALL,ALGOS="hybrid binary_search" submit_algorithm_1.sh
bash run_algorithm_1.sh
