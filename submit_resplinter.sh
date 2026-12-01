#!/bin/bash
#SBATCH --job-name=resplinter
#SBATCH --output=resplinter_%j.out
#SBATCH --error=resplinter_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# Initialize Conda
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate regular (non-optimized) environment with splinter
conda activate py312

# Verify Python
python --version
python -c "import splinter; print('splinter OK:', splinter.__file__)"

# Run RESPLINTER experiments
mkdir -p logs
log="logs/run_resplinter_$(date +%Y%m%d_%H%M%S).log"
echo "==> run_resplinter.py (log: $log)"
start=$SECONDS
status=0
python -u run_resplinter.py 2>&1 | tee "$log" || status=${PIPESTATUS[0]}
if [ "$status" -eq 0 ]; then
    echo "==> run_resplinter.py finished in $((SECONDS - start))s"
else
    echo "==> run_resplinter.py FAILED after $((SECONDS - start))s, see $log" >&2
fi
exit $status
