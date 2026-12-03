#!/bin/bash
#SBATCH --job-name=mycoevo-af2-dl
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/13a_af2_dl_%j.out
#SBATCH --error=logs/13a_af2_dl_%j.err
#
# Download AlphaFold2 weights for ColabFold (~3.5 GB).
# No GPU needed — just network access.
#
#   module load slurm/gulf    # or any cluster with internet
#   cd /sciclone/data10/caschaefers/supercomputing_final/MycoEvo
#   sbatch slurm/13a_download_af2_weights.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

echo "=== started: $(date)"
echo

python -I -c "
from colabfold.download import download_alphafold_params
print('Downloading AlphaFold2 ptm weights...')
download_alphafold_params('alphafold2_ptm')
print('Done.')
"

echo
ls -lh ~/.cache/colabfold/params/
echo
echo "=== finished: $(date)"
