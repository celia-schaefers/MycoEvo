#!/bin/bash
#SBATCH --job-name=mycoevo-env-export
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/14_export_envs_%j.out
#SBATCH --error=logs/14_export_envs_%j.err
#
# Export pinned environment specs from built conda envs.
#
#   module load slurm/bora
#   cd /sciclone/data10/caschaefers/supercomputing_final/MycoEvo
#   sbatch slurm/14_export_envs.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs env

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"

echo "=== node:    $(hostname)"
echo "=== started: $(date)"
echo

for ENV_NAME in mycoevo-bio mycoevo-dl; do
    echo "--- Exporting $ENV_NAME ---"
    conda activate "$ENV_NAME"

    conda list --export > "env/${ENV_NAME}-pinned.txt"
    echo "  Wrote env/${ENV_NAME}-pinned.txt ($(wc -l < "env/${ENV_NAME}-pinned.txt") packages)"

    conda env export --no-builds > "env/${ENV_NAME}-lock.yml"
    echo "  Wrote env/${ENV_NAME}-lock.yml"

    conda deactivate
    echo
done

echo "=== finished: $(date)"
