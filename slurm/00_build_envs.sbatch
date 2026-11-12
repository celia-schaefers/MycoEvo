#!/bin/bash
#SBATCH --job-name=mycoevo-envs
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/00_build_envs_%j.out
#SBATCH --error=logs/00_build_envs_%j.err
#
# Build both conda environments. Env creation is forbidden on the login node
# (AGENTS.md), so it runs here. CPU-only — no GPU needed to *install* CUDA
# wheels, only to run them.
#
# Usage, from the repo root:
#   sbatch slurm/00_build_envs.sbatch
#
# Roughly 30-90 min depending on solver luck and network.

set -euo pipefail

PROJECT_ROOT="/sciclone/data10/caschaefers/supercomputing_final/MycoEvo"
cd "$PROJECT_ROOT"

# Envs and package caches go on data10, NOT in $HOME. Home quotas on SciClone
# are small and a torch+CUDA env is several GB; this is the usual way these
# builds fail.
export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
export CONDA_PKGS_DIRS="${PROJECT_ROOT}/../conda_pkgs"
export PIP_CACHE_DIR="${PROJECT_ROOT}/../pip_cache"
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" logs

# Load conda through the module system. Never `conda init` (AGENTS.md).
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"

echo "=== conda base: $(conda info --base)"
echo "=== envs path:  $CONDA_ENVS_PATH"
echo "=== started:    $(date)"

build_env () {
    local spec="$1"
    local name="$2"

    echo
    echo "================================================================"
    echo "Building ${name} from ${spec}"
    echo "================================================================"

    if [ -d "${CONDA_ENVS_PATH}/${name}" ]; then
        echo "Env ${name} already exists — updating in place."
        mamba env update --name "${name}" --file "${spec}" --prune
    else
        mamba env create --name "${name}" --file "${spec}"
    fi
}

build_env env/mycoevo-bio.yml mycoevo-bio
build_env env/mycoevo-dl.yml  mycoevo-dl

echo
echo "=== Verifying bio env ==="
conda activate mycoevo-bio
python -c "import Bio, pandas; print('biopython', Bio.__version__); print('pandas', pandas.__version__)"
for tool in seqkit mmseqs hmmsearch blastp prodigal mafft iqtree foldseek; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "  ok   $tool"
    else
        echo "  MISSING $tool"
    fi
done
conda deactivate

echo
echo "=== Verifying dl env ==="
conda activate mycoevo-dl
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available(), "(expected False on batch — no GPU here)")
print("compiled arch list:", torch.cuda.get_arch_list())
# sm_70 = V100, sm_60 = P100. If these are absent, the wheel will not run on
# hima and PyTorch must be downgraded further. See env/mycoevo-dl.yml.
arches = torch.cuda.get_arch_list()
for need in ("sm_70", "sm_60"):
    print(f"  {need}: {'present' if need in arches else 'ABSENT — see env/mycoevo-dl.yml notes'}")
import transformers, peft
print("transformers", transformers.__version__)
print("peft", peft.__version__)
PY
conda deactivate

echo
echo "=== finished: $(date) ==="
echo "Activate with:"
echo "  module load miniforge3"
echo "  source \"\$(conda info --base)/etc/profile.d/conda.sh\""
echo "  export CONDA_ENVS_PATH=${CONDA_ENVS_PATH}"
echo "  conda activate mycoevo-bio   # or mycoevo-dl"
