#!/bin/bash
#SBATCH --job-name=mycoevo-rescore-evo2
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/08_rescore_evo2_%j.out
#SBATCH --error=logs/08_rescore_evo2_%j.err
#
# Re-score control arm with fine-tuned Evo 2 7B (epoch 2 adapter).
# Compares generic vs fine-tuned log-likelihood separation.
#
#   module load slurm/<gpu-cluster>     # needs >=48 GB VRAM (e.g. gulf A40)
#   cd <repo root>
#   sbatch slurm/08_rescore_evo2.sbatch

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_ROOT"
mkdir -p logs

export CONDA_ENVS_PATH="${PROJECT_ROOT}/../conda_envs"
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mycoevo-dl

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== node:    $(hostname)"
echo "=== GPU:     $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none')"
echo "=== started: $(date)"
echo

CONTROLS="data/reference/controls/controls.fasta"
# Use best available adapter: stage 2 > stage 1 final > stage 1 epoch 2
ADAPTER="results/finetune/evo2_stage2/final_adapter"
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    ADAPTER="results/finetune/evo2_stage1/final_adapter"
fi
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    ADAPTER="results/finetune/evo2_stage1_epoch2"
fi
if [ ! -f "$ADAPTER/adapter_config.json" ]; then
    echo "ERROR: no adapter found"
    exit 1
fi
echo "Using adapter: $ADAPTER"

# ── Score with generic Evo 2 7B (no adapter) ──────────────────────────────
echo "################ generic Evo 2 7B ################"

OUTDIR_GENERIC="results/score/loglikelihood_evo2_generic"
mkdir -p "$OUTDIR_GENERIC"

python -I scripts/score/loglikelihood.py \
    --candidates "$CONTROLS" \
    --model evo2-7b-native \
    --config config/project.yaml \
    --outdir "$OUTDIR_GENERIC" \
    --device cuda \
    --precision bf16
echo

# ── Score with fine-tuned Evo 2 7B ────────────────────────────────────────
echo "################ fine-tuned Evo 2 7B (epoch 2) ################"

OUTDIR_FT="results/score/loglikelihood_evo2_finetuned"
mkdir -p "$OUTDIR_FT"

python -I scripts/score/loglikelihood.py \
    --candidates "$CONTROLS" \
    --model evo2-7b-native \
    --adapter "$ADAPTER" \
    --config config/project.yaml \
    --outdir "$OUTDIR_FT" \
    --device cuda \
    --precision bf16
echo

# ── Compare all models ────────────────────────────────────────────────────
echo "################ comparison ################"

python -I -c "
import csv, statistics

def load_scores(path):
    with open(path) as f:
        reader = csv.DictReader(f, delimiter='\t')
        return {r['name']: float(r['mean_loglik']) for r in reader}

generic_hyena = load_scores('results/score/loglikelihood/loglikelihood_scores.tsv')
finetuned_hyena = load_scores('results/score/loglikelihood_finetuned/loglikelihood_scores.tsv')
generic_evo2 = load_scores('$OUTDIR_GENERIC/loglikelihood_scores.tsv')
finetuned_evo2 = load_scores('$OUTDIR_FT/loglikelihood_scores.tsv')

controls_tsv = 'data/reference/controls/controls.tsv'
groups = {}
with open(controls_tsv) as f:
    reader = csv.DictReader(f, delimiter='\t')
    for r in reader:
        groups[r['name']] = r['class']

func_classes = ('known_mutant', 'conservative_control', 'synonymous_control')

print(f'  {\"Model\":<30s} {\"Functional\":>12s} {\"Random\":>12s} {\"Range\":>10s} {\"Separation\":>12s}')
print(f'  {\"-\"*30} {\"-\"*12} {\"-\"*12} {\"-\"*10} {\"-\"*12}')

for label, scores in [
    ('Generic HyenaDNA (6.6M)', generic_hyena),
    ('Fine-tuned HyenaDNA', finetuned_hyena),
    ('Generic Evo 2 7B', generic_evo2),
    ('Fine-tuned Evo 2 7B', finetuned_evo2),
]:
    func = [s for n, s in scores.items() if groups.get(n) in func_classes]
    rand = [s for n, s in scores.items() if groups.get(n) == 'random_control']
    if not func or not rand:
        print(f'  {label:<30s}  (no data)')
        continue
    all_vals = list(scores.values())
    rng = max(all_vals) - min(all_vals)
    sep = min(func) - max(rand)
    print(f'  {label:<30s} {statistics.mean(func):>12.6f} {statistics.mean(rand):>12.6f} {rng:>10.6f} {sep:>12.6f}')

print()
print('Separation > 0 means all functional sequences score higher than all random ones.')
"

echo
echo "=== finished: $(date)"
