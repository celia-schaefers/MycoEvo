# MycoEvo

Computational pipeline for generating and filtering mycobacteriophage **BPs gp22**
(tail spike protein) variants to broaden host range, for wet-lab validation.

## Problem

Mycobacteriophage are a promising alternative to antibiotics for drug-resistant
*Mycobacterium* strains, but they suffer from narrow host range. This project
uses DNA language models fine-tuned on phage genomes to generate candidate gp22
tail spike variants, then filters them through a multi-tier computational
cascade before wet-lab synthesis and testing.

## Pipeline Overview

```
Template (BPs gp22, 2394 bp / 797 aa)
        │
        ▼
┌───────────────────────────────────┐
│  Fine-tuning (Evo 2 7B)           │
│  Stage 1: 606 mycobacteriophage   │
│  Stage 2: Cluster G narrowing (14)│
│  Two-stage LoRA on StripedHyena   │
└───────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────┐
│  Sequence generation              │
│  Profile-guided mutagenesis:      │
│  single forward pass on WT+       │
│  upstream context (4096 bp),      │
│  sample mutations per position    │
│  3 mutation rates × 3 temperatures│
│  = 1800 candidates                │
└───────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────┐
│  Filter cascade                   │
│  Tier 1: Sequence (CPU)           │
│    · GC content, homopolymer len  │
│    · ORF integrity (≥95% coverage)│
│  Tier 2: Annotation (CPU)         │
│    · MMseqs2 tail spike identity  │
└───────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────┐
│  Scoring (GPU)                    │
│  Tier 3: Delta log-likelihood     │
│    · LL_finetuned - LL_generic    │
│    · Cohen's d ≈ 0.70 on controls│
│  (Tier 4 structure dropped —      │
│   ESMFold & AF2 showed no         │
│   discrimination at 797 aa)       │
└───────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────┐
│  Stratified diversity selection   │
│  · 3 strata by AA mutation count  │
│    (<10, 10–30, >30 mutations)    │
│  · 8 per stratum = 24 total       │
│  · Seed = best delta LL           │
│  · MaxMin pairwise AA distance    │
└───────────────────────────────────┘
        │
        ▼
  Synthesis panel (24 variants)
  89–99% AA identity to WT
```

## Key Results

### Generation (3 mutation rate regimes)

| Regime | Mutation rate | Mean AA changes | Tier 1 pass rate | Survivors |
|--------|-------------|-----------------|------------------|-----------|
| Low (conservative) | 0.01 | ~5 | 85% | 497 |
| Medium | 0.03 | ~14 | 63% | 353 |
| High (exploratory) | 0.05 | ~51 | 41% | 269 |
| **Total** | | | **62%** | **1119** |

Tier 2 (MMseqs2 annotation) passed 100% — all tier 1 survivors retain >91% protein identity.

### Scoring validation (control arm, 122 sequences)

Known functional gp22 mutations (A306V, L462R, A604E, L462R+G780R) used as ground truth.

| Scoring method | Cohen's d (functional vs random) | Notes |
|---------------|--------------------------------|-------|
| Raw LL (generic Evo 2) | 0.43 | Weak separation |
| Raw LL (fine-tuned Evo 2) | 0.46 | Slight improvement |
| **Delta LL (fine-tuned − generic)** | **0.70** | **Best discriminator** |
| ESMFold pLDDT | ~0 | Flat at ~0.36 (protein too large) |
| AlphaFold2 pLDDT | ~0 | Flat at ~72 (no variant discrimination) |

Delta LL is the primary ranking signal: it captures what fine-tuning learned about the
phage family beyond the generic base model. Structure prediction does not discriminate
at 797 aa — both ESMFold and ColabFold/AF2 produce nearly identical scores for
functional and random variants.

### Final panel (24 variants)

| Stratum | AA changes | Panel slots | AA identity to WT |
|---------|-----------|-------------|-------------------|
| Conservative | <10 | 8 | 98.6–98.9% |
| Moderate | 10–30 | 8 | 95.6–96.4% |
| Exploratory | >30 | 8 | 89.5–92.3% |

Mean pairwise AA distance: 8.1%. Min: 2.3%. Max: 18.2%.

### Figures

#### Generation: mutation counts by regime

![Mutation counts by generation regime](figures/fig_generation_stats.svg)

#### Filter cascade

![Filter cascade funnel](figures/fig_filter_funnel.svg)

#### Delta log-likelihood distribution

![Delta LL distribution](figures/fig_delta_ll_distribution.svg)

#### Panel diversity

![Panel diversity scatter](figures/fig_panel_diversity.svg)

## Benchmarking

All jobs ran on W&M SciClone HPC. GPU stages used NVIDIA A40 (48 GB VRAM).

### Wall time by pipeline stage

| Stage | Hardware | Wall time | Notes |
|-------|----------|-----------|-------|
| Fine-tune HyenaDNA (stage 1) | A40 GPU | 28 min | 576 train seqs, 3 epochs, 36M tokens |
| Fine-tune HyenaDNA (stage 2) | A40 GPU | <1 min | 13 train seqs, 5 epochs, 623K tokens |
| Fine-tune Evo 2 7B (stage 1) | A40 GPU | ~7.5 hr | 606 genomes, 3 epochs, 36M tokens, bf16 |
| Fine-tune Evo 2 7B (stage 2) | A40 GPU | 40 min | 14 genomes (cluster G), 5 epochs |
| Generate 1800 candidates | A40 GPU | 36 sec | Model load ~15s, generation 14s |
| Filter cascade (tiers 1–2) | CPU | 4 sec | 1800 → 1119 |
| LL scoring (generic) | A40 GPU | 9.5 min | 1119 seqs × 2394 bp |
| LL scoring (fine-tuned) | A40 GPU | 9.5 min | 1119 seqs × 2394 bp |
| AF2 structure (controls) | A40 GPU | 29 min | 12 seqs × 797 aa (evaluation only) |
| Panel selection | CPU | 1 sec | Stratified MaxMin on 1119 → 24 |
| **Total (generation pipeline)** | | | **~20 min** | Generate + filter + score + select |
| **Total (including fine-tuning)** | | | **~9 hr** | All stages end-to-end |

### Model details

| Model | Parameters | Context | Precision | GPU memory |
|-------|-----------|---------|-----------|------------|
| HyenaDNA Medium | 6.6M | 450K bp | bf16 | ~2 GB |
| Evo 2 7B | 7B | 4096 bp | bf16 | ~40 GB |
| AlphaFold2 (ptm) | — | 797 aa | float32 | ~30 GB |

### Throughput

- **Generation:** 1800 candidates in 14 seconds (129 seq/s) after model load
- **LL scoring:** 1119 sequences scored in 9.5 min per model (1.97 seq/s)
- **Filter cascade:** 1800 sequences in 4 seconds (450 seq/s, CPU-only)

## Repository Structure

| Path | Purpose |
|------|---------|
| `config/project.yaml` | All constants and filter thresholds |
| `AGENTS.md` | HPC ground rules (conda, login node limits) |
| `scripts/finetune/` | HyenaDNA and Evo 2 LoRA fine-tuning |
| `scripts/generate/` | Profile-guided variant generation |
| `scripts/filter/` | Tier 1 sequence and Tier 2 annotation filters |
| `scripts/score/` | Log-likelihood, ESMFold, ColabFold, composite scoring, provenance tracking |
| `scripts/select/` | Stratified diversity selection for wet-lab panel |
| `slurm/` | SLURM job scripts for each pipeline stage |
| `data/reference/controls/` | Control arm (122 sequences) |
| `results/` | All pipeline outputs (gitignored — regenerate by running the pipeline) |
| `figures/` | Pre-built SVG figures for this README |
| `env/` | Pinned conda environment specs |

> **Note:** `results/` is not included in the repository due to its size.
> To reproduce all outputs, run the SLURM pipeline steps below in order.
> Pre-built figures in `figures/` are committed so the README renders without
> running the pipeline.

## SLURM Pipeline Steps

| Step | Script | Hardware | Purpose |
|------|--------|----------|---------|
| 01–04 | `slurm/01–04_*.sbatch` | CPU | Data fetch, corpus prep, control scoring |
| 05 | `05_finetune_hyenadna.sbatch` | GPU ≥40 GB | HyenaDNA LoRA (baseline, superseded) |
| 06b | `06b_finetune_evo2.sbatch` | GPU ≥40 GB | Evo 2 7B LoRA (stages 1 + 2) |
| 07–08 | `07–08_rescore_*.sbatch` | GPU | Re-score controls with fine-tuned models |
| **09** | `09_generate_candidates.sbatch` | GPU ≥40 GB | Generate 1800 candidates (3 rates × 3 temps) |
| **10** | `10_filter_candidates.sbatch` | CPU | Tier 1–2 filter cascade |
| **11** | `11_score_candidates.sbatch` | GPU ≥40 GB | Dual LL scoring + delta composite |
| **12** | `12_select_panel.sbatch` | CPU | Stratified diversity selection → 24 variants |
| 13a–c | `13a–c_*.sbatch` | GPU ≥30 GB | ColabFold/AF2 install, weights, testing |

## Setup

```bash
git clone <repo-url>
# e.g. git clone https://github.com/<username>/MycoEvo.git
cd MycoEvo

# Build conda environments (submit as SLURM job from the repo root)
sbatch slurm/00_build_envs.sbatch

# Activate (on a compute node or in an interactive session)
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_ENVS_PATH="$(pwd)/../conda_envs"
conda activate mycoevo-bio    # sequence tools, MMseqs2
conda activate mycoevo-dl     # PyTorch, transformers, PEFT, evo2
```

All SLURM scripts derive `PROJECT_ROOT` from `SLURM_SUBMIT_DIR`, so always
submit from the repo root:

```bash
cd MycoEvo
sbatch slurm/09_generate_candidates.sbatch
```

## Hardware Requirements

| Stage | Requires | Minimum |
|-------|----------|---------|
| Data fetch, corpus prep | CPU | Any node |
| Filter cascade (tiers 1–2) | CPU | Any node |
| Fine-tuning (Evo 2 7B) | GPU | 1× GPU with ≥40 GB VRAM |
| Log-likelihood scoring | GPU | 1× GPU with ≥40 GB VRAM |
| AF2 structure prediction | GPU | 1× GPU with ≥30 GB VRAM |

On W&M SciClone, GPU stages ran on the **gulf** cluster (NVIDIA A40, 48 GB).
CPU stages ran on **bora**. Adapt the SLURM partition and module loads to
your cluster.

## Current Status

### Completed

- **Data pipeline:** 606 dereplicated mycobacteriophage genomes, cluster G subset (14 genomes)
- **Control arm:** 122 sequences (known mutants, conservative, random, synonymous, synthetic negatives)
- **HyenaDNA 6.6M fine-tuning:** Both stages complete; insufficient model capacity for discrimination
- **Evo 2 7B LoRA fine-tuning:** Both stages complete
  - Stage 1: 606 genomes, val_loss=0.4374
  - Stage 2: Cluster G narrowing, val_loss=0.6213
- **Control arm scoring:** Generic + fine-tuned Evo 2 LL, delta LL analysis (Cohen's d=0.70)
- **Structure prediction evaluation:**
  - ESMFold: pLDDT ~0.36 for all (protein too large at 797 aa)
  - ColabFold/AlphaFold2: pLDDT ~72 for all (no variant discrimination)
  - Conclusion: tier 4 structure does not help; dropped from pipeline
- **Variant generation:** 1800 candidates across 3 mutation rate regimes × 3 temperatures
- **Filter cascade:** 1119/1800 pass (62%), ORF integrity is the dominant filter
- **Dual LL scoring:** All 1119 candidates scored with generic + fine-tuned Evo 2
- **Delta LL composite scoring:** Candidates ranked by fine-tuned − generic LL
- **Stratified panel selection:** 24 variants (8 conservative + 8 moderate + 8 exploratory)
- **Pipeline provenance tracking:** End-to-end TSV tracking every candidate through all stages

### Possible Future Work

- **Wet-lab validation:** Synthesize the 24-variant panel and test for host range broadening
- **Additional scoring models:** Nucleotide Transformer v3, GPN-Star, EVEE for orthogonal signals
- **Host-range prediction tools:** Computational prediction of host tropism changes
- **Alternative generation modes:** Autoregressive generation (slower but more coherent) for a small focused batch
- **Evo 1 comparison:** Fine-tune and generate with Evo 1 as a second model
- **Expanded phage templates:** Apply the pipeline to other mycobacteriophage beyond BPs
- **Domain-specific structure prediction:** AF2 on individual gp22 domains rather than the full 797 aa protein

## References

- Mendez-Mancilla et al. (2025). "Generative design of novel bacteriophages
  with genome language models." bioRxiv 2025.09.12.675911.
- Nguyen et al. (2025). "Genome modeling and design across all domains of life
  with Evo 2." bioRxiv 2025.02.18.638918.
- Mycobacteriophage pangenome: Hatfull lab SEA-PHAGES / PhagesDB.
