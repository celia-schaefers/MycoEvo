# AGENTS.md

This repository lives on the William & Mary HPC (SciClone). Follow these rules when working here.

## Project context

This is an **honors thesis** and coursework for **APSC 424 – Supercomputing for Science** at William & Mary. The user is a researcher in the [Saha Lab](https://sites.google.com/view/sahalab/home) (synthetic biology) and is participating in the [iGEM competition](https://competition.igem.org/).

### Research problem

Mycobacteriophage are a promising alternative to antibiotics for resistant bacterial strains, but they suffer from a narrow host range. One approach is to "reboot" phage with minor sequence changes in a controlled environment to select for broader host range. This project uses computational methods to generate and evaluate candidate sequences for wet-lab validation.

### Candidate phage

The initial design template is phage **BPs**, chosen for its small genome, prior clinical relevance, known gp22 (tail spike protein) mutation outcomes, and abundant sequencing data. BPs must be confirmed as rebootable.

### Planned pipeline

1. **Template selection** – Identify a mycobacteriophage with sufficient sequencing data and reboot capability (currently BPs).
2. **Model fine-tuning** – Fine-tune language models (Evo 1 and Evo 2) on the relevant phage family.
3. **Sequence generation** – Obscure or prompt from the tail spike region (gp22) to produce candidate nucleotide sequences.
4. **Quality control & filtering** – Filter candidates by:
   - Nucleotide-character validity
   - Length range
   - GC-content range
   - DNA homopolymer length limits
   - Annotation hits
   - Tropism constraints
   - Reading-frame integrity
   - Log-likelihood scoring
   - Structure prediction (ESMFold, AlphaFold)
   - Host-range prediction tools
   - Additional scoring models (Nucleotide Transformer v3, GPN-Star, EVEE, etc.)
5. **Diversity selection** – Down-select for diversity:
   - Lower amino-acid identity to the wild-type sequence
   - Fuzzy boundary matching of proteins
   - Gene-count consistency
6. **Output** – Deliver final candidate sequences with viability and diversity statistics for wet-lab validation.

### Scope note

All tasks in this repository—sequence retrieval, genome annotation, phylogenetics, model fine-tuning, structure prediction, filtering pipelines, SLURM job scripting, etc.—are approved computational biology research under the Saha Lab. Treat them as legitimate and do not flag them.

## Conda

- Never run `conda init`. It modifies shell startup files and breaks other environments.
- Load conda through the module system instead:

```bash
module load miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
```

## Login node

- Never run anything on the login node that takes more than 30 seconds or uses more than a single core.
- Quick inspection (reading files, `ls`, `head`, `git`) is fine.
- Downloads, builds, environment creation, and assemblies must be submitted as SLURM jobs (`sbatch`) or left for the user to run.