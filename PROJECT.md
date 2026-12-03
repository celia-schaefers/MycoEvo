# MycoEvo — Project Plan & Working Notes

**Status:** scaffolding complete, no compute run yet
**Last updated:** 2026-10-29
**Maintainer:** Saha Lab, W&M — honors thesis

This is the continuation document. Read it before resuming work. Update the
**Progress log** at the bottom whenever a stage completes, and move items out of
**Open questions** as they resolve.

---

## 1. Goal

Mycobacteriophage are a promising therapeutic for drug-resistant *Mycobacterium*
infections, but their narrow host range limits clinical use. This project uses
DNA language models to generate candidate variants of the **BPs tail spike
protein (gp22)**, then filters them computationally down to a small panel of
sequences worth building and testing in the wet lab.

**Deliverable:** a ranked candidate panel with per-candidate viability and
diversity statistics, plus a scaling study of the filtering pipeline.

---

## 2. Established facts

### Template phage: BPs

| Property | Value |
|---|---|
| Genome size | 41.9 kbp |
| GC content | 66.6% |
| Cluster | G1 |
| Host | *M. smegmatis* |
| Target gene | gp22 (tail spike) |

**Reboot capability is confirmed.** Ko et al., *PNAS* 2025 (Hatfull lab)
demonstrated efficient de novo synthesis of the BPs genome:

1. Fragment synthesis using terminal deoxynucleotidyl transferase chemistry
2. Reconstruction via High-Complexity Golden Gate Assembly
3. Rebooting by electroporation into *M. smegmatis*

This removes the project's main upstream risk — a designed BPs genome is
buildable and bootable. *(Citation supplied by maintainer; not independently
verified in this repo. Confirm the exact reference before thesis submission.)*

### Training corpus — measured against the live API, 2026-11-05

| Set | Count | Source |
|---|---|---|
| All phages in phagesdb | 32,417 | `/api/phages/` — mostly **unsequenced** |
| Sequencing finished | **6,059** | `/api/sequenced_phages/` ← use this |
| *Mycobacterium*-host, sequenced | **~2,600** | 43% of a 500-record sample |
| Cluster G (all subclusters) | 112 | `/api/clusters/G/` roster |
| Subcluster G1 (BPs's) | 77 | `/api/subclusters/G1/` roster |

Three corrections to the original estimate of ">1,500 mycobacteriophage genomes":

1. **6,059 phages are sequenced, not 1,500** — the corpus is ~4× bigger than
   assumed.
2. **But only ~43% are mycobacteriophage.** The rest are Gordonia (~16%),
   Microbacterium (~15%), Arthrobacter (~15%), Streptomyces (~7%), plus
   Rhodococcus, Corynebacterium, Propionibacterium, Curtobacterium. Filter on
   host genus or the corpus is not what the thesis claims it is. *(Whether to
   include non-Mycobacterium actinobacteriophage as domain-adaptation data is a
   real choice — more tokens, less specificity. Decide deliberately, §8.)*
3. **Roster counts include unsequenced phages.** Cluster G's 112 members are
   isolates, not genomes; intersect with the sequenced set before counting.

Size this in **tokens, not genomes** — Evo tokenizes at single-nucleotide
resolution:

- *Mycobacterium* only: ~2,600 × ~50 kbp ≈ **130 Mbp ≈ 130M tokens**
- All sequenced actinobacteriophage: ~6,059 × ~50 kbp ≈ **300 Mbp**
- After 95% ANI dereplication: expect a substantial collapse — SEA-PHAGES holds
  many near-identical isolates. The exact figure comes out of the MMseqs2 step.
- gp22 homolog regions only: ≈ **4 Mbp**

130M tokens is comfortable for **LoRA** domain adaptation and still thin for
full fine-tuning. The post-dereplication number is the honest one to report.

### phagesdb API — the one thing that will bite you

**The API silently ignores query parameters it does not recognize and returns
the full collection instead of an error.** Verified 2026-11-05:

```
/api/phages/?subcluster=G1     -> count = 32417
/api/phages/?cluster=G         -> count = 32417
/api/phages/?seq_finished=True -> count = 32417
/api/phages/                   -> count = 32417   (identical)
/api/genes/?phage_name=BPs     -> returned 20ES's genes
```

So a script that "filters" server-side gets everything and never finds out.
**All filtering in this project is client-side.** Cluster membership comes from
the roster endpoints, which do work: `/api/clusters/G/` and
`/api/subclusters/G1/` return a `phage_set` list of names.

Second trap, already fixed but worth knowing: `host_genus` and `host_species`
come back as **nested objects**, not names, so naive fallback logic writes
dicts into the table and every host filter then matches nothing. See
`_scalar()` in `scripts/fetch/phagesdb.py`.

`scripts/fetch/smoke_test_api.py` asserts both behaviors. Run it before any
large fetch — it needs only `requests`, so it works on the login node without
the conda env, and it will tell you if phagesdb ever fixes its filters.

Compute nodes have **direct outbound internet** (verified on bo44: HTTP 200 to
phagesdb.org and eutils.ncbi.nlm.nih.gov, no proxy), so downloads run as jobs.

**Split by cluster, never randomly.** SEA-PHAGES is heavily redundant with
near-identical isolates of popular phages; a random train/val split leaks
duplicates into validation and makes perplexity meaningless. Hold out whole
clusters, and hold out BPs itself.

---

## 3. Hardware — the GPU question, resolved

Short version: **bora's own GPUs cannot run Evo 2, but W&M has Ampere GPUs on
other SciClone clusters that can. Target `gulf`.**

### What bora (this login node) has

```
batch (default)  45 nodes   20 cores,  128 GB RAM,  no GPU,  3-day limit
hima              7 nodes   32 cores,  257 GB RAM,  3-day limit
  └─ hi07         1× Tesla V100-PCIE-16GB   (sm_70)
  └─ hi04, hi05   1× Tesla P100-PCIE-16GB   (sm_60)
  └─ hi01-03, hi06   no GPU  (hi03 has 1 TB RAM)
```

Three GPUs, all 16 GB, all pre-Ampere. `sacctmgr show cluster` returns only
`bora`, so the other clusters are invisible from here — each runs its own Slurm
controller and needs its own SSH session.

### Facility-wide GPU inventory

From the W&M RC hardware inventory (`wm.edu/offices/it/services/researchcomputing/
atwm/systemarchitecture/nodes/`), cross-referenced with the dashboards at
<https://hpc.wm.edu/grids/>:

| Cluster | Nodes | GPU | VRAM | Arch | bf16 | FP8 | Scheduler |
|---|---|---|---|---|---|---|---|
| **gulf** `gu03-gu06` | 4 | 2× **A40** | 48 GB | sm_86 | ✅ | ❌ | Slurm |
| **astral** `as01` | 1 | 8× **A30** | 24 GB | sm_80 | ✅ | ❌ | Slurm |
| bora `hima` | 3 | P100 / V100 | 16 GB | sm_60/70 | ❌ | ❌ | Slurm |
| k8s `jdserver2` | 1 | 4× **H100** | 96 GB | sm_90 | ✅ | ✅ | Kubernetes, restricted |
| k8s `brewster` | 1 | **GH200** | 96 GB | sm_90 | ✅ | ✅ | Kubernetes, restricted |
| k8s `jdserver1` | 1 | 8× **L40S** | 48 GB | sm_89 | ✅ | ✅ | Kubernetes, restricted |
| k8s `gu07-gu19` | 13 | 2× A40 | 48 GB | sm_86 | ✅ | ❌ | Kubernetes |
| k8s `ts4` / `dss` | 2 | RTX 6000 / T4 | 24/16 GB | sm_75 | ❌ | ❌ | Kubernetes |

Also worth knowing for the CPU stages: `kuro` has 47 nodes × 64 AMD EPYC 9334
cores (384 GB) — roughly 3,000 cores, far more than bora's 900, and the better
home for the filter cascade and its scaling study.

### What this means for Evo

**A40 clears the two blockers that mattered:** 48 GB of VRAM and native bf16.

| Model | On bora (16 GB, sm_70) | On gulf (2× A40, 96 GB/node, sm_86) |
|---|---|---|
| Evo 2 1B | plausible | easy, full fine-tune viable |
| Evo 2 7B | out | **inference fine; LoRA realistic** |
| Evo 2 40B | out | out (needs H100-class) |
| Evo 1 7B | out | workable |

One caveat to carry forward: **A40 and A30 are Ampere, so they still have no
native FP8** (that needs sm_89 Ada or sm_90 Hopper). Evo 2's reference
Vortex/Savanna path is built on Transformer Engine FP8, so plan on the **bf16
path**, which is what people run Evo 2 with on A100-class hardware. Budget time
for making that path work — it is the known-fiddly part of Evo 2 deployment,
and it is the reason to keep the HyenaDNA fallback in §3 alive until a forward
pass actually runs.

If the 40B model or the native FP8 path turns out to be necessary, the only
local option is the k8s H100/GH200/L40S nodes — restricted access, contact the
Data Science chair, and a Kubernetes/Jupyter workflow rather than Slurm. Treat
that as a separate escalation, not the plan.

### Access status — confirmed 2026-11-05

**The account has access to every non-lab-specific cluster, `gulf`, `astral`
and `kuro` included.** The earlier `Permission denied (publickey,password)`
from bora only reflected the absence of key-based auth between login nodes, not
a lack of entitlement.

SciClone shares `/sciclone/data10`, so this repo and all fetched data are
already visible from every cluster — nothing needs copying, and a job script
only needs its `--partition` and `--gres` changed to move between them.

Each cluster keeps `slurm.conf` in `/usr/local`, which is *not* shared, so
partition names and GRES strings cannot be read from bora. Capture them with:

```bash
ssh <cluster>.sciclone.wm.edu 'bash /path/to/MycoEvo/scripts/probe_cluster.sh'
ssh astral.sciclone.wm.edu 'bash /sciclone/data10/.../scripts/probe_cluster.sh'
ssh kuro.sciclone.wm.edu   'bash /sciclone/data10/.../scripts/probe_cluster.sh'
```

Output lands in `data/interim/cluster_probe/<cluster>.txt` on the shared
filesystem, readable from anywhere. The exact GRES string matters —
`--gres=gpu:a40:1` and `--gres=gpu:1` are not interchangeable, and a wrong
guess means a job that queues forever. bora's probe is already recorded there
as a reference.

### Target assignment per stage

Nothing in the pipeline needs to run where it currently sits. Assign each stage
to the cluster that fits it:

| Stage | Cluster | Why |
|---|---|---|
| Data fetch (§4 Stage 0) | **bora** `batch` | I/O-bound, single core, outbound internet confirmed |
| Dereplication, annotation | **kuro** or bora | CPU-parallel, no GPU |
| Filter cascade tiers 1–2 | **kuro** | ~3,000 cores; the scaling study belongs here |
| Model generation + likelihood | **gulf** (A40) | 48 GB + bf16 |
| ESMFold | **gulf**, or bora `hima` | fits either; see below |
| Foldseek | any CPU node | CPU-only |

**ESMFold is not blocked anywhere.** Via
`transformers.EsmForProteinFolding` in fp16 with `chunk_size` set, a ~300–700 aa
tail spike fits in 16 GB, so it runs on bora's V100 today without waiting for
gulf access. That makes it the cheapest real result available and the first
thing to try — it de-risks Stage 4 while the access question is still open.

### Fallbacks still in play

Keep these alive until an Evo 2 forward pass actually runs on gulf, because the
bf16 path is the fiddly part:

1. **Swap the model.** **HyenaDNA** (tiny, long-context, designed for exactly
   this hardware), Nucleotide Transformer 500M, or GPN. The science holds —
   generation plus a hard filter cascade — and the thesis reports the
   substitution as a resource constraint. Weaker generation, complete project.
2. **NSF ACCESS Explore allocation.** Free, suited to an honors thesis, gets
   A100/H100 time on Delta or Bridges-2. ~1–2 week turnaround. Now a hedge
   rather than a necessity, but cheap to request and the obvious answer if the
   bf16 path stalls or gulf is heavily contended (4 nodes is not many).
3. **CPU likelihood scoring.** kuro's ~3,000 cores make log-likelihood scoring
   of a few thousand 1.5 kb candidates tractable without any GPU, and it is an
   *excellent* parallelism story regardless of which model wins.

---

## 4. Pipeline design

### Stage 0 — Data

Pull Cluster G1 + broader Actinobacteriophage genomes from phagesdb.org, annotate,
and pin down exact gp22 coordinates in BPs.

### Stage 1 — Baseline before fine-tuning

Evo 2's context window swallows a 41.9 kb genome whole, so **in-context prompting
from BPs flanking regions is a legitimate baseline**. Run it first. If it works,
fine-tuning becomes a comparison rather than a dependency — and the project has a
result even if GPU access stays limited.

### Stage 2 — Generation

Mask or prompt from the gp22 region; sample candidate nucleotide sequences at
varying temperature. Record sampling parameters per candidate — they're needed
for the thesis and for diagnosing a bad batch.

### Stage 3 — Filter cascade

**Order by cost.** Every stage is a hard gate, and the funnel count at each gate
goes in the thesis. Microseconds first, minutes last:

| Tier | Check | Cost |
|---|---|---|
| 1 | Nucleotide-character validity | µs |
| 1 | Length range | µs |
| 1 | GC content (vs. BPs 66.6%) | µs |
| 1 | Homopolymer run length | µs |
| 1 | Reading-frame integrity / ORF intact | ms |
| 2 | Annotation hits (HMM / MMseqs2 vs. phage DBs) | s |
| 2 | Tropism constraints | s |
| 3 | Model log-likelihood | GPU fwd pass |
| 4 | ESMFold structure + pLDDT | s–min, GPU |
| 4 | Foldseek vs. WT gp22 and known tail spikes | s, CPU |

**Dropped from the original plan:** AlphaFold (ESMFold is sufficient and far
cheaper), and the redundant scorer stack. NT v3 / GPN-Star / EVEE / Evo
likelihood all measure strongly correlated things on a single 1 kb coding
region — pick **one or two** and spend the savings on validation. If using EVEE,
run it on translated gp22 and note that phage tail spikes are out of its training
domain.

**Host-range predictors are the weakest link.** Published tools (PhageHostLearn,
HostPhinder, iPHoP) are trained mostly on coliphage and enterics and will not
transfer to mycobacteria. State this as a limitation in the thesis. Prefer a
**structural proxy**: does the predicted receptor-binding domain fold confidently,
and how does its surface differ from WT (Foldseek / surface comparison)?

### Stage 4 — Validation arm (highest-value piece)

Before trusting any ranking, score four sets through the identical cascade:

| Set | Purpose |
|---|---|
| WT gp22 | Must pass everything. Sanity check. |
| Known gp22 mutants with published host-range outcomes | Must score **well**. |
| Random mutants at matched edit distance | Must score **poorly**. |
| Generated candidates | The actual output. |

**If the stack cannot separate known broad-host mutants from random mutants at
matched edit distance, it is not ready to pick candidates.** This is what turns
the project from "generates plausible sequences" into "demonstrably enriches for
function," and it's the result a thesis committee will press on.

### Stage 5 — Diversity selection

Joint objective, not a post-filter: **greedy max-min selection on amino-acid
distance, subject to a floor on the viability score.** Selecting purely for
lowest identity to WT picks the least viable sequences.

Also apply: fuzzy protein boundary matching, gene-count consistency.

### Stage 6 — Output

Final panel with viability and diversity statistics, formatted for wet-lab
synthesis.

---

## 5. Scaling story

The filter cascade is embarrassingly parallel over candidates — the natural place
for a scaling study.

- Build Stage 3 as a **SLURM array over candidate shards** from day one.
- **Instrument timing per stage per shard** from the first run. Retrofitting
  instrumentation after the fact is how scaling studies die.
- Strong scaling on **kuro**: 1 → 8 → 64 → 640 → ~3,000 cores (47 nodes × 64
  AMD EPYC 9334). That is a wide enough range to show a real curve and to find
  where the cascade stops scaling.
- **Cross-architecture comparison, free of charge:** the same cascade on bora
  (Intel E5-2640, 20 cores/node) versus kuro (AMD EPYC 9334, 64 cores/node) is a
  legitimate secondary result, and the two clusters share a filesystem so no
  data moves.
- GPU stages: document queue contention on gulf's 4 nodes as a real bottleneck —
  that is itself a finding, not a failure.

Designing it this way means the scaling study falls out of work that had to
happen anyway.

---

## 6. Repo layout

```
MycoEvo/
├── AGENTS.md          HPC rules — conda via modules, no login-node compute
├── PROJECT.md         this file
├── README.md
├── config/
│   └── project.yaml   BPs facts + filter thresholds (single source of truth)
├── env/
│   ├── mycoevo-bio.yml   CPU bioinformatics env
│   └── mycoevo-dl.yml    GPU / deep-learning env
├── data/
│   ├── raw/           downloads (gitignored)
│   ├── interim/       dereplicated, annotated intermediates (gitignored)
│   └── reference/     BPs genome, WT gp22, known-mutant set (small, tracked)
├── scripts/
│   ├── probe_cluster.sh   record a cluster's Slurm layout (run per cluster)
│   ├── fetch/         phagesdb retrieval + API smoke test
│   ├── corpus/        ANI dereplication, train/val splits
│   ├── filter/        cascade tiers 1–2
│   ├── score/         likelihood, ESMFold, Foldseek
│   └── select/        diversity down-selection
├── slurm/             job scripts, numbered in run order
├── results/           funnel counts, timings, final panel (gitignored)
├── logs/              job output (gitignored)
└── notebooks/         exploration
```

Thresholds live in `config/project.yaml`, not scattered in scripts — the thesis
needs one authoritative table of filter parameters.

---

## 7. Next steps

Checked items are done. Work top to bottom.

- [x] Repo skeleton, `.gitignore`, env specs, this document
- [x] phagesdb fetch scripts + API smoke test (`scripts/fetch/`), corpus sized
      against the live API
- [ ] **Probe the clusters** — run `scripts/probe_cluster.sh` on gulf, astral
      and kuro (§3, Access status). Needed before any job script can target
      them; results land on the shared filesystem
- [ ] Build conda envs: `sbatch slurm/00_build_envs.sbatch`
- [ ] Fetch data: `sbatch slurm/01_fetch_data.sbatch` — metadata, BPs reference
      + gp22, cluster G, full *Mycobacterium* corpus
- [ ] Dereplicate: `sbatch slurm/02_corpus_prep.sbatch` — skani at 95% ANI /
      85% AF; **record the effective corpus size in §2**
- [ ] Paste the gp22 coordinates the fetch job prints into
      `config/project.yaml` (the `null` fields under `template:` and
      `filters.tier1_sequence:`)
- [ ] **Confirm gp22's product annotation really is a tail spike / minor tail
      protein.** `fetch_reference.py` matches on gene number, which differs
      between deposits; check `data/reference/BPs_cds.tsv` by hand
- [ ] Verify ESMFold runs on hi07 (V100, fp16, `chunk_size`) with WT gp22 —
      cheapest real validation available, and it de-risks Stage 4
- [ ] Assemble the **known gp22 mutant set** with published host-range outcomes
      (literature search; Hatfull lab papers). This gates Stage 4 — without it
      there is no way to validate the scoring stack
- [ ] Build the cluster-wise train/val split — must drop **BPs's entire ANI
      component**, not just BPs (`is_holdout` in `*.derep.tsv`); a 99%-identical
      G1 sibling left in training leaks the target
- [ ] Implement filter cascade tiers 1–2 as a SLURM array with per-stage timing
- [ ] Validate the cascade on WT + known mutants + matched random mutants
      **before any generation**
- [ ] Only then: baseline model generation (Stage 1)

---

## 8. Open questions

1. ~~**Does W&M have Ampere+ GPU access?**~~ **RESOLVED 2026-11-05** — yes:
   `gulf` has 4 nodes × 2× A40 (48 GB, sm_86) and `astral` has 8× A30 (24 GB,
   sm_80), both on Slurm. Remaining sub-question: **is the account enabled on
   those clusters?** (§3, Access status)
2. **Exact gp22 coordinates and length in BPs?** Needed to set length and GC
   thresholds. Fill after annotation.
3. **Which known gp22 mutants have published host-range phenotypes, and how
   many?** If this set is very small (<5), the Stage 4 validation is
   underpowered and the thesis needs to say so explicitly.
4. **Confirm the Ko et al. 2025 citation** (journal, volume, authors) before
   writing it up.
5. **Which single scorer** to keep alongside Evo likelihood? Decide after seeing
   whether any of them separate known mutants from random ones.
6. **Include non-*Mycobacterium* actinobacteriophage in the fine-tuning
   corpus?** Mycobacterium-only is ~2,600 genomes / ~130 Mbp; all sequenced
   actinobacteriophage is ~6,059 / ~300 Mbp. More tokens versus less host
   specificity. `fetch_genomes.py --host-genus` makes either set a one-line
   change, so this can be tested empirically on held-out G1 perplexity rather
   than argued.
7. **Does the BPs gene-22 annotation actually say tail spike?** The fetch script
   locates gene 22 by number across `gene`, `locus_tag` and `product`
   qualifiers, but numbering is not stable between deposits. Verify before
   committing to the target.

---

## 9. Progress log

| Date | Entry |
|---|---|
| 2026-10-29 | Repo scaffolded. Surveyed bora hardware — found only 3× 16 GB pre-Ampere GPUs, which blocks Evo 2's FP8 path. Logged as the project's top open question. Pipeline revised: cost-ordered filter cascade, AlphaFold and redundant scorers dropped, control arm added as a gate on candidate selection. |
| 2026-11-05 | Cluster access confirmed by maintainer — all non-lab-specific clusters, gulf/astral/kuro included. Added `scripts/probe_cluster.sh` to capture each cluster's partitions and GRES strings onto the shared filesystem, since `slurm.conf` lives in unshared `/usr/local`. Wrote the ANI dereplication step (`scripts/corpus/dereplicate.py`, skani at MIUViG 95% ANI / 85% AF) and `slurm/02_corpus_prep.sbatch`. Switched genome-level dereplication from MMseqs2 to skani — MMseqs2 clusters by local alignment, which answers a different question than whole-genome ANI. Identified a leakage trap: holding out BPs alone is insufficient, so the script flags BPs's whole ANI component as holdout. |
| 2026-11-05 | **GPU blocker resolved.** W&M's RC hardware inventory shows `gulf` with 4 nodes × 2× A40 (48 GB, sm_86) and `astral` with 8× A30 (24 GB, sm_80), both on Slurm — enough VRAM and native bf16 for Evo 2 7B with LoRA. Also found `kuro` (47 × 64 EPYC cores) for the CPU cascade and scaling study. Evo 2 40B and the native FP8 path remain out (A40 is sm_86; FP8 needs sm_89+), so plan on bf16. Stages reassigned per cluster; §3 rewritten. SSH from bora to gulf/astral/kuro is refused under BatchMode, so account access there is still unconfirmed. |
| 2026-11-05 | Fetch layer written and tested against the live API (`scripts/fetch/`). Found that phagesdb silently ignores query filters and returns everything — all filtering moved client-side, with a smoke test asserting it. Found and fixed a nested-object bug in the host fields that would have made host filtering match nothing. Corpus re-sized from the API: 6,059 sequenced phages, but only ~43% mycobacteriophage (~2,600 / ~130 Mbp), vs. the ">1,500" working estimate. Confirmed BPs = 41,901 bp / 66.6% GC / G1 / annotated / 63 ORFs / NC_010762, and that compute nodes have outbound internet. |
