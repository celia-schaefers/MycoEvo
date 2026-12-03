#!/usr/bin/env python3
"""Tier 4 — structure prediction and comparison.

1. Translates each candidate nucleotide sequence to protein.
2. Predicts structure with ESMFold (fp16, chunk_size=64 to fit 16 GB).
3. Records per-residue pLDDT; filters on mean pLDDT.
4. Runs Foldseek to compare predicted structures against WT gp22.

Usage:
    python -I scripts/score/structure.py \
        --candidates results/filter/tier2_annotation/tier2_pass.fasta \
        --wt-pdb data/interim/structures/wt_gp22.pdb \
        --config config/project.yaml \
        --outdir results/score/structure
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def parse_fasta(path):
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if header is not None:
        yield header, "".join(chunks)


def translate(nuc_seq, frame=0):
    codon_table = {
        "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
        "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
        "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
        "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
        "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
        "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
        "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
        "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
        "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
        "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
        "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
        "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
        "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
        "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
        "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
        "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
    }
    prot = []
    seq = nuc_seq.upper()
    for i in range(frame, len(seq) - 2, 3):
        codon = seq[i : i + 3]
        aa = codon_table.get(codon, "X")
        if aa == "*":
            break
        prot.append(aa)
    return "".join(prot)


def predict_esmfold(aa_seq, name, pdb_dir, device="cuda", chunk_size=64):
    """Predict structure with ESMFold. Returns (pdb_path, mean_plddt, per_residue_plddt)."""
    import torch
    from transformers import EsmForProteinFolding, EsmTokenizer

    tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
    model = model.to(device)
    if torch.cuda.is_bf16_supported():
        model = model.to(torch.bfloat16)
    model.trunk.set_chunk_size(chunk_size)

    inputs = tokenizer(aa_seq, return_tensors="pt", add_special_tokens=False).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    plddt = outputs["plddt"][0].squeeze(-1).cpu().float().numpy()
    mean_plddt = float(plddt.mean())

    outputs_f32 = {
        k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
        for k, v in outputs.items()
    }
    pdb_str = model.output_to_pdb(outputs_f32)[0]
    pdb_path = os.path.join(pdb_dir, f"{name}.pdb")
    with open(pdb_path, "w") as fh:
        fh.write(pdb_str)

    return pdb_path, mean_plddt, plddt.tolist()


class ESMFoldPredictor:
    """Persistent ESMFold model to avoid reloading per candidate."""

    def __init__(self, device="cuda", chunk_size=64, precision="bf16"):
        self.device = device
        self.chunk_size = chunk_size
        self.precision = precision
        self.model = None
        self.tokenizer = None

    def load(self):
        import torch
        from transformers import EsmForProteinFolding, EsmTokenizer

        self._patch_compute_tm()

        self.tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
        self.model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        self.model = self.model.to(self.device)

        if self.precision == "bf16" and torch.cuda.is_bf16_supported():
            self.model = self.model.to(torch.bfloat16)
        elif self.precision == "fp16":
            self.model.half()
        # else: keep fp32

        self.model.trunk.set_chunk_size(self.chunk_size)
        self.model.eval()

    @staticmethod
    def _patch_compute_tm():
        """Fix transformers bug where compute_tm crashes on empty nonzero()."""
        import torch
        import transformers.models.esm.openfold_utils.loss as of_loss
        import transformers.models.esm.modeling_esmfold as esm_fold

        _orig = of_loss.compute_tm

        def _safe_compute_tm(logits, *args, **kwargs):
            try:
                return _orig(logits, *args, **kwargs)
            except IndexError:
                return torch.tensor(0.0, device=logits.device)

        of_loss.compute_tm = _safe_compute_tm
        esm_fold.compute_tm = _safe_compute_tm

    def predict(self, aa_seq, name, pdb_dir):
        import torch

        os.makedirs(pdb_dir, exist_ok=True)
        inputs = self.tokenizer(
            aa_seq, return_tensors="pt", add_special_tokens=False
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        plddt = outputs["plddt"][0].squeeze(-1).cpu().float().numpy()
        mean_plddt = float(plddt.mean())

        outputs_f32 = {
            k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            for k, v in outputs.items()
        }
        pdb_str = self.model.output_to_pdb(outputs_f32)[0]
        pdb_path = os.path.join(pdb_dir, f"{name}.pdb")
        with open(pdb_path, "w") as fh:
            fh.write(pdb_str)

        return pdb_path, mean_plddt, plddt.tolist()


def run_foldseek(query_pdb, target_pdb, outdir):
    """Compare two structures with Foldseek. Returns TM-score and RMSD."""
    result_path = os.path.join(outdir, "foldseek_result.tsv")

    cmd = [
        "foldseek", "easy-search",
        query_pdb, target_pdb, result_path, outdir + "/tmp",
        "--format-output", "query,target,alntmscore,lddt,rmsd",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None

    if os.path.exists(result_path) and os.path.getsize(result_path) > 0:
        with open(result_path) as fh:
            parts = fh.readline().strip().split("\t")
            if len(parts) >= 5:
                return float(parts[2]), float(parts[4])
    return None, None


def run_foldseek_batch(pdb_dir, wt_pdb, outdir):
    """Run Foldseek for all PDBs in a directory against WT."""
    result_path = os.path.join(outdir, "foldseek_all.tsv")
    tmp_dir = os.path.join(outdir, "foldseek_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    cmd = [
        "foldseek", "easy-search",
        pdb_dir, wt_pdb, result_path, tmp_dir,
        "--format-output", "query,target,alntmscore,lddt,rmsd",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Foldseek failed: {e}", file=sys.stderr)
        return {}

    results = {}
    if os.path.exists(result_path):
        with open(result_path) as fh:
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) >= 5:
                    qname = Path(parts[0]).stem
                    results[qname] = {
                        "tmscore": float(parts[2]),
                        "lddt": float(parts[3]),
                        "rmsd": float(parts[4]),
                    }
    return results


def run_tier4(candidates_path, wt_pdb, config, outdir, device="cuda",
              precision="bf16"):
    """Run full tier-4 scoring. Returns rows and stats."""
    os.makedirs(outdir, exist_ok=True)

    t4 = config["filters"]["tier4_structure"]
    min_plddt = t4.get("min_plddt", 70)
    chunk_size = t4.get("chunk_size", 64)

    pdb_dir = os.path.join(outdir, "pdbs")
    os.makedirs(pdb_dir, exist_ok=True)

    # Load ESMFold once
    predictor = ESMFoldPredictor(device=device, chunk_size=chunk_size,
                                 precision=precision)
    print("Loading ESMFold...", flush=True)
    predictor.load()
    print("ESMFold loaded.", flush=True)

    records = list(parse_fasta(candidates_path))
    plddt_rows = []

    for idx, (name, nuc_seq) in enumerate(records):
        aa_seq = translate(nuc_seq)
        if len(aa_seq) < 10:
            plddt_rows.append({
                "name": name, "aa_length": len(aa_seq),
                "mean_plddt": 0.0, "pdb_path": "",
                "tier4_plddt_pass": False,
            })
            continue

        t0 = time.time()
        pdb_path, mean_plddt, _ = predictor.predict(aa_seq, name, pdb_dir)
        elapsed = time.time() - t0

        plddt_rows.append({
            "name": name,
            "aa_length": len(aa_seq),
            "mean_plddt": mean_plddt,
            "pdb_path": pdb_path,
            "tier4_plddt_pass": mean_plddt >= min_plddt,
            "predict_time_s": f"{elapsed:.1f}",
        })

        if (idx + 1) % 10 == 0:
            print(f"  predicted {idx + 1}/{len(records)}", flush=True)

    # Foldseek comparison for passing structures
    print("Running Foldseek comparisons...", flush=True)
    foldseek_results = {}
    if wt_pdb and os.path.exists(wt_pdb):
        foldseek_results = run_foldseek_batch(pdb_dir, wt_pdb, outdir)

    # Combine results
    rows = []
    for pr in plddt_rows:
        name = pr["name"]
        fs = foldseek_results.get(name, {})
        rows.append({
            "name": name,
            "aa_length": pr["aa_length"],
            "mean_plddt": f"{pr['mean_plddt']:.2f}",
            "plddt_pass": pr["tier4_plddt_pass"],
            "tmscore_to_wt": f"{fs.get('tmscore', 0):.4f}" if fs else "",
            "rmsd_to_wt": f"{fs.get('rmsd', 0):.2f}" if fs else "",
            "predict_time_s": pr.get("predict_time_s", ""),
        })

    # Write TSV
    tsv_path = os.path.join(outdir, "structure_scores.tsv")
    fieldnames = ["name", "aa_length", "mean_plddt", "plddt_pass",
                  "tmscore_to_wt", "rmsd_to_wt", "predict_time_s"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    n_pass = sum(1 for r in rows if r["plddt_pass"])
    stats = {
        "total": len(rows),
        "plddt_pass": n_pass,
        "plddt_fail": len(rows) - n_pass,
    }

    stats_path = os.path.join(outdir, "structure_stats.json")
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)

    return rows, stats


def main():
    parser = argparse.ArgumentParser(description="Tier-4 structure scoring")
    parser.add_argument("--candidates", required=True, help="Input FASTA (nucleotide)")
    parser.add_argument("--wt-pdb", default=None, help="WT gp22 PDB for Foldseek comparison")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/score/structure")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    _, stats = run_tier4(args.candidates, args.wt_pdb, cfg, args.outdir,
                         args.device, args.precision)

    print(f"\nStructure: {stats['plddt_pass']}/{stats['total']} pass pLDDT threshold, "
          f"{stats['plddt_fail']} fail")


if __name__ == "__main__":
    main()
