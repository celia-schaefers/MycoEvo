#!/usr/bin/env python3
"""Tier 4a: ESMFold structure prediction and pLDDT scoring.

Folds each tier-2-passing candidate protein with ESMFold (via the
transformers EsmForProteinFolding path, which avoids the openfold build
dependency), records per-residue and mean pLDDT, saves PDB structures for
the Foldseek comparison step, and filters on a pLDDT floor.

Hardware notes (see PROJECT.md §3):
  - bora hi07 V100 16 GB: works in fp16 with chunk_size=64
  - gulf A40 48 GB: works in fp16 or bf16, larger chunk_size feasible
  - A 300–700 aa tail spike fits comfortably in 16 GB with chunking.

Reads thresholds from config/project.yaml; CLI flags override.

Outputs (all in --output-dir):
  tier4_esmfold_results.parquet    per-candidate pLDDT + metadata
  structures/<seq_id>.pdb          predicted structures (for Foldseek)
  tier4_esmfold_passing.faa        proteins that met the pLDDT floor
  tier4_esmfold_funnel.json        gate counts
  tier4_esmfold_timing.json        per-candidate and total timing

Usage (from repo root, inside mycoevo-dl env, on a GPU node):
    python scripts/score/esmfold_score.py \\
        --input results/filter/tier2_passing.faa
    python scripts/score/esmfold_score.py \\
        --input results/filter/tier2_passing.faa \\
        --min-plddt 70 --chunk-size 64 --precision fp16
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"

log = logging.getLogger("esmfold")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_thresholds(config_path: Path, cli: argparse.Namespace) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    t4 = cfg.get("filters", {}).get("tier4_structure", {})
    return {
        "min_plddt": cli.min_plddt if cli.min_plddt is not None else float(t4.get("min_plddt", 70)),
        "precision": cli.precision or t4.get("precision", "fp16"),
        "chunk_size": cli.chunk_size if cli.chunk_size is not None else int(t4.get("chunk_size", 64)),
    }


# ---------------------------------------------------------------------------
# ESMFold
# ---------------------------------------------------------------------------

def load_model(precision: str, chunk_size: int):
    """Load ESMFold via transformers (no openfold dependency)."""
    from transformers import EsmForProteinFolding, EsmTokenizer

    log.info("loading ESMFold model (precision=%s, chunk_size=%d)", precision, chunk_size)
    tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")

    model.esm = model.esm.half() if precision == "fp16" else model.esm
    model.trunk.set_chunk_size(chunk_size)

    if torch.cuda.is_available():
        model = model.cuda()
        log.info("model on %s (%s)", torch.cuda.get_device_name(), precision)
    else:
        log.warning("no GPU detected — ESMFold will be very slow on CPU")

    model.eval()
    return model, tokenizer


def fold_sequence(model, tokenizer, seq_id: str, protein: str, pdb_dir: Path) -> dict:
    """Fold a single protein and return pLDDT + timing."""
    t0 = time.perf_counter()

    inputs = tokenizer(protein, return_tensors="pt", add_special_tokens=False)
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    # pLDDT is in outputs.plddt, shape (1, L) — values 0–100
    plddt = outputs.plddt[0].cpu().numpy()
    mean_plddt = float(np.mean(plddt))

    # Save PDB
    pdb_str = outputs_to_pdb(outputs, protein, plddt)
    pdb_path = pdb_dir / f"{seq_id}.pdb"
    pdb_path.write_text(pdb_str)

    wall_s = time.perf_counter() - t0

    return {
        "seq_id": seq_id,
        "length_aa": len(protein),
        "mean_plddt": round(mean_plddt, 2),
        "min_plddt": round(float(np.min(plddt)), 2),
        "max_plddt": round(float(np.max(plddt)), 2),
        "pdb_path": str(pdb_path),
        "wall_s": round(wall_s, 3),
    }


def outputs_to_pdb(outputs, sequence: str, plddt: np.ndarray) -> str:
    """Convert ESMFold outputs to a PDB string.

    Uses the built-in conversion when available, otherwise writes a minimal
    PDB from atom positions.
    """
    # transformers ≥ 4.39 provides output_to_pdb
    try:
        from transformers.models.esm.openfold_utils.protein import Protein, to_pdb

        atom_positions = outputs.positions[-1].cpu().numpy()[0]
        atom_mask = outputs.atom37_atom_exists.cpu().numpy()[0]

        # Map 1-letter to 3-letter codes
        restype_1to3 = {
            "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
            "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
            "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
            "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
        }
        aatype = np.array([
            list(restype_1to3.keys()).index(aa) if aa in restype_1to3 else 0
            for aa in sequence
        ])

        protein = Protein(
            atom_positions=atom_positions,
            atom_mask=atom_mask,
            aatype=aatype,
            residue_index=np.arange(len(sequence)),
            b_factors=np.tile(plddt[:, None], (1, atom_mask.shape[-1])),
            chain_index=np.zeros(len(sequence), dtype=int),
        )
        return to_pdb(protein)
    except (ImportError, AttributeError, Exception) as exc:
        log.debug("Protein/to_pdb unavailable (%s), writing minimal PDB from coords", exc)
        return _minimal_pdb(outputs, sequence, plddt)


def _minimal_pdb(outputs, sequence: str, plddt: np.ndarray) -> str:
    """Write a CA-only PDB when the full conversion is unavailable."""
    restype_1to3 = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }

    # positions shape: (num_layers, batch, L, 37, 3) — take last layer, CA=1
    positions = outputs.positions[-1][0].cpu().numpy()
    lines = ["HEADER    ESMFOLD PREDICTION"]
    for i, (aa, coord, score) in enumerate(zip(sequence, positions, plddt)):
        resname = restype_1to3.get(aa, "UNK")
        ca = coord[1]  # atom index 1 = CA in atom37 layout
        lines.append(
            f"ATOM  {i+1:>5d}  CA  {resname} A{i+1:>4d}    "
            f"{ca[0]:8.3f}{ca[1]:8.3f}{ca[2]:8.3f}"
            f"  1.00{score:6.2f}           C  "
        )
    lines.append("END")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_outputs(
    results: pd.DataFrame,
    funnel: dict,
    timing: dict,
    thresholds: dict,
    input_fasta: Path,
    out_dir: Path,
    label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_" if label else ""

    parquet_path = out_dir / f"{prefix}tier4_esmfold_results.parquet"
    results.to_parquet(parquet_path, index=False)
    log.info("wrote %s (%d rows)", parquet_path, len(results))

    # Passing protein FASTA
    passing_ids = set(results.loc[results["pass_plddt"], "seq_id"])
    faa_path = out_dir / f"{prefix}tier4_esmfold_passing.faa"
    n_written = 0
    with open(faa_path, "w") as fh:
        for rec in SeqIO.parse(input_fasta, "fasta"):
            if rec.id in passing_ids:
                fh.write(f">{rec.description}\n{str(rec.seq)}\n")
                n_written += 1
    log.info("wrote %s (%d passing)", faa_path, n_written)

    funnel_path = out_dir / f"{prefix}tier4_esmfold_funnel.json"
    with open(funnel_path, "w") as fh:
        json.dump({"thresholds": {"min_plddt": thresholds["min_plddt"]}, "funnel": funnel}, fh, indent=2)

    timing_path = out_dir / f"{prefix}tier4_esmfold_timing.json"
    with open(timing_path, "w") as fh:
        json.dump(timing, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", required=True, type=Path, help="protein FASTA (tier2_passing.faa)")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "score")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--label", default="")
    p.add_argument("--min-plddt", type=float, default=None)
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default=None)
    p.add_argument("--chunk-size", type=int, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.input.exists():
        log.error("input not found: %s", args.input)
        return 1

    thresholds = load_thresholds(args.config, args)
    log.info("ESMFold: precision=%s, chunk_size=%d, min_plddt=%.1f",
             thresholds["precision"], thresholds["chunk_size"], thresholds["min_plddt"])

    records = list(SeqIO.parse(args.input, "fasta"))
    log.info("loaded %d protein sequences", len(records))
    if not records:
        log.warning("no records — writing empty outputs")
        empty = pd.DataFrame(columns=["seq_id", "mean_plddt", "pass_plddt"])
        write_outputs(empty, {"input": 0, "pass_plddt": 0}, {}, thresholds, args.input, args.output_dir, args.label)
        return 0

    model, tokenizer = load_model(thresholds["precision"], thresholds["chunk_size"])

    pdb_dir = args.output_dir / "structures"
    pdb_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    fold_times = []
    for i, rec in enumerate(records):
        protein = str(rec.seq)
        log.info("[%d/%d] folding %s (%d aa)", i + 1, len(records), rec.id, len(protein))
        try:
            row = fold_sequence(model, tokenizer, rec.id, protein, pdb_dir)
            fold_times.append(row["wall_s"])
            rows.append(row)
        except Exception as exc:
            log.error("failed to fold %s: %s", rec.id, exc)
            rows.append({
                "seq_id": rec.id,
                "length_aa": len(protein),
                "mean_plddt": 0.0,
                "min_plddt": 0.0,
                "max_plddt": 0.0,
                "pdb_path": "",
                "wall_s": 0.0,
                "error": str(exc),
            })

    df = pd.DataFrame(rows)
    df["pass_plddt"] = df["mean_plddt"] >= thresholds["min_plddt"]

    funnel = {
        "input": len(df),
        "pass_plddt": int(df["pass_plddt"].sum()),
    }

    timing = {
        "n_candidates": len(df),
        "total_fold_s": round(sum(fold_times), 2),
        "mean_per_candidate_s": round(sum(fold_times) / len(fold_times), 3) if fold_times else 0,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "precision": thresholds["precision"],
        "chunk_size": thresholds["chunk_size"],
    }

    write_outputs(df, funnel, timing, thresholds, args.input, args.output_dir, args.label)

    print()
    print("=" * 60)
    print("TIER 4a — ESMFold pLDDT")
    print("=" * 60)
    print(f"  input           {funnel['input']:>6}")
    print(f"  pass pLDDT≥{thresholds['min_plddt']:<4} {funnel['pass_plddt']:>6}")
    if fold_times:
        print(f"  mean fold time  {timing['mean_per_candidate_s']:.1f} s/candidate")
        print(f"  total fold time {timing['total_fold_s']:.1f} s")
    print("=" * 60)
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
