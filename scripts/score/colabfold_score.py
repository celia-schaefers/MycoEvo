#!/usr/bin/env python3
"""Tier 4b: AlphaFold2 structure prediction via ColabFold.

Predicts structures for a panel of gp22 protein variants using ColabFold's
AlphaFold2 pipeline with MSA from the MMseqs2 API server.

Key optimization: since all candidates are variants of the same protein (gp22),
the MSA is generated once for the WT sequence and reused for all variants.
Only the query row of the MSA changes per candidate.

Outputs (in --outdir):
  af2_scores.tsv              per-candidate pLDDT + pTM scores
  af2_summary.json            aggregate stats
  structures/<name>.pdb       predicted structures
  structures/<name>_pae.json  predicted aligned error matrices

Usage:
    python -I scripts/score/colabfold_score.py \\
        --candidates results/select/panel/panel_aa.fasta \\
        --wt-fasta data/reference/BPs_gp22.faa \\
        --outdir results/score/af2_panel \\
        --device cuda
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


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
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def fetch_msa(wt_sequence, outdir, use_env=True):
    """Fetch MSA for the WT sequence via ColabFold API server."""
    from colabfold.colabfold import run_mmseqs2

    msa_dir = os.path.join(outdir, "msa")
    os.makedirs(msa_dir, exist_ok=True)

    a3m_path = os.path.join(msa_dir, "wt_msa.a3m")
    if os.path.exists(a3m_path):
        print(f"Reusing cached MSA: {a3m_path}", flush=True)
        with open(a3m_path) as f:
            return f.read()

    print("Fetching MSA from ColabFold API server...", flush=True)
    t0 = time.time()

    a3m_lines = run_mmseqs2(
        wt_sequence,
        str(msa_dir),
        use_env=use_env,
        use_pairing=False,
    )

    # run_mmseqs2 returns a list of a3m strings (one per query)
    if isinstance(a3m_lines, list):
        a3m_text = a3m_lines[0]
    else:
        a3m_text = a3m_lines

    with open(a3m_path, "w") as f:
        f.write(a3m_text)

    elapsed = time.time() - t0
    n_seqs = a3m_text.count(">")
    print(f"MSA fetched: {n_seqs} sequences in {elapsed:.0f}s", flush=True)

    return a3m_text


def replace_query_in_a3m(a3m_text, new_query_seq, new_query_name):
    """Replace the first (query) sequence in an A3M alignment."""
    lines = a3m_text.split("\n")
    out = [f">{new_query_name}"]

    in_query = False
    past_query = False
    for line in lines:
        if line.startswith(">"):
            if not past_query:
                in_query = True
                past_query = False
                continue
            else:
                out.append(line)
                in_query = False
        elif in_query and not past_query:
            out.append(new_query_seq)
            past_query = True
            in_query = False
        else:
            out.append(line)

    return "\n".join(out)


def predict_structure(name, sequence, a3m_text, outdir, model_type="alphafold2_ptm",
                      num_recycles=3):
    """Run AF2 prediction for a single sequence using a precomputed MSA."""
    from colabfold.batch import get_queries, run
    import tempfile

    struct_dir = os.path.join(outdir, "structures")
    os.makedirs(struct_dir, exist_ok=True)

    # Write a temporary A3M with this variant's query
    variant_a3m = replace_query_in_a3m(a3m_text, sequence, name)

    with tempfile.TemporaryDirectory() as tmpdir:
        a3m_path = os.path.join(tmpdir, f"{name}.a3m")
        with open(a3m_path, "w") as f:
            f.write(variant_a3m)

        result_dir = os.path.join(tmpdir, "results")
        os.makedirs(result_dir, exist_ok=True)

        queries, is_complex = get_queries(tmpdir)

        run(
            queries=queries,
            result_dir=result_dir,
            use_templates=False,
            num_recycles=num_recycles,
            model_type=model_type,
            num_models=1,
            is_complex=is_complex,
            keep_existing_results=False,
            rank_by="plddt",
            stop_at_score=100,
            recompile_padding=1.0,
        )

        # Find the best result
        pdb_files = list(Path(result_dir).glob(f"*rank_001*.pdb"))
        json_files = list(Path(result_dir).glob(f"*rank_001*.json"))
        score_files = list(Path(result_dir).glob(f"*scores_rank_001*.json"))

        result = {"name": name, "length_aa": len(sequence)}

        if pdb_files:
            import shutil
            dest_pdb = os.path.join(struct_dir, f"{name}.pdb")
            shutil.copy2(str(pdb_files[0]), dest_pdb)
            result["pdb_path"] = dest_pdb

        if score_files:
            with open(score_files[0]) as f:
                scores = json.load(f)
            result["mean_plddt"] = float(np.mean(scores.get("plddt", [0])))
            result["ptm"] = scores.get("ptm", 0.0)
            if "pae" in scores:
                pae_path = os.path.join(struct_dir, f"{name}_pae.json")
                with open(pae_path, "w") as f:
                    json.dump({"pae": scores["pae"]}, f)

        return result


def main():
    parser = argparse.ArgumentParser(description="Tier 4b — AlphaFold2 via ColabFold")
    parser.add_argument("--candidates", required=True,
                        help="Input FASTA (amino acid sequences)")
    parser.add_argument("--wt-fasta", required=True,
                        help="WT protein FASTA for MSA generation")
    parser.add_argument("--outdir", default="results/score/af2")
    parser.add_argument("--model-type", default="alphafold2_ptm",
                        choices=["alphafold2_ptm", "alphafold2"])
    parser.add_argument("--num-recycles", type=int, default=3)
    parser.add_argument("--use-env", action="store_true", default=True,
                        help="Include environmental sequences in MSA")
    parser.add_argument("--no-env", dest="use_env", action="store_false")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load WT for MSA
    wt_records = list(parse_fasta(args.wt_fasta))
    if not wt_records:
        print("ERROR: empty WT FASTA", file=sys.stderr)
        return 1
    wt_name, wt_seq = wt_records[0]
    print(f"WT: {wt_name} ({len(wt_seq)} aa)")

    # Load candidates
    candidates = list(parse_fasta(args.candidates))
    print(f"Candidates: {len(candidates)}")
    print()

    # Fetch MSA once using WT
    a3m_text = fetch_msa(wt_seq, args.outdir, use_env=args.use_env)
    print()

    # Predict each candidate
    rows = []
    t_start = time.time()

    for idx, (name, seq) in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] {name} ({len(seq)} aa)...", flush=True)
        t0 = time.time()

        try:
            result = predict_structure(
                name, seq, a3m_text, args.outdir,
                model_type=args.model_type,
                num_recycles=args.num_recycles,
            )
            elapsed = time.time() - t0
            result["time_s"] = round(elapsed, 1)
            print(f"  pLDDT={result.get('mean_plddt', 0):.2f}  "
                  f"pTM={result.get('ptm', 0):.3f}  ({elapsed:.0f}s)", flush=True)
        except Exception as e:
            elapsed = time.time() - t0
            result = {
                "name": name,
                "length_aa": len(seq),
                "mean_plddt": 0.0,
                "ptm": 0.0,
                "error": str(e),
                "time_s": round(elapsed, 1),
            }
            print(f"  ERROR: {e} ({elapsed:.0f}s)", flush=True)

        rows.append(result)

    total_time = time.time() - t_start

    # Write scores TSV
    tsv_path = os.path.join(args.outdir, "af2_scores.tsv")
    fieldnames = ["name", "length_aa", "mean_plddt", "ptm", "time_s"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    plddts = [r["mean_plddt"] for r in rows if r.get("mean_plddt", 0) > 0]
    ptms = [r["ptm"] for r in rows if r.get("ptm", 0) > 0]

    summary = {
        "n_candidates": len(candidates),
        "n_predicted": len(plddts),
        "n_failed": len(candidates) - len(plddts),
        "model_type": args.model_type,
        "num_recycles": args.num_recycles,
        "total_time_s": round(total_time, 1),
    }
    if plddts:
        summary["mean_plddt"] = round(float(np.mean(plddts)), 2)
        summary["min_plddt"] = round(float(np.min(plddts)), 2)
        summary["max_plddt"] = round(float(np.max(plddts)), 2)
    if ptms:
        summary["mean_ptm"] = round(float(np.mean(ptms)), 3)

    summary_path = os.path.join(args.outdir, "af2_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print()
    print(f"Predicted {len(plddts)}/{len(candidates)} structures in {total_time:.0f}s")
    if plddts:
        print(f"  pLDDT: {np.mean(plddts):.2f} mean, [{np.min(plddts):.2f}, {np.max(plddts):.2f}] range")
    if ptms:
        print(f"  pTM:   {np.mean(ptms):.3f} mean")
    print(f"  Output: {args.outdir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
