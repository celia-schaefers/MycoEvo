#!/usr/bin/env python3
"""Tier 3: model log-likelihood scoring of candidate DNA sequences.

Scores each tier-2-passing candidate by computing the per-token log-
likelihood under a DNA language model.  The threshold is set empirically
from the control arm (WT must score high, random mutants must score low),
not a priori — so the first run produces scores only, and the percentile
cutoff is applied after the control arm establishes separation.

Model priority (see PROJECT.md §3):
  1. Evo 2 7B — the target model; needs gulf A40 + bf16
  2. Evo 2 1B — lighter; same hardware
  3. HyenaDNA — fallback; fits comfortably on V100/P100
  4. Nucleotide Transformer 500M — another fallback

This script provides the scaffolding: load model, score sequences, record
timing.  The model-specific loading logic is behind --model-name, with each
model's forward pass wrapped to return per-token log-likelihoods.

Outputs (all in --output-dir):
  tier3_likelihood_results.parquet   per-candidate log-likelihoods
  tier3_likelihood_timing.json       wall-clock timing + GPU metadata

Usage (from repo root, inside mycoevo-dl env, on a GPU node):
    python scripts/score/likelihood.py \\
        --input results/filter/tier2_passing.fasta \\
        --model-name evo2-1b
    python scripts/score/likelihood.py \\
        --input results/filter/tier2_passing.fasta \\
        --model-name hyenadna --context-length 1600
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

SUPPORTED_MODELS = {
    "evo2-7b":  "Evo 2 7B — target model, needs A40+ bf16",
    "evo2-1b":  "Evo 2 1B — lighter, same hardware",
    "hyenadna": "HyenaDNA — long-context, fits V100",
    "nt-500m":  "Nucleotide Transformer 500M v2",
}

log = logging.getLogger("likelihood")


# ---------------------------------------------------------------------------
# Model loading — each returns a callable(sequence_str) -> float (mean loglik)
# ---------------------------------------------------------------------------

def load_scorer(model_name: str, precision: str, context_length: int | None):
    """Return (score_fn, metadata_dict)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warning("no GPU — scoring will be very slow")

    if model_name.startswith("evo2"):
        return _load_evo2(model_name, precision, device)
    elif model_name == "hyenadna":
        return _load_hyenadna(precision, context_length or 1600, device)
    elif model_name == "nt-500m":
        return _load_nt(precision, device)
    else:
        raise ValueError(f"unknown model: {model_name}. Supported: {list(SUPPORTED_MODELS)}")


def _load_evo2(model_name: str, precision: str, device: str):
    """Load Evo 2 (1B or 7B) via the evo2 package or HuggingFace."""
    size = "7b" if "7b" in model_name else "1b"
    hub_id = f"togethercomputer/evo-2-{size}"

    log.info("loading %s from %s (precision=%s)", model_name, hub_id, precision)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(f"transformers not installed: {exc}") from exc

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(hub_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hub_id, torch_dtype=dtype, trust_remote_code=True,
    ).to(device).eval()

    def score_fn(seq: str) -> dict:
        inputs = tokenizer(seq, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        loglik = -outputs.loss.item() * inputs["input_ids"].shape[1]
        mean_loglik = -outputs.loss.item()
        return {"total_loglik": round(loglik, 4), "mean_loglik": round(mean_loglik, 6)}

    meta = {"model": hub_id, "precision": precision, "device": device}
    return score_fn, meta


def _load_hyenadna(precision: str, context_length: int, device: str):
    """Load HyenaDNA — long-context genomics model that fits V100."""
    hub_id = f"LongSafari/hyenadna-small-32k-seqlen-hf"

    log.info("loading HyenaDNA from %s (precision=%s, ctx=%d)", hub_id, precision, context_length)

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(f"transformers not installed: {exc}") from exc

    dtype = torch.float16 if precision == "fp16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(hub_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        hub_id, torch_dtype=dtype, trust_remote_code=True,
    ).to(device).eval()

    def score_fn(seq: str) -> dict:
        # HyenaDNA tokenizes single nucleotides
        seq_trunc = seq[:context_length]
        inputs = tokenizer(seq_trunc, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        n_tokens = inputs["input_ids"].shape[1]
        loglik = -outputs.loss.item() * n_tokens
        mean_loglik = -outputs.loss.item()
        return {
            "total_loglik": round(loglik, 4),
            "mean_loglik": round(mean_loglik, 6),
            "n_tokens": n_tokens,
            "truncated": len(seq) > context_length,
        }

    meta = {"model": hub_id, "precision": precision, "context_length": context_length, "device": device}
    return score_fn, meta


def _load_nt(precision: str, device: str):
    """Load Nucleotide Transformer 500M v2."""
    hub_id = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"

    log.info("loading Nucleotide Transformer from %s (precision=%s)", hub_id, precision)

    try:
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(f"transformers not installed: {exc}") from exc

    dtype = torch.float16 if precision == "fp16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(hub_id, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(
        hub_id, torch_dtype=dtype, trust_remote_code=True,
    ).to(device).eval()

    def score_fn(seq: str) -> dict:
        inputs = tokenizer(seq, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # Pseudo-likelihood: for each position, get the log-prob of the true token
        logits = outputs.logits[0]  # (L, vocab)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        token_ids = inputs["input_ids"][0]
        per_token = log_probs[range(len(token_ids)), token_ids].cpu().numpy()
        return {
            "total_loglik": round(float(per_token.sum()), 4),
            "mean_loglik": round(float(per_token.mean()), 6),
            "n_tokens": len(token_ids),
        }

    meta = {"model": hub_id, "precision": precision, "device": device}
    return score_fn, meta


# ---------------------------------------------------------------------------
# Scoring loop
# ---------------------------------------------------------------------------

def score_candidates(records: list, score_fn, model_name: str) -> tuple[pd.DataFrame, dict]:
    """Score each candidate, recording per-candidate timing."""
    rows = []
    times = []

    for i, rec in enumerate(records):
        seq = str(rec.seq).upper()
        log.info("[%d/%d] scoring %s (%d nt)", i + 1, len(records), rec.id, len(seq))

        t0 = time.perf_counter()
        try:
            scores = score_fn(seq)
            wall_s = time.perf_counter() - t0
            row = {"seq_id": rec.id, "seq_len": len(seq), **scores, "wall_s": round(wall_s, 3)}
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            log.error("failed to score %s: %s", rec.id, exc)
            row = {"seq_id": rec.id, "seq_len": len(seq), "total_loglik": float("nan"),
                   "mean_loglik": float("nan"), "wall_s": round(wall_s, 3), "error": str(exc)}
        rows.append(row)
        times.append(wall_s)

    df = pd.DataFrame(rows)
    timing = {
        "n_candidates": len(records),
        "total_score_s": round(sum(times), 2),
        "mean_per_candidate_s": round(np.mean(times), 3) if times else 0,
        "model": model_name,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    return df, timing


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_outputs(
    df: pd.DataFrame,
    timing: dict,
    model_meta: dict,
    out_dir: Path,
    label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_" if label else ""

    parquet_path = out_dir / f"{prefix}tier3_likelihood_results.parquet"
    df.to_parquet(parquet_path, index=False)
    log.info("wrote %s (%d rows)", parquet_path, len(df))

    timing_path = out_dir / f"{prefix}tier3_likelihood_timing.json"
    with open(timing_path, "w") as fh:
        json.dump({**timing, **model_meta}, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    models = "\n".join(f"  {k:<12} {v}" for k, v in SUPPORTED_MODELS.items())
    p = argparse.ArgumentParser(
        description=__doc__ + f"\n\nSupported models:\n{models}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", required=True, type=Path, help="candidate DNA FASTA (tier2_passing.fasta)")
    p.add_argument("--model-name", required=True, choices=list(SUPPORTED_MODELS), help="which model to load")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "score")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--label", default="")
    p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="bf16")
    p.add_argument("--context-length", type=int, default=None, help="max tokens (HyenaDNA only)")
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

    records = list(SeqIO.parse(args.input, "fasta"))
    log.info("loaded %d candidates from %s", len(records), args.input)
    if not records:
        log.warning("no candidates — writing empty output")
        write_outputs(pd.DataFrame(), {}, {}, args.output_dir, args.label)
        return 0

    score_fn, model_meta = load_scorer(args.model_name, args.precision, args.context_length)
    df, timing = score_candidates(records, score_fn, args.model_name)
    write_outputs(df, timing, model_meta, args.output_dir, args.label)

    print()
    print("=" * 60)
    print(f"TIER 3 — Log-likelihood ({args.model_name})")
    print("=" * 60)
    print(f"  candidates      {len(df):>6}")
    if "mean_loglik" in df.columns:
        valid = df["mean_loglik"].dropna()
        if len(valid):
            print(f"  mean loglik     {valid.mean():.4f}  (range {valid.min():.4f} – {valid.max():.4f})")
    print(f"  total time      {timing['total_score_s']:.1f} s")
    print(f"  per candidate   {timing['mean_per_candidate_s']:.3f} s")
    print("=" * 60)
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
