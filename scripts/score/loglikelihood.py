#!/usr/bin/env python3
"""Tier 3 — log-likelihood scoring of candidate sequences.

Feeds each candidate through a DNA language model and records the mean
per-token log-likelihood. This is the primary viability signal: sequences
that look unlikely under the model are unlikely to function.

Supports multiple backends (config `compute.fallback_models`):
  - evo2: Evo 2 (1B or 7B), bf16 on Ampere+
  - hyenadna: HyenaDNA (small, long-context)
  - nt: Nucleotide Transformer 500M

Usage:
    python -I scripts/score/loglikelihood.py \
        --candidates results/filter/tier2_annotation/tier2_pass.fasta \
        --model evo2-1b \
        --config config/project.yaml \
        --outdir results/score/loglikelihood
"""

import argparse
import csv
import json
import os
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


class LikelihoodScorer:
    """Base class for model-specific scoring backends."""

    def __init__(self, model_name, device="cuda", precision="bf16", adapter=None):
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.adapter = adapter
        self.model = None
        self.tokenizer = None

    def load(self):
        raise NotImplementedError

    def score(self, sequence):
        """Return mean per-token log-likelihood for a nucleotide sequence."""
        raise NotImplementedError


class Evo2Scorer(LikelihoodScorer):
    """Score using Evo 2 (1B or 7B)."""

    MODEL_IDS = {
        "evo2-1b": "evo-design/evo2-1b",
        "evo2-7b": "evo-design/evo2-7b",
    }

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = self.MODEL_IDS.get(self.model_name, self.model_name)
        dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device).eval()

    def score(self, sequence):
        import torch

        tokens = self.tokenizer(sequence, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**tokens, labels=tokens["input_ids"])
        return -outputs.loss.item()


class HyenaDNAScorer(LikelihoodScorer):
    """Score using HyenaDNA, optionally with a LoRA adapter."""

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = "LongSafari/hyenadna-medium-450k-seqlen-hf"
        DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        dtype = DTYPES.get(self.precision, torch.bfloat16)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        )

        if self.adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter)
            self.model = self.model.merge_and_unload()

        self.model = self.model.to(self.device).eval()

    def score(self, sequence):
        import torch

        tokens = self.tokenizer(sequence, return_tensors="pt").to(self.device)
        input_ids = tokens["input_ids"]
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return -loss.item()


class NTScorer(LikelihoodScorer):
    """Score using Nucleotide Transformer."""

    def load(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        model_id = "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species"
        dtype = torch.float16

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device).eval()

    def score(self, sequence):
        """Pseudo-likelihood via masked scoring (MLM models)."""
        import torch

        tokens = self.tokenizer(sequence, return_tensors="pt").to(self.device)
        input_ids = tokens["input_ids"]
        seq_len = input_ids.shape[1]
        mask_id = self.tokenizer.mask_token_id

        total_ll = 0.0
        n_tokens = 0
        stride = max(1, seq_len // 50)

        for i in range(1, seq_len - 1, stride):
            masked = input_ids.clone()
            masked[0, i] = mask_id

            with torch.no_grad():
                logits = self.model(masked).logits

            log_probs = torch.nn.functional.log_softmax(logits[0, i], dim=-1)
            total_ll += log_probs[input_ids[0, i]].item()
            n_tokens += 1

        return total_ll / n_tokens if n_tokens else 0.0


class Evo2NativeScorer(LikelihoodScorer):
    """Score using native evo2 package (required for 7B + LoRA adapters)."""

    def load(self):
        import torch

        _real_torch_load = torch.load
        def _compat_torch_load(*args, **kwargs):
            kwargs["weights_only"] = False
            return _real_torch_load(*args, **kwargs)
        torch.load = _compat_torch_load

        from evo2 import Evo2
        model_name = "evo2_7b_base" if "7b" in self.model_name else "evo2_1b_base"
        wrapper = Evo2(model_name)
        self.model = wrapper.model
        self.tokenizer = wrapper.tokenizer

        for name, param in self.model.named_parameters():
            param.data = param.data.clone()
        for name, buf in self.model.named_buffers():
            buf.data = buf.data.clone()

        if self.adapter:
            if hasattr(self.model, "config"):
                self.model.config = dict(self.model.config) if isinstance(self.model.config, dict) else {}
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, self.adapter)
            self.model = self.model.merge_and_unload()

        self.model.eval()

    def score(self, sequence):
        import torch
        import torch.nn.functional as F

        ids = self.tokenizer.tokenize(sequence)
        input_ids = torch.tensor([ids], dtype=torch.long).to(self.device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = self.model(input_ids)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return -loss.item()


SCORERS = {
    "evo2-1b": Evo2Scorer,
    "evo2-7b": Evo2Scorer,
    "evo2-7b-native": Evo2NativeScorer,
    "hyenadna": HyenaDNAScorer,
    "nt": NTScorer,
}


def get_scorer(model_name, device="cuda", precision="bf16", adapter=None):
    cls = SCORERS.get(model_name)
    if cls is None:
        raise ValueError(f"Unknown model: {model_name}. Options: {list(SCORERS)}")
    return cls(model_name, device, precision, adapter=adapter)


def run_scoring(candidates_path, model_name, config, outdir,
                device="cuda", precision="bf16", batch_report=100,
                adapter=None):
    """Score all candidates and write results."""
    os.makedirs(outdir, exist_ok=True)

    scorer = get_scorer(model_name, device, precision, adapter=adapter)
    print(f"Loading {model_name}...", flush=True)
    scorer.load()
    print("Model loaded.", flush=True)

    rows = []
    records = list(parse_fasta(candidates_path))
    t_start = time.time()

    for idx, (name, seq) in enumerate(records):
        t0 = time.time()
        ll = scorer.score(seq)
        elapsed = time.time() - t0

        rows.append({
            "name": name,
            "length_bp": len(seq),
            "model": model_name,
            "mean_loglik": f"{ll:.6f}",
            "score_time_s": f"{elapsed:.2f}",
        })

        if (idx + 1) % batch_report == 0:
            rate = (idx + 1) / (time.time() - t_start)
            print(f"  scored {idx + 1}/{len(records)} ({rate:.1f} seq/s)", flush=True)

    # Write TSV
    tsv_path = os.path.join(outdir, "loglikelihood_scores.tsv")
    fieldnames = ["name", "length_bp", "model", "mean_loglik", "score_time_s"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Summary stats
    scores = [float(r["mean_loglik"]) for r in rows]
    if scores:
        import statistics
        stats = {
            "n": len(scores),
            "mean": statistics.mean(scores),
            "stdev": statistics.stdev(scores) if len(scores) > 1 else 0,
            "min": min(scores),
            "max": max(scores),
            "model": model_name,
            "total_time_s": time.time() - t_start,
        }
    else:
        stats = {"n": 0, "model": model_name}

    stats_path = os.path.join(outdir, "loglikelihood_stats.json")
    with open(stats_path, "w") as fh:
        json.dump(stats, fh, indent=2)

    return rows, stats


def main():
    parser = argparse.ArgumentParser(description="Tier-3 log-likelihood scoring")
    parser.add_argument("--candidates", required=True, help="Input FASTA (nucleotide)")
    parser.add_argument("--model", default="evo2-1b",
                        choices=sorted(SCORERS), help="Model backend")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/score/loglikelihood")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    _, stats = run_scoring(
        args.candidates, args.model, cfg, args.outdir, args.device, args.precision,
        adapter=args.adapter,
    )
    print(f"\nScored {stats['n']} candidates with {stats['model']}")
    if stats["n"]:
        print(f"  mean loglik: {stats['mean']:.4f} ± {stats['stdev']:.4f}")
        print(f"  range: [{stats['min']:.4f}, {stats['max']:.4f}]")
        print(f"  total time: {stats['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
