#!/usr/bin/env python3
"""Generate gp22 tail spike variants using a fine-tuned DNA language model.

Two generation modes:

  profile (default):
    Single forward pass on WT sequence with upstream genomic context.
    At each gp22 position, sample from the model's predicted distribution
    with probability `mutation_rate`; otherwise keep WT. Fast (~2s per
    candidate). Best for producing many viable variants.

  autoregressive:
    Provide upstream context as prompt, generate the full gp22 region
    token-by-token. More coherent but much slower. Use for small batches
    or when maximum model creativity is desired.

Usage:
    python -I scripts/generate/generate_variants.py \\
        --genome data/reference/BPs.fasta \\
        --config config/project.yaml \\
        --model evo2-7b-native \\
        --adapter results/finetune/evo2_stage2/final_adapter \\
        --n-candidates 500 \\
        --mode profile \\
        --outdir results/generate/evo2_stage2
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def read_fasta_single(path):
    """Read a single-record FASTA and return (header, sequence)."""
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    break
                header = line[1:]
                chunks = []
            else:
                chunks.append(line.upper())
    return header, "".join(chunks)


def load_model(model_name, adapter=None, device="cuda"):
    """Load Evo 2 via native package, optionally with a LoRA adapter."""
    import torch as _torch

    _real_torch_load = _torch.load
    def _compat_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _real_torch_load(*args, **kwargs)
    _torch.load = _compat_torch_load

    from evo2 import Evo2
    base_name = "evo2_7b_base" if "7b" in model_name else "evo2_1b_base"
    wrapper = Evo2(base_name)
    model = wrapper.model
    tokenizer = wrapper.tokenizer

    for _, param in model.named_parameters():
        param.data = param.data.clone()
    for _, buf in model.named_buffers():
        buf.data = buf.data.clone()

    if adapter:
        if hasattr(model, "config"):
            model.config = dict(model.config) if isinstance(model.config, dict) else {}
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


def profile_generate(model, tokenizer, prompt_seq, wt_gp22, n_candidates,
                     temperature, mutation_rate, top_k, device, seed):
    """Generate variants by sampling from per-position distributions."""
    rng = np.random.default_rng(seed)
    full_seq = prompt_seq + wt_gp22
    ids = tokenizer.tokenize(full_seq)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    prompt_len = len(prompt_seq)
    gp22_len = len(wt_gp22)

    print(f"Forward pass on WT ({len(full_seq)} bp)...", flush=True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = model(input_ids)

    # logits[:, i, :] predicts token at position i+1
    # For gp22 positions prompt_len .. prompt_len+gp22_len-1,
    # the prediction comes from logits[:, prompt_len-1 .. prompt_len+gp22_len-2, :]
    gp22_logits = logits[0, prompt_len - 1 : prompt_len + gp22_len - 1, :]
    gp22_logits = gp22_logits.float()

    if temperature != 1.0:
        gp22_logits = gp22_logits / temperature

    probs = F.softmax(gp22_logits, dim=-1).cpu().numpy()

    if top_k > 0:
        for i in range(probs.shape[0]):
            idx_sorted = np.argsort(probs[i])[::-1]
            probs[i, idx_sorted[top_k:]] = 0.0
            probs[i] /= probs[i].sum()

    wt_ids = tokenizer.tokenize(wt_gp22)
    nuc_map = {v: k for k, v in tokenizer.char_to_id.items()} if hasattr(tokenizer, "char_to_id") else None
    if nuc_map is None:
        nuc_map = {}
        for ch in "ACGT":
            tok = tokenizer.tokenize(ch)
            if len(tok) == 1:
                nuc_map[tok[0]] = ch

    candidates = []
    for ci in range(n_candidates):
        seq_ids = list(wt_ids)
        n_mut = 0
        for pos in range(gp22_len):
            if rng.random() < mutation_rate:
                sampled = rng.choice(len(probs[pos]), p=probs[pos])
                if sampled != wt_ids[pos]:
                    seq_ids[pos] = sampled
                    n_mut += 1

        seq = "".join(nuc_map.get(tid, "N") for tid in seq_ids)
        temp_tag = f"t{temperature:.1f}".replace(".", "")
        candidates.append((f"gen_{temp_tag}_{ci:05d}_mut{n_mut}", seq, n_mut))

        if (ci + 1) % 100 == 0:
            print(f"  generated {ci + 1}/{n_candidates}", flush=True)

    return candidates


def autoregressive_generate(model, tokenizer, prompt_seq, gp22_len, n_candidates,
                            temperature, top_k, top_p, device, seed):
    """Generate variants by full autoregressive sampling."""
    rng_torch = torch.Generator(device="cpu").manual_seed(seed)

    nuc_map = {}
    for ch in "ACGT":
        tok = tokenizer.tokenize(ch)
        if len(tok) == 1:
            nuc_map[tok[0]] = ch

    prompt_ids = tokenizer.tokenize(prompt_seq)
    candidates = []

    for ci in range(n_candidates):
        t0 = time.time()
        generated_ids = []
        current_ids = list(prompt_ids)

        for pos in range(gp22_len):
            input_tensor = torch.tensor([current_ids], dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(input_tensor)

            next_logits = logits[0, -1, :].float()
            if temperature != 1.0:
                next_logits = next_logits / temperature

            probs = F.softmax(next_logits, dim=-1)

            if top_k > 0:
                topk_vals, topk_idx = torch.topk(probs, top_k)
                mask = torch.zeros_like(probs)
                mask.scatter_(0, topk_idx, topk_vals)
                probs = mask / mask.sum()

            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumsum = torch.cumsum(sorted_probs, dim=0)
                cutoff = (cumsum > top_p).nonzero(as_tuple=True)[0]
                if len(cutoff) > 0:
                    probs[sorted_idx[cutoff[0] + 1:]] = 0.0
                    probs = probs / probs.sum()

            sampled = torch.multinomial(probs, 1, generator=rng_torch).item()
            generated_ids.append(sampled)
            current_ids.append(sampled)

            # Trim to context window
            max_ctx = 4096
            if len(current_ids) > max_ctx:
                current_ids = current_ids[-max_ctx:]

        seq = "".join(nuc_map.get(tid, "N") for tid in generated_ids)
        elapsed = time.time() - t0
        temp_tag = f"t{temperature:.1f}".replace(".", "")
        candidates.append((f"gen_{temp_tag}_{ci:05d}_ar", seq, -1))
        print(f"  candidate {ci + 1}/{n_candidates} ({elapsed:.0f}s)", flush=True)

    return candidates


def main():
    parser = argparse.ArgumentParser(description="Generate gp22 variants")
    parser.add_argument("--genome", required=True, help="BPs genome FASTA")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--model", default="evo2-7b-native")
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory")
    parser.add_argument("--n-candidates", type=int, default=500)
    parser.add_argument("--mode", choices=["profile", "autoregressive"], default="profile")
    parser.add_argument("--temperature", type=float, nargs="+", default=[1.0],
                        help="One or more temperatures to sweep (profile reuses logits across temps)")
    parser.add_argument("--mutation-rate", type=float, nargs="+", default=[0.05],
                        help="Profile mode: one or more mutation rates to sweep")
    parser.add_argument("--top-k", type=int, default=4,
                        help="Top-k sampling (0=disabled). DNA has 4 bases so 4 is effectively no filtering.")
    parser.add_argument("--top-p", type=float, default=0.95,
                        help="AR mode: nucleus sampling threshold")
    parser.add_argument("--outdir", default="results/generate")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    gp22_start = cfg["template"]["gp22_start"]  # 1-based
    gp22_end = cfg["template"]["gp22_end"]       # 1-based inclusive
    gp22_len = gp22_end - gp22_start + 1

    _, genome = read_fasta_single(args.genome)
    wt_gp22 = genome[gp22_start - 1 : gp22_end]
    assert len(wt_gp22) == gp22_len, f"gp22 length mismatch: {len(wt_gp22)} vs {gp22_len}"

    max_ctx = 4096
    upstream_len = max_ctx - gp22_len
    prompt_start = max(0, gp22_start - 1 - upstream_len)
    prompt_seq = genome[prompt_start : gp22_start - 1]

    temperatures = args.temperature
    mutation_rates = args.mutation_rate
    n_combos = len(temperatures) * len(mutation_rates)

    print("=" * 60)
    print("GP22 VARIANT GENERATION")
    print("=" * 60)
    print(f"Model:        {args.model}")
    print(f"Adapter:      {args.adapter or '(none)'}")
    print(f"Mode:         {args.mode}")
    print(f"Candidates:   {args.n_candidates} per combo × {n_combos} combos = {args.n_candidates * n_combos}")
    print(f"Temperatures: {temperatures}")
    if args.mode == "profile":
        print(f"Mut rates:    {mutation_rates}")
    print(f"gp22:         {gp22_start}..{gp22_end} ({gp22_len} bp)")
    print(f"Prompt:       {len(prompt_seq)} bp upstream context")
    print()

    print("Loading model...", flush=True)
    model, tokenizer = load_model(args.model, args.adapter, args.device)
    print("Model loaded.", flush=True)

    os.makedirs(args.outdir, exist_ok=True)
    all_fasta_paths = []
    grand_total = 0
    t_start = time.time()

    for temp in temperatures:
        for mrate in mutation_rates:
            rate_tag = f"{mrate:.3f}".replace(".", "")
            sub_dir = os.path.join(args.outdir, f"r{rate_tag}_t{temp:.1f}".replace(".", ""))
            os.makedirs(sub_dir, exist_ok=True)

            print(f"\n{'='*50}")
            print(f"  temperature={temp}  mutation_rate={mrate}")
            print(f"  outdir: {sub_dir}")
            print(f"{'='*50}")

            if args.mode == "profile":
                candidates = profile_generate(
                    model, tokenizer, prompt_seq, wt_gp22, args.n_candidates,
                    temp, mrate, args.top_k, args.device, args.seed,
                )
            else:
                candidates = autoregressive_generate(
                    model, tokenizer, prompt_seq, gp22_len, args.n_candidates,
                    temp, args.top_k, args.top_p, args.device, args.seed,
                )

            fasta_path = os.path.join(sub_dir, "candidates.fasta")
            with open(fasta_path, "w") as fh:
                for name, seq, _ in candidates:
                    fh.write(f">{name}\n{seq}\n")
            all_fasta_paths.append(fasta_path)

            wt_path = os.path.join(sub_dir, "candidates_with_wt.fasta")
            with open(wt_path, "w") as fh:
                fh.write(f">BPs_gp22_WT\n{wt_gp22}\n")
                for name, seq, _ in candidates:
                    fh.write(f">{name}\n{seq}\n")

            mutation_counts = [m for _, _, m in candidates if m >= 0]
            stats = {
                "mode": args.mode,
                "model": args.model,
                "adapter": args.adapter,
                "n_candidates": len(candidates),
                "temperature": temp,
                "mutation_rate": mrate,
                "seed": args.seed,
                "gp22_length_bp": gp22_len,
                "prompt_length_bp": len(prompt_seq),
            }
            if mutation_counts:
                stats["mean_mutations_per_candidate"] = sum(mutation_counts) / len(mutation_counts)
                stats["min_mutations"] = min(mutation_counts)
                stats["max_mutations"] = max(mutation_counts)
                stats["zero_mutation_count"] = mutation_counts.count(0)

            with open(os.path.join(sub_dir, "generation_stats.json"), "w") as fh:
                json.dump(stats, fh, indent=2)

            grand_total += len(candidates)
            if mutation_counts:
                print(f"  → {len(candidates)} candidates, mean {stats['mean_mutations_per_candidate']:.1f} mutations "
                      f"(range {stats['min_mutations']}-{stats['max_mutations']})")

    elapsed = time.time() - t_start

    merged_path = os.path.join(args.outdir, "all_candidates.fasta")
    with open(merged_path, "w") as out:
        for fp in all_fasta_paths:
            with open(fp) as inp:
                out.write(inp.read())

    print(f"\n{'='*60}")
    print(f"TOTAL: {grand_total} candidates in {elapsed:.1f}s")
    print(f"Merged: {merged_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
