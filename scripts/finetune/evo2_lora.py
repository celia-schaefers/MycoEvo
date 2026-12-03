#!/usr/bin/env python3
"""Two-stage LoRA fine-tuning of Evo 2 (7B base) on mycobacteriophage genomes.

Same two-stage strategy as hyenadna_lora.py, but adapted for Evo 2:
  - Uses the evo2 package (StripedHyena architecture, not HuggingFace format)
  - 8192 bp context window → genomes are chunked
  - ~14 GB model weights in bf16
  - Custom PyTorch training loop (no HuggingFace Trainer)

Genomes are split into non-overlapping 8192 bp windows. This yields
~4700 training chunks from 606 genomes (stage 1).

Usage:
    # Stage 1 — full corpus
    python -I scripts/finetune/evo2_lora.py --stage 1 \
        --derep-fasta data/interim/myco.derep.fasta \
        --derep-tsv data/interim/myco.derep.tsv \
        --output-dir results/finetune/evo2_stage1

    # Stage 2 — cluster G only
    python -I scripts/finetune/evo2_lora.py --stage 2 \
        --derep-fasta data/interim/clusterG.derep.fasta \
        --derep-tsv data/interim/clusterG.derep.tsv \
        --stage1-adapter results/finetune/evo2_stage1/final_adapter \
        --output-dir results/finetune/evo2_stage2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

# Patch torch.load for PyTorch 2.4+ (evo2 checkpoints use pickle globals
# and vortex explicitly passes weights_only=True)
_real_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _real_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAME = "evo2_7b_base"
MAX_SEQ_LEN = 4096
CHUNK_MIN_LEN = 500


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


def load_and_chunk(derep_fasta, derep_tsv, chunk_len=MAX_SEQ_LEN):
    """Load dereplicated genomes, exclude holdout, chunk to context window."""
    meta = pd.read_csv(derep_tsv, sep="\t")
    holdout = set()
    if "is_holdout" in meta.columns:
        holdout = set(meta.loc[meta["is_holdout"] == True, "phage_name"])

    chunks, names = [], []
    n_genomes, skipped = 0, 0
    for name, seq in parse_fasta(derep_fasta):
        if name in holdout:
            skipped += 1
            continue
        seq = "".join(c for c in seq if c in "ACGT")
        if len(seq) < CHUNK_MIN_LEN:
            continue
        n_genomes += 1
        for i in range(0, len(seq), chunk_len):
            chunk = seq[i:i + chunk_len]
            if len(chunk) >= CHUNK_MIN_LEN:
                chunks.append(chunk)
                names.append(f"{name}_{i}")

    total_bp = sum(len(c) for c in chunks)
    print(f"Genomes: {n_genomes} ({skipped} holdout excluded)")
    print(f"Chunks:  {len(chunks)} (window={chunk_len} bp)")
    print(f"Total:   {total_bp:,} bp ({total_bp / 1e6:.1f}M tokens)")
    lens = [len(c) for c in chunks]
    print(f"Chunk lengths: min={min(lens):,} median={sorted(lens)[len(lens)//2]:,} max={max(lens):,}")
    return chunks, names


class SeqDataset(Dataset):
    """Tokenized DNA sequences for causal LM training."""

    def __init__(self, sequences, tokenizer, max_len=MAX_SEQ_LEN):
        self.token_ids = []
        self.lengths = []
        for seq in sequences:
            ids = tokenizer.tokenize(seq)
            if len(ids) > max_len:
                ids = ids[:max_len]
            self.token_ids.append(torch.tensor(ids, dtype=torch.long))
            self.lengths.append(len(ids))

    def __len__(self):
        return len(self.token_ids)

    def __getitem__(self, idx):
        return self.token_ids[idx], self.lengths[idx]


def collate_fn(batch):
    """Pad variable-length sequences and create loss mask."""
    seqs, lengths = zip(*batch)
    max_len = max(lengths)
    padded = torch.zeros(len(seqs), max_len, dtype=torch.long)
    mask = torch.zeros(len(seqs), max_len, dtype=torch.bool)
    for i, (seq, length) in enumerate(zip(seqs, lengths)):
        padded[i, :length] = seq
        mask[i, :length] = True
    return padded, mask


def find_linear_modules(model):
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            short = name.split(".")[-1]
            if not short.isdigit():
                names.add(short)
    names.discard("lm_head")
    names.discard("unembed")
    return sorted(names)


def evaluate(model, dataloader, device):
    """Compute mean cross-entropy loss on a dataset."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for input_ids, mask in dataloader:
            input_ids = input_ids.to(device)
            mask = mask.to(device)
            logits, _ = model(input_ids)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = mask[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="none",
            )
            loss = (loss * shift_mask.view(-1).float()).sum()
            total_loss += loss.item()
            total_tokens += shift_mask.sum().item()
    model.train()
    return total_loss / max(total_tokens, 1)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
    parser.add_argument("--derep-fasta", type=Path, required=True)
    parser.add_argument("--derep-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage1-adapter", type=Path, default=None)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage == 2 and args.stage1_adapter is None:
        parser.error("--stage1-adapter is required for stage 2")

    if args.lr is None:
        args.lr = 2e-4 if args.stage == 1 else 5e-5
    if args.epochs is None:
        args.epochs = 3 if args.stage == 1 else 5

    print("=" * 60)
    print(f"EVO 2 LoRA FINE-TUNING — STAGE {args.stage}")
    print("=" * 60)
    print(f"Model:     {args.model_name}")
    print(f"Context:   {MAX_SEQ_LEN} bp")
    print(f"LoRA:      rank={args.lora_rank}, alpha={args.lora_alpha}")
    print(f"Training:  lr={args.lr}, epochs={args.epochs}")
    print(f"Batch:     {args.batch_size} × {args.grad_accum} grad accum")
    print(f"Data:      {args.derep_fasta}")
    if args.stage == 2:
        print(f"Stage 1:   {args.stage1_adapter}")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    # Load and chunk data
    chunks, names = load_and_chunk(args.derep_fasta, args.derep_tsv)
    if not chunks:
        print("ERROR: no training data after filtering", file=sys.stderr)
        return 1

    # Load model via evo2 package
    print(f"Loading {args.model_name} via evo2 package...")
    from evo2 import Evo2
    evo2_wrapper = Evo2(args.model_name)
    model = evo2_wrapper.model
    tokenizer = evo2_wrapper.tokenizer

    # Vortex loads weights under torch.inference_mode(), leaving parameters as
    # inference tensors that can't participate in autograd. Clone them out.
    for name, param in model.named_parameters():
        param.data = param.data.clone()
    for name, buf in model.named_buffers():
        buf.data = buf.data.clone()

    print(f"Model loaded on {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Tokenize and split train/val
    rng = torch.Generator().manual_seed(args.seed)
    n_val = max(1, int(len(chunks) * 0.05))
    perm = torch.randperm(len(chunks), generator=rng).tolist()
    val_idx = set(perm[:n_val])
    train_seqs = [s for i, s in enumerate(chunks) if i not in val_idx]
    val_seqs = [s for i, s in enumerate(chunks) if i in val_idx]

    print(f"Tokenizing {len(train_seqs)} train + {len(val_seqs)} val chunks...")
    train_ds = SeqDataset(train_seqs, tokenizer)
    val_ds = SeqDataset(val_seqs, tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2, pin_memory=True,
    )

    # PEFT expects model.config to be a dict or have a callable to_dict().
    # StripedHyena's config is a dotdict(dict) where attribute access returns
    # dict.get(key) — so config.to_dict returns None instead of raising
    # AttributeError, and PEFT's hasattr check passes then crashes calling None().
    # Replace with a plain dict to avoid this.
    if hasattr(model, "config"):
        model.config = dict(model.config) if isinstance(model.config, dict) else {}

    # Stage 2: merge stage 1 adapter into base
    if args.stage == 2:
        print(f"Loading stage 1 adapter and merging...")
        model = PeftModel.from_pretrained(model, str(args.stage1_adapter))
        model = model.merge_and_unload()
        print("Stage 1 adapter merged.")

    # LoRA
    target_modules = find_linear_modules(model)
    print(f"LoRA target modules: {target_modules}")

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
    )

    # Check for a training checkpoint to resume from
    ckpt_dir = args.output_dir / "checkpoint"
    resume_state = None
    if (ckpt_dir / "adapter_config.json").exists() and (ckpt_dir / "training_state.pt").exists():
        print("Found training checkpoint, resuming...")
        model = PeftModel.from_pretrained(model, str(ckpt_dir))
        resume_state = _real_torch_load(str(ckpt_dir / "training_state.pt"), weights_only=False)
        print(f"  Resuming from epoch {resume_state['epoch']}, "
              f"global_step {resume_state['global_step']}, "
              f"best_val_loss {resume_state['best_val_loss']:.4f}")
    else:
        model = get_peft_model(model, lora_config)

    # StripedHyena is not an HF model so it lacks enable_input_require_grads;
    # hook the embedding layer directly so gradients flow through frozen base.
    def _make_inputs_require_grad(module, input, output):
        output.requires_grad_(True)
    base = model.get_base_model()
    if hasattr(base, "model") and hasattr(base.model, "embedding_layer"):
        base.model.embedding_layer.register_forward_hook(_make_inputs_require_grad)
    elif hasattr(base, "embedding_layer"):
        base.embedding_layer.register_forward_hook(_make_inputs_require_grad)

    model.print_trainable_parameters()

    # Precompute and cache Hyena filters. The filter parameters (residues,
    # log_poles) are frozen (not LoRA targets), so the filters are constant
    # during training. Caching them avoids the (D, state_size, L) float32
    # intermediate in compute_filter that causes OOM on the A40.
    base = model.get_base_model()
    n_cached = 0
    with torch.no_grad():
        for block in base.blocks:
            if hasattr(block, "filter"):
                cascade = block.filter
                if cascade.h is None and hasattr(cascade, "residues"):
                    h, _, _, _ = cascade.compute_filter(MAX_SEQ_LEN, device)
                    cascade.h = h.detach()
                    n_cached += 1
    print(f"Precomputed and cached {n_cached} Hyena filters (frozen during LoRA)")

    # Manual gradient checkpointing: monkey-patch stateless_forward so each
    # block's activations are recomputed during backward instead of stored.
    import types
    from torch.utils.checkpoint import checkpoint as _torch_ckpt

    def _checkpointed_stateless_forward(self, x, padding_mask=None):
        if type(padding_mask) == torch.Tensor:
            x = x * padding_mask[..., None]
        for block_idx, block in enumerate(self.blocks):
            x = self.cross_device_transfer(x, block_idx)
            def _run_block(x_in, _block=block, _pm=padding_mask):
                out, _ = _block(x_in, inference_params=None, padding_mask=_pm)
                return out
            x = _torch_ckpt(_run_block, x, use_reentrant=False)
        return x, None

    base.stateless_forward = types.MethodType(_checkpointed_stateless_forward, base)
    print("Gradient checkpointing: enabled (manual, per-block)")
    print()

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_loss = float("inf")
    train_losses = []
    start_epoch = 0
    global_step = 0

    if resume_state is not None:
        start_epoch = resume_state["epoch"]
        global_step = resume_state["global_step"]
        best_val_loss = resume_state["best_val_loss"]
        train_losses = resume_state.get("train_losses", [])
        if "optimizer_state_dict" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            scheduler.load_state_dict(resume_state["scheduler_state_dict"])
            print(f"Optimizer and scheduler state restored.")
        else:
            for _ in range(global_step):
                scheduler.step()
            print(f"No optimizer state — advanced scheduler to step {global_step}.")

    t0 = time.time()
    remaining = args.epochs - start_epoch
    print(f"Training for epochs {start_epoch+1}-{args.epochs} "
          f"({remaining} remaining, {total_steps} total optimizer steps)...")
    print()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss, epoch_tokens = 0.0, 0
        optimizer.zero_grad()

        for batch_idx, (input_ids, mask) in enumerate(train_loader):
            input_ids = input_ids.to(device)
            mask = mask.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(input_ids)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                shift_mask = mask[:, 1:].contiguous()
                loss_flat = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                )
                n_tokens = shift_mask.sum()
                loss = (loss_flat * shift_mask.view(-1).float()).sum() / n_tokens
                loss = loss / args.grad_accum

            loss.backward()
            epoch_loss += loss.item() * args.grad_accum * n_tokens.item()
            epoch_tokens += n_tokens.item()

            if (batch_idx + 1) % args.grad_accum == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    avg = epoch_loss / max(epoch_tokens, 1)
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"  step {global_step}/{total_steps}  loss={avg:.4f}  lr={lr_now:.2e}")

        train_loss = epoch_loss / max(epoch_tokens, 1)
        val_loss = evaluate(model, val_loader, device)
        train_losses.append(train_loss)
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1}/{args.epochs}:  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  time={elapsed/3600:.1f}h")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            adapter_path = args.output_dir / "final_adapter"
            model.save_pretrained(str(adapter_path))
            print(f"  Saved best adapter (val_loss={val_loss:.4f})")

        # Save training checkpoint for resume
        ckpt_dir = args.output_dir / "checkpoint"
        os.makedirs(ckpt_dir, exist_ok=True)
        model.save_pretrained(str(ckpt_dir))
        torch.save({
            "epoch": epoch + 1,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, str(ckpt_dir / "training_state.pt"))
        print(f"  Checkpoint saved (epoch {epoch+1})")

    elapsed = time.time() - t0

    stats = {
        "stage": args.stage,
        "model": args.model_name,
        "context_window": MAX_SEQ_LEN,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "total_tokens": sum(len(c) for c in chunks),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "final_train_loss": train_losses[-1],
        "best_val_loss": best_val_loss,
        "wall_time_s": elapsed,
    }
    with open(args.output_dir / "training_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("=" * 60)
    print(f"EVO 2 STAGE {args.stage} COMPLETE")
    print("=" * 60)
    print(f"  Train loss:  {train_losses[-1]:.4f}")
    print(f"  Best val:    {best_val_loss:.4f}")
    print(f"  Wall time:   {elapsed / 3600:.1f} hours")
    print(f"  Adapter:     {args.output_dir / 'final_adapter'}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
