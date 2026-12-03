#!/usr/bin/env python3
"""Two-stage LoRA fine-tuning of HyenaDNA on mycobacteriophage genomes.

Stage 1: Continued pretraining on the full dereplicated mycobacteriophage
          corpus (minus the BPs holdout component). Teaches phage-specific
          codon usage, GC bias, and gene architecture.

Stage 2: Narrow adaptation on cluster G representatives only, starting
          from the stage 1 adapter. Sharpens tail spike region patterns
          with a lower learning rate to avoid forgetting stage 1.

Uses PEFT/LoRA for parameter-efficient training with a causal language
modeling objective (next-token prediction over nucleotide sequences).

Usage:
    # Stage 1 — full corpus
    python -I scripts/finetune/hyenadna_lora.py --stage 1 \
        --derep-fasta data/interim/myco.derep.fasta \
        --derep-tsv data/interim/myco.derep.tsv \
        --output-dir results/finetune/hyenadna_stage1

    # Stage 2 — cluster G only, starting from stage 1
    python -I scripts/finetune/hyenadna_lora.py --stage 2 \
        --derep-fasta data/interim/clusterG.derep.fasta \
        --derep-tsv data/interim/clusterG.derep.tsv \
        --stage1-adapter results/finetune/hyenadna_stage1/final_adapter \
        --output-dir results/finetune/hyenadna_stage2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "LongSafari/hyenadna-medium-450k-seqlen-hf"
MAX_SEQ_LEN = 450_000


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


def load_sequences(derep_fasta, derep_tsv):
    """Load dereplicated genomes, excluding holdout component."""
    meta = pd.read_csv(derep_tsv, sep="\t")
    holdout = set()
    if "is_holdout" in meta.columns:
        holdout = set(meta.loc[meta["is_holdout"] == True, "phage_name"])

    sequences, names = [], []
    skipped = 0
    for name, seq in parse_fasta(derep_fasta):
        if name in holdout:
            skipped += 1
            continue
        seq = "".join(c for c in seq if c in "ACGT")
        if len(seq) < 500:
            continue
        if len(seq) > MAX_SEQ_LEN:
            for i in range(0, len(seq), MAX_SEQ_LEN):
                chunk = seq[i:i + MAX_SEQ_LEN]
                if len(chunk) >= 500:
                    sequences.append(chunk)
                    names.append(f"{name}_chunk{i}")
        else:
            sequences.append(seq)
            names.append(name)

    print(f"Loaded {len(sequences)} sequences ({skipped} holdout excluded)")
    total_bp = sum(len(s) for s in sequences)
    print(f"Total: {total_bp:,} bp ({total_bp / 1e6:.1f}M tokens)")
    lens = [len(s) for s in sequences]
    print(f"Lengths: min={min(lens):,} median={sorted(lens)[len(lens)//2]:,} max={max(lens):,}")
    return sequences, names


def make_datasets(sequences, tokenizer, val_fraction=0.05, seed=42):
    """Tokenize and split into train/val."""
    rng = torch.Generator().manual_seed(seed)
    n_val = max(1, int(len(sequences) * val_fraction))
    perm = torch.randperm(len(sequences), generator=rng).tolist()
    val_idx = set(perm[:n_val])

    train_seqs = [s for i, s in enumerate(sequences) if i not in val_idx]
    val_seqs = [s for i, s in enumerate(sequences) if i in val_idx]

    def tokenize_list(seqs):
        records = []
        for seq in seqs:
            tok = tokenizer(seq, truncation=True, max_length=MAX_SEQ_LEN)
            records.append({"input_ids": tok["input_ids"]})
        return Dataset.from_list(records)

    print(f"Tokenizing {len(train_seqs)} train + {len(val_seqs)} val sequences...")
    return tokenize_list(train_seqs), tokenize_list(val_seqs)


def find_linear_modules(model):
    """Find all unique Linear layer names for LoRA targeting."""
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            short = name.split(".")[-1]
            if not short.isdigit():
                names.add(short)
    names.discard("lm_head")
    return sorted(names)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--stage", type=int, required=True, choices=[1, 2])
    parser.add_argument("--derep-fasta", type=Path, required=True)
    parser.add_argument("--derep-tsv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage1-adapter", type=Path, default=None,
                        help="Stage 1 adapter path (required for stage 2)")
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
    print(f"HYENADNA LoRA FINE-TUNING — STAGE {args.stage}")
    print("=" * 60)
    print(f"Model:     {MODEL_ID}")
    print(f"LoRA:      rank={args.lora_rank}, alpha={args.lora_alpha}")
    print(f"Training:  lr={args.lr}, epochs={args.epochs}")
    print(f"Batch:     {args.batch_size} × {args.grad_accum} grad accum")
    print(f"Data:      {args.derep_fasta}")
    print(f"Output:    {args.output_dir}")
    if args.stage == 2:
        print(f"Stage 1:   {args.stage1_adapter}")
    print()

    # Load data
    sequences, names = load_sequences(args.derep_fasta, args.derep_tsv)
    if not sequences:
        print("ERROR: no training sequences after filtering", file=sys.stderr)
        return 1

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds = make_datasets(sequences, tokenizer, seed=args.seed)
    print(f"Train: {len(train_ds)} sequences, Val: {len(val_ds)} sequences")
    print()

    # Model
    print("Loading base model...")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, trust_remote_code=True,
    )

    # Patch forward to accept **kwargs (PEFT passes attention_mask=None internally)
    _orig_forward = type(model).forward
    def _flexible_forward(self, input_ids=None, **kwargs):
        return _orig_forward(self, input_ids=input_ids)
    type(model).forward = _flexible_forward

    if args.stage == 2:
        print(f"Loading stage 1 adapter and merging...")
        model = PeftModel.from_pretrained(model, str(args.stage1_adapter))
        model = model.merge_and_unload()
        print("Stage 1 adapter merged into base weights.")

    # LoRA
    target_modules = find_linear_modules(model)
    print(f"LoRA target modules: {target_modules}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()
    print()

    # Enable gradient checkpointing if supported
    use_gc = True
    try:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing: enabled")
    except Exception:
        use_gc = False
        print("Gradient checkpointing: not supported, proceeding without")

    # Training args
    os.makedirs(args.output_dir, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        dataloader_num_workers=2,
        seed=args.seed,
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False,
    )

    class _Trainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False):
            input_ids = inputs["input_ids"]
            outputs = model(input_ids=input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
            return (loss, outputs) if return_outputs else loss

    trainer = _Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
    )

    # Train
    t0 = time.time()
    print("Starting training...")
    result = trainer.train()
    elapsed = time.time() - t0

    # Save final adapter
    adapter_path = args.output_dir / "final_adapter"
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    # Evaluate
    eval_result = trainer.evaluate()

    # Summary
    stats = {
        "stage": args.stage,
        "model": MODEL_ID,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "total_tokens": sum(len(s) for s in sequences),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "final_train_loss": result.training_loss,
        "final_eval_loss": eval_result.get("eval_loss"),
        "wall_time_s": elapsed,
        "dtype": str(dtype),
    }
    stats_path = args.output_dir / "training_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("=" * 60)
    print(f"STAGE {args.stage} COMPLETE")
    print("=" * 60)
    print(f"  Train loss:  {result.training_loss:.4f}")
    print(f"  Eval loss:   {eval_result.get('eval_loss', 'N/A'):.4f}")
    print(f"  Wall time:   {elapsed / 3600:.1f} hours")
    print(f"  Adapter:     {adapter_path}")
    print(f"  Stats:       {stats_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
