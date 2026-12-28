"""LoRA / QLoRA fine-tuning of Qwen2.5-Coder on the llmlang SFT mixture (Unsloth).

Loss is computed on assistant turns only. Saves the adapter and a merged
16-bit model (for GGUF conversion, so the post-training benchmark runs on the
same llama.cpp path and quantization as the baseline).

Settings target an 8 GB GPU for both model sizes: 4-bit QLoRA, micro-batch 1
with gradient accumulation, Unsloth checkpointing, 8-bit AdamW, sequence <= 2048.
Writes train_log.json (loss history, VRAM peak, time) and loss_curve.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

# Unsloth swaps the 4-bit base for int8 weights when free VRAM allows, so the same
# command could train differently on a larger GPU. Pin 4-bit for every run.
os.environ.setdefault("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")

from unsloth import FastLanguageModel  # must precede transformers/trl imports
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default=str(ROOT / "data/sft/train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data/sft/val.jsonl"))
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--eval-steps", type=int, default=20)
    ap.add_argument("--save-steps", type=int, default=0,
                    help="checkpoint every N steps; rerunning with the same --out resumes")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (timing and memory tests)")
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--extra-targets", default="",
                    help="comma-separated module names to add, for layers the Qwen2.5 list does not cover")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--gguf-lora", action="store_true", help="also save the adapter as GGUF for llama.cpp --lora")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2).replace(f"{ROOT}/", ""))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq,
        load_in_4bit=True, dtype=None,
        **({"trust_remote_code": True} if args.trust_remote_code else {}))
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj",
                        *filter(None, args.extra_targets.split(","))],
        bias="none", use_gradient_checkpointing="unsloth", random_state=args.seed)

    def render(batch):
        return {"text": [tokenizer.apply_chat_template(m, tokenize=False, enable_thinking=False) for m in batch["messages"]]}

    ds = load_dataset("json", data_files={"train": args.train, "val": args.val})
    ds = ds.map(render, batched=True, remove_columns=ds["train"].column_names)
    # Truncating a program teaches the model to stop mid-module: drop instead.
    before = len(ds["train"])
    ds = ds.filter(lambda ex: len(tokenizer(text=ex["text"]).input_ids) <= args.max_seq)
    print(f"dropped {before - len(ds['train'])} of {before} examples over {args.max_seq} tokens")

    trainer = SFTTrainer(
        model=model, processing_class=tokenizer,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        args=SFTConfig(
            output_dir=str(out / "checkpoints"), dataset_text_field="text",
            max_length=args.max_seq, packing=False,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs, max_steps=args.max_steps or -1,
            learning_rate=args.lr,
            lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.01,
            optim="adamw_8bit", bf16=True, logging_steps=5,
            eval_strategy="steps", eval_steps=args.eval_steps, eval_on_start=True,
            save_strategy="steps" if args.save_steps else "no", save_steps=args.save_steps or 500, save_total_limit=2,
            seed=args.seed, report_to="none"))
    # Hybrid-reasoning templates prefill an empty think block. It is part of the
    # prompt at inference, so keep it out of the loss.
    response = "<|im_start|>assistant\n"
    if response + "<think></think>" in ds["train"][0]["text"]:
        response += "<think></think>"
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part=response)
    row = trainer.train_dataset[0]
    if "labels" in row:
        kept = [t for t, l in zip(row["input_ids"], row["labels"]) if l != -100]
        print("LOSS TEXT:", repr(getattr(tokenizer, "tokenizer", tokenizer).decode(kept))[:300])
    model.print_trainable_parameters()
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    print("TRAINED LAYER TYPES:", sorted({n.split(".lora_")[0].split(".layers.")[-1].split(".", 1)[-1] for n in names}))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    resume = bool(args.save_steps) and any((out / "checkpoints").glob("checkpoint-*"))
    stats = trainer.train(resume_from_checkpoint=resume)
    final_eval = trainer.evaluate()
    gib = 1024 ** 3
    vram = {"device": torch.cuda.get_device_name(0), "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 3),
            "device_total_gib": round(torch.cuda.get_device_properties(0).total_memory / gib, 3)}
    history = trainer.state.log_history
    log = {"train": stats.metrics, "eval": final_eval, "vram": vram,
           "wall_seconds": round(time.time() - t0), "examples": len(ds["train"]), "history": history}
    with open(out / "loss_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "epoch", "train_loss", "val_loss"])
        for h in history:
            if "loss" in h or "eval_loss" in h:
                w.writerow([h["step"], round(h["epoch"], 3), h.get("loss", ""), h.get("eval_loss", "")])
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({"train_loss": stats.metrics.get("train_loss"),
                      "eval_loss": final_eval.get("eval_loss"), "vram": vram}, indent=2))

    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    if args.gguf_lora:
        model.save_pretrained_gguf(str(out / "gguf"), tokenizer, save_method="lora", quantization_method="q8_0")
    if not args.no_merge:
        model.save_pretrained_merged(str(out / "merged"), tokenizer, save_method="merged_16bit")


if __name__ == "__main__":
    main()
