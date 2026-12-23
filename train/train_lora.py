"""LoRA / QLoRA fine-tuning of Qwen2.5-Coder on the llmlang SFT mixture (Unsloth).

Loss is computed on assistant turns only. Saves the adapter and a merged
16-bit model (for GGUF conversion, so the post-training benchmark runs on the
same llama.cpp path and quantization as the baseline).

1.5B: bf16 LoRA fits easily in 8 GB.  7B: --load-4bit (QLoRA) at seq 2048.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from unsloth import FastLanguageModel  # must precede transformers/trl imports
from unsloth.chat_templates import train_on_responses_only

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
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=args.max_seq,
        load_in_4bit=args.load_4bit, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", use_gradient_checkpointing="unsloth", random_state=args.seed)

    def render(batch):
        return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

    ds = load_dataset("json", data_files={"train": args.train, "val": args.val})
    ds = ds.map(render, batched=True, remove_columns=ds["train"].column_names)

    trainer = SFTTrainer(
        model=model, processing_class=tokenizer,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        args=SFTConfig(
            output_dir=str(out / "checkpoints"), dataset_text_field="text",
            max_length=args.max_seq, packing=False,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs, learning_rate=args.lr,
            lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.01,
            optim="adamw_8bit", bf16=True, logging_steps=10,
            eval_strategy="steps", eval_steps=50, save_strategy="no",
            seed=args.seed, report_to="none"))
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

    stats = trainer.train()
    final_eval = trainer.evaluate()
    log = {"train": stats.metrics, "eval": final_eval, "history": trainer.state.log_history}
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({"train_loss": stats.metrics.get("train_loss"),
                      "eval_loss": final_eval.get("eval_loss")}, indent=2))

    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    if not args.no_merge:
        model.save_pretrained_merged(str(out / "merged"), tokenizer, save_method="merged_16bit")


if __name__ == "__main__":
    main()
