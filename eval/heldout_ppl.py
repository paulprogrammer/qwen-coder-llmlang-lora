"""Per-token negative log-likelihood on held-out real llmlang code.

The functional benchmark only covers small functions; this measures how well
the model predicts real production llmlang (a pepperminto service and two
rosetta programs that were excluded from all training data). Lower is better.
Runs on the HF checkpoint (base or merged) in bf16, or 4-bit with --load-4bit.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--load-4bit", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_quant_type="nf4") if args.load_4bit else None
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", quantization_config=quant)
    model.eval()

    per_file, tot_nll, tot_tok = {}, 0.0, 0
    for p in sorted((ROOT / "data" / "heldout").glob("*.llm")):
        ids = tok(p.read_text(), return_tensors="pt").input_ids[0]
        nll, n = 0.0, 0
        # Non-overlapping windows; the first token of each window is context only.
        for start in range(0, len(ids) - 1, args.window):
            chunk = ids[start: start + args.window].unsqueeze(0).cuda()
            with torch.no_grad():
                hidden = model.model(chunk).last_hidden_state[0, :-1]
                labels = chunk[0, 1:]
                # Project to the 151k vocab in slices: full fp32 logits for a
                # 2048 window are ~1.2 GB, too much beside a running server.
                for s in range(0, hidden.shape[0], 256):
                    logits = model.lm_head(hidden[s: s + 256]).float()
                    nll += torch.nn.functional.cross_entropy(
                        logits, labels[s: s + 256], reduction="sum").item()
            n += chunk.shape[1] - 1
        per_file[p.name] = {"tokens": n, "nll": nll / n, "ppl": math.exp(nll / n)}
        tot_nll += nll
        tot_tok += n

    summary = {"tokens": tot_tok, "nll": tot_nll / tot_tok, "ppl": math.exp(tot_nll / tot_tok),
               "files": per_file}
    out_dir = ROOT / "results" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "heldout_ppl.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
