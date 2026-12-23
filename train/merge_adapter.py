"""Merge a LoRA adapter trained elsewhere (cloud/modal_train.py) into the local base model.

Uses the same Unsloth merge as train_lora.py, so a cloud run and a local run reach
the benchmarks by the same path.
Usage: uv run python train/merge_adapter.py <adapter_dir> <local_base_model> <out_dir>
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from unsloth import FastLanguageModel

adapter, base, out = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
with tempfile.TemporaryDirectory(dir=adapter.parent) as tmp:
    local = Path(tmp) / "adapter"
    shutil.copytree(adapter, local)
    cfg = json.loads((local / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = str(base)  # the cloud path does not exist here
    (local / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    model, tokenizer = FastLanguageModel.from_pretrained(str(local), max_seq_length=2048, load_in_4bit=True)
    model.save_pretrained_merged(out, tokenizer, save_method="merged_16bit")
