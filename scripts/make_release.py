"""Assemble the model and dataset folders to upload, in runs/release/.

Usage: uv run python scripts/make_release.py
"""
import collections
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "release"
BASE = "Qwen/Qwen2.5-Coder-7B-Instruct"


def adapter(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "adapter_model.safetensors", dst)
    os.chmod(dst / "adapter_model.safetensors", 0o644)
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = BASE  # training used a local copy
    (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


model, data = OUT / "model", OUT / "dataset"
adapter(ROOT / "runs/lora-7b-v3/adapter", model)
for n in (1, 2):
    adapter(ROOT / f"runs/lora-7b-v3-s{n}/adapter", model / f"seed-{n}")
gguf = model / "qwen7b-lora-v3.Q4_K_M.gguf"
gguf.unlink(missing_ok=True)
os.link(ROOT / "models/gguf" / gguf.name, gguf)
shutil.copy(ROOT / "release/MODEL_CARD.md", model / "README.md")

data.mkdir(parents=True, exist_ok=True)
shutil.copy(ROOT / "release/DATASET_CARD.md", data / "README.md")
for split in ("train", "val"):
    rows = [json.loads(l) for l in open(ROOT / "data/sft" / f"{split}.jsonl")]
    for r in rows:
        r["license"] = "ODC-BY-1.0" if r["family"] == "translated" else "CC0-1.0"
    (data / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(split, len(rows), dict(collections.Counter(r["license"] for r in rows)))
