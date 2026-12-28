"""Train a LoRA on a rented Modal GPU and bring back only the adapter.

Problem: one 7B run ties up an 8 GB laptop for an hour, and a 14B model does not
fit on it at all. This runs train/train_lora.py unchanged on Modal, with the same
locked Python packages. Data preparation, merging, GGUF conversion, and benchmarks
stay local, so scores remain comparable with every local run.

    modal run --detach cloud/modal_train.py --run qwen7b-lora-x --epochs 1
    modal run cloud/modal_train.py --run timing --max-steps 10      # short paid test
    modal volume get qwen-coder-lora runs/qwen7b-lora-x/adapter runs/lora-x/

Checkpoints go to a Modal Volume. If Modal preempts the job it restarts from the
last checkpoint. Reusing a finished run name is refused.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
VOL = "/vol"
CPU, MEMORY_MIB = 4, 32 * 1024

app = modal.App("qwen-coder-lora")
volume = modal.Volume.from_name("qwen-coder-lora", create_if_missing=True)
if modal.is_local():
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("git", "build-essential")
             .uv_sync(str(ROOT)))
    if os.environ.get("LLMLANG_IMAGE") == "qwen4":
        # The locked transformers predates Qwen4. These are the versions in Unsloth's
        # Qwen4 notebook, with its development builds pinned to commits.
        image = (image.uv_pip_install("transformers==5.27.0")
                 .uv_pip_install(
                     "trl==1.15.0",
                     "unsloth @ git+https://github.com/unslothai/unsloth@940a178961a41e5b96f28a789d6e21695b724497",
                     "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@8797e3b74ab31f75686c8fe8a4acc410cb4baad2",
                     extra_options="--no-deps --reinstall")
                 .run_commands("python -c 'import transformers, trl; print(transformers.__version__, trl.__version__)'"))
    image = (image
             .add_local_file(ROOT / "train" / "train_lora.py", "/repo/train/train_lora.py"))
else:
    image = modal.Image.debian_slim()


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=8 * 1024, timeout=3600)
def fetch_model(repo: str, revision: str) -> str:
    """Download the base model to the volume once."""
    from huggingface_hub import snapshot_download
    dest = Path(VOL) / "models" / repo.split("/")[-1]
    if not (dest / ".complete").exists():
        snapshot_download(repo, revision=revision or None, local_dir=dest,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "*.py", "*.jinja", "*.model"])
        (dest / ".complete").write_text(revision)
        volume.commit()
    return str(dest)


@app.function(image=image, volumes={VOL: volume}, gpu="A10", cpu=CPU, memory=MEMORY_MIB,
              timeout=2 * 3600, retries=modal.Retries(max_retries=2, initial_delay=10.0),
              scaledown_window=5)  # an idle GPU container is still billed
def train(run: str, model: str, extra: list[str]) -> str:
    import time
    volume.reload()
    out = Path(VOL) / "runs" / run
    if (out / "adapter" / "adapter_config.json").exists():
        return f"{run} already has an adapter, nothing to do"
    t0 = time.time()
    subprocess.run([sys.executable, "/repo/train/train_lora.py", "--model", model, "--out", str(out),
                    "--train", str(out / "data/train.jsonl"), "--val", str(out / "data/val.jsonl"),
                    "--no-merge", *extra], check=True)
    volume.commit()
    return f"{run} done, container busy {time.time() - t0:.0f}s\n{(out / 'train_log.json').read_text()[:900]}"


@app.local_entrypoint()
def main(run: str, epochs: float = 2, gpu: str = "A10", max_steps: int = 0, save_steps: int = 40,
         batch: int = 1, grad_accum: int = 16, seed: int = 3407, data: str = "data/sft",
         repo: str = "Qwen/Qwen2.5-Coder-7B-Instruct", revision: str = "",
         memory_gib: int = 32, minutes: int = 120, retries: int = 2, flags: str = "") -> None:
    """minutes and retries cap the bill: worst case is minutes * (retries + 1) of GPU time.
    flags is passed to train_lora.py as is, for example "--gguf-lora --trust-remote-code"."""
    src = ROOT / data
    try:
        taken = any(volume.iterdir(f"runs/{run}/adapter"))
    except Exception:  # the path does not exist yet
        taken = False
    if taken:
        sys.exit(f"run {run} already exists on the volume, pick another name")
    with volume.batch_upload(force=True) as up:
        for name in ("train.jsonl", "val.jsonl"):
            print(name, hashlib.sha256((src / name).read_bytes()).hexdigest()[:16])
            up.put_file(src / name, f"runs/{run}/data/{name}")
    model = fetch_model.remote(repo, revision)
    extra = ["--epochs", str(epochs), "--save-steps", str(save_steps), "--max-steps", str(max_steps),
             "--batch", str(batch), "--grad-accum", str(grad_accum), "--seed", str(seed), *flags.split()]
    print(train.with_options(gpu=gpu, memory=memory_gib * 1024, timeout=minutes * 60,
                             retries=retries).remote(run, model, extra))
