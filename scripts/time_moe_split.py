"""Time ways of splitting a mixture-of-experts model that does not fit in VRAM.

Problem: with every expert on the CPU, the 30B benchmarks take hours while the GPU is
half idle. Each setup below serves the same model and adapter, answers the same four
prompts two at a time, and reports speed, VRAM, and whether the greedy answers match
the current setup, since a faster server that changes answers would break comparisons.

    uv run python scripts/time_moe_split.py <model.gguf> <adapter.gguf> [--only name,...]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "lib"), str(ROOT / "eval")]
from llmharness import load_tasks  # noqa: E402
from run_llmlang_eval import FORMAT_RULES, SYSTEM_BASE  # noqa: E402

IMAGE = "ghcr.io/ggml-org/llama.cpp:server-"
SETUPS = {  # name: (build, options)
    "current": ("cuda", "--cpu-moe"),
    "8 expert layers on NVIDIA": ("cuda", "--n-cpu-moe 40"),
    "expert cache on NVIDIA": ("cuda", "--cpu-moe --moe-cache-mib 2800"),
    "expert cache, CPU helps": ("cuda", "--cpu-moe --moe-cache-mib 2800 --moe-cache-cpu-share 0.5"),
    "Vulkan, NVIDIA + CPU": ("vulkan", "-dev Vulkan0 --cpu-moe"),
    "Vulkan, NVIDIA + AMD experts": ("vulkan", "-dev Vulkan0,Vulkan1 -ts 1,0 -ot exps=Vulkan1"),
    "Vulkan, AMD only": ("vulkan", "-dev Vulkan1"),
    "current, repeated": ("cuda", "--cpu-moe"),
}
PORT, NAME = 8091, "llm-split"


def prompts() -> list[str]:
    """Two ordinary tasks, and two long ones shaped like the retry loop."""
    t = load_tasks()
    short = [x["prompt"] + "\n" + FORMAT_RULES for x in t[:2]]
    filler = "\n\n".join(x["prompt"] for x in t[2:14])
    return short + [f"For context, other tasks in this project:\n\n{filler}\n\nNow the task:\n\n{s}" for s in short]


def ask(text: str) -> dict:
    body = {"messages": [{"role": "system", "content": SYSTEM_BASE}, {"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 160, "cache_prompt": False}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=240))


def run(build: str, options: str, model: Path, lora: Path) -> dict:
    subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
    log = open(ROOT / "runs" / "split_server.log", "a")
    log.write(f"\n##### {build} {options}\n"); log.flush()
    server = subprocess.Popen(
        ["podman", "run", "--rm", "--name", NAME, "--device", "nvidia.com/gpu=all", "--device", "/dev/dri",
         "--security-opt", "label=disable", "-p", f"127.0.0.1:{PORT}:8080", "-v", f"{model.parent}:/models:ro",
         "-v", f"{lora.parent}:/lora:ro", IMAGE + build, "-m", f"/models/{model.name}", "--lora", f"/lora/{lora.name}",
         "--host", "0.0.0.0", "--port", "8080", "-ngl", "99", "-c", "32768", "-np", "2", "-fa", "on", "-t", "8",
         "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}', "--no-webui", *options.split()],
        stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(150):
            if server.poll() is not None:
                return {"error": "server did not start, see runs/split_server.log"}
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            return {"error": "server not ready after 150 s"}
        ask("Say hello.")  # warm up
        start = time.time()
        with ThreadPoolExecutor(2) as ex:
            got = list(ex.map(ask, prompts()))
        wall = time.time() - start
        vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        t = [g["timings"] for g in got]
        return {"wall_s": round(wall, 1), "vram": vram,
                "write_tps": round(sum(x["predicted_n"] for x in t) / sum(x["predicted_ms"] for x in t) * 1000, 1),
                "read_tps": round(sum(x["prompt_n"] for x in t) / sum(x["prompt_ms"] for x in t) * 1000, 1),
                "answers": [g["choices"][0]["message"]["content"] for g in got]}
    except Exception as e:  # noqa: BLE001 - one failing setup must not stop the others
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        subprocess.run(["podman", "rm", "-f", NAME], capture_output=True)
        server.wait()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out, base = {}, None
    for name, (build, options) in SETUPS.items():
        if args.only and name not in args.only.split(","):
            continue
        r = run(build, options, args.model.resolve(), args.adapter.resolve())
        answers = r.pop("answers", None)
        base = base or answers
        if answers and base:
            r["same_answers"] = f"{sum(a == b for a, b in zip(answers, base))}/{len(base)}"
        out[name] = r
        print(f"{name:30s} {r}", flush=True)
    (ROOT / "results" / "moe_split_timing.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
