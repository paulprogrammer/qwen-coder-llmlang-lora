"""Upload runs/release/ to Hugging Face as private repositories.

Usage: uv run hf auth login, then: uv run python scripts/upload_release.py

Visibility is never changed on a repository that already exists. Publish from
its settings page after reviewing it.
"""
from pathlib import Path

from huggingface_hub import HfApi

OUT = Path(__file__).resolve().parent.parent / "runs" / "release"
TARGETS = (
    ("dataset", OUT / "dataset", "aviancer/llmlang-instruct"),
    ("model", OUT / "model", "aviancer/qwen2.5-coder-7b-llmlang-lora"),
)

api = HfApi()
for kind, folder, repo in TARGETS:
    api.create_repo(repo, repo_type=kind, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, commit_message="Release 7B v3")
    info = api.repo_info(repo, repo_type=kind)
    print(kind, repo, "private" if info.private else "PUBLIC", len(info.siblings), "files")
