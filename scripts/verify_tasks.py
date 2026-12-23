"""Prove every eval task's reference solution passes its own hidden tests.

A benchmark whose answer key is wrong measures nothing; run this after any
edit to eval/llmlang/tasks.yaml.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
from llmharness import load_tasks, run_task  # noqa: E402


def main() -> int:
    tasks = load_tasks()
    ids = [t["id"] for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        print(f"duplicate task ids: {sorted(dupes)}")
        return 1
    bad = 0
    for t in tasks:
        r = run_task(t["solution"], t)
        status = "ok  " if r.passed else "FAIL"
        if not r.passed:
            bad += 1
        print(f"{status} {t['id']:<20} {r.n_passed}/{r.n_tests} {r.diagnostic} {r.error[:200]}")
    print(f"\n{len(tasks) - bad}/{len(tasks)} reference solutions pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
