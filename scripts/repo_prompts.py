"""Read the `// Prompt:` hints that llmlang source files carry.

A hint directly above a function describes that function; a hint on the first
line describes the whole file. These are written by people who know the code,
so they take precedence over the model-written descriptions in
data_src/unit_descriptions.json, which were vague or wrong about a quarter of
the time.
"""
import re
from pathlib import Path

HINT = re.compile(r"^// Prompt:\s*(.+)$")
FN = re.compile(r"^(?:X )?: (\w+)")  # X marks an exported function


def read_prompts(path: Path) -> tuple[str, dict[str, str]]:
    """Return (file hint, {function name: hint})."""
    lines = path.read_text().split("\n")
    first = HINT.match(lines[0]) if lines else None
    fns = {}
    for i, line in enumerate(lines):
        m = FN.match(line)
        if not m:
            continue
        j = i - 1
        while j >= 0 and lines[j].startswith(("//", "M ")):
            hint = HINT.match(lines[j])
            if hint:
                # Line 0 is the file hint even when a function follows directly.
                if j > 0:
                    fns[m[1]] = hint[1].strip()
                break
            j -= 1
    return (first[1].strip() if first else ""), fns


def strip_prompts(text: str) -> str:
    """Remove hint lines, and the bare `//` separator that follows a file hint."""
    text = re.sub(r"\A// Prompt:.*\n(?://\n)?", "", text)
    return re.sub(r"(?m)^// Prompt:.*\n", "", text)


class RepoPrompts:
    """Lookup by training-unit source, e.g. llmlang/tests/lang/x.llm."""

    def __init__(self, roots: dict[str, Path]):
        self.roots, self.cache = roots, {}

    def _get(self, source: str):
        if source not in self.cache:
            top, _, rest = source.partition("/")
            p = self.roots.get(top, Path("/nonexistent")) / rest
            self.cache[source] = read_prompts(p) if p.is_file() else ("", {})
        return self.cache[source]

    def file(self, source: str) -> str:
        return self._get(source)[0]

    def function(self, source: str, name: str) -> str:
        return self._get(source)[1].get(name, "")
