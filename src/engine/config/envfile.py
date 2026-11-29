"""Read API keys from a `.env` file in the project root.

    OPENAI_API_KEY=sk-...
    # comments and blank lines are ignored; quotes around values are optional

Values already set in the environment win, so a key set in the terminal overrides the
file. The file is git-ignored: keys never go into the repository. No extra dependency.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from engine.config.loader import project_root

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def load_env(path: Path | None = None) -> list[str]:
    """Set variables from the file that are not already set. Returns the names it set."""
    path = path or project_root() / ".env"
    if not path.is_file():
        return []
    loaded = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            continue
        name, value = match.groups()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if value and not os.environ.get(name):
            os.environ[name] = value
            loaded.append(name)
    return loaded


__all__ = ["load_env"]
