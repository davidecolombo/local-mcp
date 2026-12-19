#!/usr/bin/env python3
"""Install the local-mcp routing rule in the GLOBAL CLAUDE.md (Linux, macOS, Windows).

Writes one compact block, delimited by markers, into ~/.claude/CLAUDE.md:
    <!-- BEGIN local-mcp --> ... <!-- END local-mcp -->
Re-running replaces only that block; every other byte of the file is left as it
is (line endings included). With --remove the block is taken out again, and the
file is deleted only if nothing else was in it.

The rule is global, not per project: it says where local-mcp saves Claude tokens
(measured with bench/harness.py) and where it does not.

Usage:
    python setup_project.py [--file CLAUDE_MD] [--remove]
    uv run setup_project.py --file /tmp/test/CLAUDE.md
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

BEGIN = "<!-- BEGIN local-mcp -->"
END = "<!-- END local-mcp -->"

BODY = """\
## local-mcp (local model: use it only where it saves tokens)

Measured on a benchmark: savings occur when the file content never enters Claude's context.
- `local_outline`: structure (signatures, functions, headings, keys) of .java/.py/.sh/.md/.json/.yaml instead of reading the whole file.
- `local_edit`: edits to files NOT yet in context, with a precise instruction (exact identifiers and text). For a tweak to a file already read, use `Edit`.
- `local_write`: only new files whose output exceeds ~300 tokens and whose spec is much shorter. Below that, use `Write`.
- `local_read`: ONE focused question about a large file. Not for counts, not for verbatim text (use `Read`).
- If a tool answers `REJECTED` or `Error`, switch to the built-in tools right away: do not retry the same tool."""

BLOCK = f"{BEGIN}\n{BODY}\n{END}"


def default_path() -> Path:
    return Path.home() / ".claude" / "CLAUDE.md"


def _eol(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _find_block(text: str) -> tuple[int, int] | None:
    b = text.find(BEGIN)
    e = text.find(END, b + len(BEGIN)) if b >= 0 else -1
    return (b, e + len(END)) if b >= 0 and e >= 0 else None


def apply(path: Path) -> str:
    """Install or update the block; returns a status line."""
    if not path.exists():
        _write_atomic(path, BLOCK + "\n")
        return f"[+] Created {path}"
    text = path.read_text(encoding="utf-8", newline="")
    eol = _eol(text)
    block = BLOCK.replace("\n", eol)
    span = _find_block(text)
    if span:
        if text[span[0]:span[1]] == block:
            return "[=] local-mcp block already up to date"
        _write_atomic(path, text[:span[0]] + block + text[span[1]:])
        return "[~] Replaced the existing local-mcp block (nothing else touched)"
    sep = "" if not text else (eol if text.endswith("\n") else eol * 2)
    _write_atomic(path, text + sep + block + eol)
    return "[~] Appended the local-mcp block (existing rules untouched)"


def remove(path: Path) -> str:
    """Take the block out; returns a status line."""
    if not path.exists():
        return f"[=] {path} does not exist, nothing to remove"
    text = path.read_text(encoding="utf-8", newline="")
    span = _find_block(text)
    if not span:
        return "[=] no local-mcp block, nothing to remove"
    eol = _eol(text)
    before = text[:span[0]].rstrip("\r\n")
    after = text[span[1]:].lstrip("\r\n")
    new = before + (eol * 2 if before and after else "") + after
    if not new.strip():
        path.unlink()
        return f"[-] Removed {path} (it only held the local-mcp block)"
    if not new.endswith("\n"):
        new += eol
    _write_atomic(path, new)
    return "[~] Removed the local-mcp block (nothing else touched)"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Install the local-mcp rule in the global CLAUDE.md.")
    ap.add_argument("-f", "--file", type=Path, default=None, help="CLAUDE.md to edit (default: ~/.claude/CLAUDE.md)")
    ap.add_argument("-r", "--remove", action="store_true", help="take the block out instead of installing it")
    args = ap.parse_args(argv)
    path = (args.file or default_path()).expanduser()
    print(f"Target: {path}")
    try:
        print(remove(path) if args.remove else apply(path))
    except (OSError, UnicodeDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print("Done -- start a new Claude Code session for the change to take effect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
