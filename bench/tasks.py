"""Benchmark task definitions for local-mcp.

Each task has fixed English instructions (so translation never varies), a way
to build the workspace, an acceptance test, and the data needed to compute the
counterfactual cost (what Claude would have spent with the built-in tools).
"""
from __future__ import annotations

import json
import py_compile
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

JAVA = "src/main/java/com/example/demo"
SERVICE = f"{JAVA}/service/UserService.java"
USER = f"{JAVA}/model/User.java"

# Large fixture: a pinned snapshot of server.py, extracted from git at run time
# (so the repo does not carry a 109 KB copy). "@server" in `files` means this.
SERVER_REV = "ce5d78a"
SERVER_NAME = "py_large.py"


@dataclass
class Ctx:
    ws: Path                      # workspace root for this repetition
    result: str                   # text returned by the tool
    before: dict[str, str]        # fixture name -> original text
    out: Path | None = None       # file created by a write task


@dataclass
class Task:
    id: str
    tool: str                     # outline | read | edit | write
    files: list[str]              # fixture names (relative to fixtures dir / SERVER_NAME)
    instruction: str = ""
    accept: Callable[[Ctx], tuple[bool, str]] = lambda c: (True, "")
    ref_after: Callable[[str], str] | None = None   # edit: reference result
    ref_text: str = ""            # write: reference file
    target: str = ""              # write: output path relative to ws
    context: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ helpers
def _read(ctx: Ctx, name: str) -> str:
    return (ctx.ws / name).read_text(encoding="utf-8")


def _bash_ok(path: Path) -> bool:
    return subprocess.run(["bash", "-n", str(path)], capture_output=True).returncode == 0


def _py_ok(path: Path) -> bool:
    try:
        py_compile.compile(str(path), doraise=True, cfile=str(Path(tempfile.gettempdir()) / "bench.pyc"))
        return True
    except py_compile.PyCompileError:
        return False


def _balanced(text: str) -> bool:
    return all(text.count(a) == text.count(b) for a, b in ("{}", "()", "[]"))


def _contains_all(text: str, needles: list[str]) -> list[str]:
    low = text.lower()
    return [n for n in needles if n.lower() not in low]


def _answer_has(*needles: str):
    def acc(c: Ctx):
        miss = _contains_all(c.result, list(needles))
        return (not miss, f"missing: {miss}" if miss else "")
    return acc


def _line_diff(old: str, new: str) -> tuple[list[str], list[str]]:
    import difflib
    removed, added = [], []
    for ln in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0):
        if ln.startswith("---") or ln.startswith("+++") or ln.startswith("@@"):
            continue
        (removed if ln[0] == "-" else added).append(ln[1:])
    return removed, added


def _edit_exact(name: str, ref: Callable[[str], str], check: Callable[[Path], bool] | None = None):
    """The edited file must equal the reference result exactly (and pass a syntax check)."""
    def acc(c: Ctx):
        new = _read(c, name)
        if new.rstrip("\n") != ref(c.before[name]).rstrip("\n"):
            rem, add = _line_diff(c.before[name], new)
            return False, f"not equal to reference; removed={rem[:3]} added={add[:3]}"
        if check and not check(c.ws / name):
            return False, "syntax check failed"
        return True, ""
    return acc


# ------------------------------------------------------------------ outline
def _outline_names(name: str, pattern: str, n: int):
    def acc(c: Ctx):
        names = re.findall(pattern, c.before[name], re.M)[:n]
        miss = [x for x in names if x not in c.result]
        if not names:
            return False, "no reference names"
        if miss:
            return False, f"missing: {miss}"
        if len(c.before[name]) > 4000 and len(c.result) > len(c.before[name]) * 0.35:
            return False, "outline not compact"
        return True, ""
    return acc


# ------------------------------------------------------------------ read
def _read_functions_sh(c: Ctx):
    names = re.findall(r"^([a-z_]+)\(\)", c.before["shell_medium.sh"], re.M)
    miss = [n for n in names if n not in c.result]
    return (len(miss) <= max(0, len(names) // 5), f"missing: {miss}" if miss else "")


def _read_count_tests(c: Ctx):
    n = len(re.findall(r"^def test_", c.before["py_medium.py"], re.M))
    return (re.search(rf"\b{n}\b", c.result) is not None, f"expected {n}")


# ------------------------------------------------------------------ write
def _write_json(c: Ctx):
    try:
        d = json.loads(c.out.read_text())
    except Exception as e:  # noqa: BLE001
        return False, f"invalid json: {e}"
    ok = d.get("name") == "bench" and d.get("retries") == 3 and isinstance(d.get("endpoints"), list) and len(d["endpoints"]) == 2
    return ok, "" if ok else f"bad content: {d}"


def _write_sh(c: Ctx):
    t = c.out.read_text()
    if not _bash_ok(c.out):
        return False, "bash -n failed"
    miss = _contains_all(t, ["set -euo pipefail", "gzip", "usage"])
    if miss:
        return False, f"missing: {miss}"
    r = subprocess.run(["bash", str(c.out)], capture_output=True, text=True, timeout=20)
    if r.returncode == 0 or "usage" not in (r.stdout + r.stderr).lower():
        return False, "no-arg run must fail with usage"
    return True, ""


def _write_py(c: Ctx):
    if not _py_ok(c.out):
        return False, "py_compile failed"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import textstats as t\n"
        "assert t.word_count('a b  c') == 3\n"
        "assert t.top_words('b a b c b a', 2) == [('b', 3), ('a', 2)]\n"
        "assert t.is_palindrome('A man, a plan, a canal: Panama') is True\n"
        "assert t.is_palindrome('abc') is False\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code, str(c.out.parent)], capture_output=True, text=True, timeout=20)
    return r.returncode == 0, r.stderr.strip().splitlines()[-1] if r.returncode else ""


def _write_java(c: Ctx):
    t = c.out.read_text()
    miss = _contains_all(t, ["package com.example.demo.model;", "@Entity", "@Id", "@GeneratedValue", "unique", "Instant createdAt", "getEmail", "setEmail", "getCreatedAt"])
    if miss:
        return False, f"missing: {miss}"
    return (_balanced(t), "" if _balanced(t) else "unbalanced brackets")


def _write_md(c: Ctx):
    t = c.out.read_text()
    miss = [h for h in ("# Bench notes", "## Setup", "## Usage") if h not in t]
    bullets = len(re.findall(r"^\s*[-*] ", t, re.M))
    ok = not miss and bullets >= 4
    return ok, "" if ok else f"missing {miss}, bullets={bullets}"


REF_JSON = '{\n  "name": "bench",\n  "retries": 3,\n  "endpoints": [\n    "http://localhost:8001",\n    "http://localhost:8002"\n  ]\n}\n'
REF_SH = '''#!/usr/bin/env bash
# Rotate *.log files in a directory: keep the newest 5, gzip the rest.
set -euo pipefail

usage() {
    echo "Usage: $0 DIR" >&2
    exit 1
}

[ $# -eq 1 ] || usage
dir="$1"
[ -d "$dir" ] || { echo "Not a directory: $dir" >&2; usage; }

keep=5
i=0
while IFS= read -r f; do
    i=$((i + 1))
    if [ "$i" -gt "$keep" ]; then
        gzip -f "$f"
        echo "compressed: $f"
    fi
done < <(ls -1t "$dir"/*.log 2>/dev/null)
echo "done"
'''
REF_PY = '''import re
from collections import Counter


def _words(text):
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def word_count(text):
    return len(_words(text))


def top_words(text, n):
    counts = Counter(_words(text))
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def is_palindrome(s):
    cleaned = [ch.lower() for ch in s if ch.isalnum()]
    return cleaned == cleaned[::-1]
'''
REF_JAVA = '''package com.example.demo.model;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;

import java.time.Instant;

@Entity
public class User {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(unique = true, nullable = false)
    private String email;

    private Instant createdAt = Instant.now();

    public Long getId() {
        return id;
    }

    public String getEmail() {
        return email;
    }

    public void setEmail(String email) {
        this.email = email;
    }

    public Instant getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(Instant createdAt) {
        this.createdAt = createdAt;
    }
}
'''
REF_MD = "# Bench notes\n\n## Setup\n\n- Install Python 3.11\n- Run `uv sync`\n\n## Usage\n\n- Run `uv run bench/harness.py run`\n- Read the report in `bench/results`\n"


# ------------------------------------------------------------------ edit refs
def _ref_e1(t: str) -> str:
    return t.rstrip("\n") + "\necho \"### done\"\n"


def _ref_e2(t: str) -> str:
    return re.sub(r"\bhr\b", "heading", t)


def _ref_e3(t: str) -> str:
    return t.rstrip("\n") + "\n\n\ndef test_bench_marker():\n    assert True\n"


def _ref_e4(t: str) -> str:
    return t.replace("EDIT_SR_MIN_TOKENS = 1500", "EDIT_SR_MIN_TOKENS = 1200", 1)


def _ref_e5(t: str) -> str:
    add = (
        "\n    @Transactional(readOnly = true)\n"
        "    public Optional<User> findByEmail(String email) {\n"
        "        return repository.findByEmail(email);\n"
        "    }\n"
    )
    i = t.rstrip().rfind("}")
    return t[:i].rstrip("\n") + "\n" + add + "}\n"


def _ref_e6(t: str) -> str:
    return t.replace("# local-mcp\n", "# local-mcp (bench)\n", 1)


def _acc_e1(c: Ctx):
    new = _read(c, "shell_small.sh")
    rem, add = _line_diff(c.before["shell_small.sh"], new)
    ok = not rem and len(add) == 1 and "### done" in add[0] and _bash_ok(c.ws / "shell_small.sh")
    return ok, "" if ok else f"removed={rem[:2]} added={add[:2]}"


def _acc_e2(c: Ctx):
    new, old = _read(c, "shell_medium.sh"), c.before["shell_medium.sh"]
    n_old = len(re.findall(r"\bhr\b", old))
    ok = (not re.search(r"\bhr\b", new) and len(re.findall(r"\bheading\b", new)) >= n_old
          and len(new.splitlines()) == len(old.splitlines()) and _bash_ok(c.ws / "shell_medium.sh"))
    return ok, "" if ok else "rename incomplete or file changed elsewhere"


def _acc_e3(c: Ctx):
    new, old = _read(c, "py_medium.py"), c.before["py_medium.py"]
    ok = new.startswith(old.rstrip("\n")) and "def test_bench_marker" in new and _py_ok(c.ws / "py_medium.py")
    return ok, "" if ok else "original not preserved / marker missing / syntax"


def _acc_e5(c: Ctx):
    new, old = _read(c, SERVICE), c.before[SERVICE]
    rem, add = _line_diff(old, new)
    ok = (not rem and "findByEmail(String email)" in new and "repository.findByEmail(email)" in new and _balanced(new))
    return ok, "" if ok else f"removed={rem[:2]}"


# ------------------------------------------------------------------ task list
TASKS: list[Task] = [
    Task("O1-outline-py-large", "outline", ["@server"], accept=_outline_names(SERVER_NAME, r"^def (local_\w+)", 5)),
    Task("O2-outline-py-medium", "outline", ["py_medium.py"], accept=_outline_names("py_medium.py", r"^def (test_\w+)", 5)),
    Task("O3-outline-shell", "outline", ["shell_medium.sh"], accept=_outline_names("shell_medium.sh", r"^([a-z_]+)\(\)", 4)),
    Task("O4-outline-java", "outline", ["spring/" + SERVICE], accept=_outline_names(SERVICE, r"public [\w<>]+ (\w+)\(", 4)),
    Task("R1-read-shell-small", "read", ["shell_small.sh"],
         "List the section titles printed by the echo '### ...' lines, comma separated, nothing else.",
         _answer_has("uname/versione", "lsblk", "rete", "firewall")),
    Task("R2-read-shell-medium", "read", ["shell_medium.sh"],
         "List the names of all shell functions defined in this script, comma separated, nothing else.", _read_functions_sh),
    Task("R3-read-py-medium", "read", ["py_medium.py"],
         "How many top-level functions whose name starts with test_ are defined? Answer with the number only.", _read_count_tests),
    Task("R4-read-py-large", "read", ["@server"],
         "Which function in this file checks that new Python or Java content parses (syntax check)? Answer with its exact name only.",
         _answer_has("_check_parses")),
    Task("R5-read-java", "read", ["spring/" + SERVICE],
         "List the names of the UserRepository methods called by this class, comma separated, nothing else.",
         _answer_has("findAll", "findById", "existsByEmail", "save", "deleteById")),
    Task("E1-edit-shell-small", "edit", ["shell_small.sh"],
         "Append this exact line at the end of the file: echo \"### done\"", _acc_e1, _ref_e1),
    Task("E2-edit-shell-rename", "edit", ["shell_medium.sh"],
         "Rename the shell function hr to heading: update its definition and every call. Change nothing else.", _acc_e2, _ref_e2),
    Task("E3-edit-py-append", "edit", ["py_medium.py"],
         "Append at the end of the file a new function `def test_bench_marker():` whose body is `assert True`. Leave everything else unchanged.",
         _acc_e3, _ref_e3),
    Task("E4-edit-py-large", "edit", ["@server"],
         "Change the constant EDIT_SR_MIN_TOKENS from 1500 to 1200. Change nothing else.",
         _edit_exact(SERVER_NAME, _ref_e4, _py_ok), _ref_e4),
    Task("E5-edit-java", "edit", ["spring/" + SERVICE],
         "Add a public method `findByEmail(String email)` returning Optional<User> that delegates to repository.findByEmail(email), annotated @Transactional(readOnly = true). Keep everything else.",
         _acc_e5, _ref_e5),
    Task("E6-edit-md", "edit", ["md_medium.md"],
         "Change the first heading line '# local-mcp' to '# local-mcp (bench)'. Change nothing else.",
         _edit_exact("md_medium.md", _ref_e6), _ref_e6),
    Task("W1-write-json", "write", [],
         "Create a JSON file with keys: name = \"bench\", retries = 3, endpoints = list of two URLs (http://localhost:8001 and http://localhost:8002).",
         _write_json, ref_text=REF_JSON, target="out/config.json"),
    Task("W2-write-shell", "write", [],
         "Create a bash script that rotates *.log files in the directory given as $1: keep the newest 5, gzip the older ones. Use `set -euo pipefail`, print a usage message to stderr and exit 1 when called without exactly one argument or with a non-directory.",
         _write_sh, ref_text=REF_SH, target="out/rotate.sh"),
    Task("W3-write-py", "write", [],
         "Create a Python module with three functions: word_count(text) -> int (words = alphanumeric/apostrophe runs, case-insensitive); top_words(text, n) -> list of (word, count) sorted by count desc then word asc, lowercase words; is_palindrome(s) -> bool ignoring case and non-alphanumeric characters. Standard library only.",
         _write_py, ref_text=REF_PY, target="out/textstats.py"),
    Task("W4-write-java", "write", [],
         "Create a JPA entity `User` in package com.example.demo.model with: Long id (@Id @GeneratedValue IDENTITY), String email (@Column unique, not null), Instant createdAt initialized to Instant.now(). Add getters, and setters for email and createdAt.",
         _write_java, ref_text=REF_JAVA, target="src/main/java/com/example/demo/model/User.java"),
    Task("W5-write-md", "write", [],
         "Create a markdown file with the title '# Bench notes' and two sections '## Setup' and '## Usage', each with exactly two bullet points about running a benchmark.",
         _write_md, ref_text=REF_MD, target="out/NOTES.md"),
]
