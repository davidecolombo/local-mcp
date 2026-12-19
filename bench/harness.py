#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp[cli]>=1.0.0,<2.0.0", "httpx>=0.27.0", "tree-sitter>=0.21", "tree-sitter-java>=0.21"]
# ///
"""Offline benchmark for local-mcp: does delegating to the local model save Claude tokens?

  uv run bench/harness.py run    --label base [--config configs/x.json] [--rev REV] [--reps 5] [--tasks REGEX]
  uv run bench/harness.py report --label base [--turns-per-task 2]

`run` calls the tool functions directly (no MCP transport, no Anthropic tokens), once per
task and repetition, in a fresh temp workspace, and appends one JSON line per call to
bench/results/<label>.jsonl. `report` turns that file into the net-saving figure.

Accounting (all in tokens, counted with the backend tokenizer through server._count_tokens):
  real     = tokens Claude pays for the call: instruction + paths (output) + tool result (input)
  base     = tokens Claude would pay doing the same task with the built-in tools
  cost_with    = real            if the output passed the acceptance test
               = real + base     otherwise (Claude must redo the task with built-ins)
  cost_without = base
The session figure adds the tool schemas (paid once, then re-read every turn) and weights
re-reads of everything already in context at 0.1 (prompt-cache read).
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import importlib.util
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import tasks as T  # noqa: E402

RESULTS = HERE / "results"
CACHE_READ_WEIGHT = 0.1
CALL_OVERHEAD = 40        # tokens for a built-in tool call's name/params framing
EDIT_OVERHEAD = 60


# ------------------------------------------------------------------ server loading
def load_server(config: Path | None, rev: str | None, tmp: Path):
    """Import a private copy of server.py with the chosen model-config.json next to it."""
    d = tmp / "server_copy"
    d.mkdir()
    if rev:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:server.py"], capture_output=True, check=True).stdout
        (d / "server.py").write_bytes(src)
    else:
        shutil.copy(REPO / "server.py", d / "server.py")
    cfg = config or (REPO / "model-config.json")
    if cfg.exists():
        shutil.copy(cfg, d / "model-config.json")
    spec = importlib.util.spec_from_file_location("server_under_test", d / "server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["server_under_test"] = mod
    spec.loader.exec_module(mod)
    return mod


def schema_tokens(s) -> int:
    tools = asyncio.run(s.mcp.list_tools())
    blob = json.dumps([{"name": t.name, "description": t.description, "inputSchema": t.inputSchema} for t in tools])
    return s._count_tokens(blob)


# ------------------------------------------------------------------ workspace
def build_workspace(ws: Path) -> dict[str, str]:
    fx = HERE / "fixtures"
    for p in fx.rglob("*"):
        if p.is_file():
            dest = ws / p.relative_to(fx)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, dest)
    # spring fixtures live under fixtures/spring/...: expose them at the workspace root
    sp = ws / "spring"
    if sp.exists():
        for p in sp.rglob("*"):
            if p.is_file():
                dest = ws / p.relative_to(sp)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), dest)
        shutil.rmtree(sp)
    big = subprocess.run(["git", "-C", str(REPO), "show", f"{T.SERVER_REV}:server.py"], capture_output=True, check=True).stdout
    (ws / T.SERVER_NAME).write_bytes(big)
    return {str(p.relative_to(ws)): p.read_text(encoding="utf-8") for p in ws.rglob("*") if p.is_file()}


def fixture_path(name: str) -> str:
    return T.SERVER_NAME if name == "@server" else name.replace("spring/", "", 1)


# ------------------------------------------------------------------ baseline cost
def edit_pairs_tokens(s, old: str, new: str) -> int:
    """Tokens of the old_string/new_string pairs a built-in Edit would need."""
    import difflib
    a, b = old.splitlines(), new.splitlines()
    text = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            lo, hi = max(0, i1 - 1), min(len(a), i2 + 1)          # one context line for uniqueness
            text.append("\n".join(a[lo:hi]) + "\n" + "\n".join(b[max(0, j1 - 1):j2 + 1]))
    return s._count_tokens("\n".join(text)) if text else 0


def base_cost(s, task: T.Task, before: dict[str, str], result: str) -> int:
    ct = s._count_tokens
    if task.tool == "write":
        return ct(task.ref_text) + CALL_OVERHEAD
    if task.tool == "edit":
        name = fixture_path(task.files[0])
        return ct(before[name]) + edit_pairs_tokens(s, before[name], task.ref_after(before[name])) + EDIT_OVERHEAD
    if task.tool == "read":
        return sum(ct(before[fixture_path(f)]) for f in task.files) + ct(result)
    if task.tool == "outline":
        return sum(ct(before[fixture_path(f)]) for f in task.files)
    return 0


# ------------------------------------------------------------------ run
def tool_ok(text: str) -> bool:
    return not (text.startswith("Error") or "REJECTED" in text or "could not be applied" in text
                or "Model call failed" in text or "not reachable" in text)


def backend_up(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def wait_backend(url: str, max_wait: int = 900) -> bool:
    """Poll /health until it answers; True if the backend is (back) up."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if backend_up(url):
            return True
        time.sleep(10)
    return False


def run(args) -> None:
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.label}.jsonl"
    pat = re.compile(args.tasks) if args.tasks else None
    with tempfile.TemporaryDirectory(prefix="lmcp-bench-") as td:
        tmp = Path(td)
        s = load_server(Path(args.config) if args.config else None, args.rev, tmp)
        meta = {"kind": "meta", "label": args.label, "model": s.MODEL, "provider": s.PROVIDER, "rev": args.rev or "worktree",
                "git_head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                "schema_tokens": schema_tokens(s), "reps": args.reps, "ts": time.time()}
        with out.open("a") as f:
            f.write(json.dumps(meta) + "\n")
        health = s.TENSORFOLD_URL.rsplit("/v1/", 1)[0] + "/health" if s.PROVIDER == "tensorfold" else ""
        print(f"model={s.MODEL} provider={s.PROVIDER} schema_tokens={meta['schema_tokens']}", flush=True)
        for idx, task in enumerate(T.TASKS):
            if pat and not pat.search(task.id):
                continue
            for rep in range(args.reps):
                infra_retries = 0
                while True:
                    if health and not wait_backend(health):
                        print("backend still down after 15 min: aborting run (no data recorded for this call)", flush=True)
                        print(f"results -> {out}")
                        return
                    if hasattr(s, "_TF_DOWN_UNTIL"):
                        s._TF_DOWN_UNTIL = 0.0        # /health answers: forget the server's down window
                    ws = tmp / f"ws-{idx}-{rep}-{infra_retries}"
                    ws.mkdir()
                    before = build_workspace(ws)
                    paths = [str(ws / fixture_path(f)) for f in task.files]
                    target = str(ws / task.target) if task.target else ""
                    if target:
                        Path(target).parent.mkdir(parents=True, exist_ok=True)
                        Path(target).unlink(missing_ok=True)      # write tasks must create a new file
                    t0 = time.perf_counter()
                    try:
                        if task.tool == "outline":
                            res = s.local_outline(paths)
                            params_text = " ".join(paths)
                        elif task.tool == "read":
                            res = s.local_read(paths, task.instruction)
                            params_text = " ".join(paths) + task.instruction
                        elif task.tool == "edit":
                            res = s.local_edit(paths, task.instruction)
                            params_text = " ".join(paths) + task.instruction
                        else:
                            res = s.local_write(target, task.instruction)
                            params_text = target + task.instruction
                    except Exception as e:  # noqa: BLE001
                        res = f"Error: exception {type(e).__name__}: {e}"
                        params_text = " ".join(paths) + task.instruction
                    dt = time.perf_counter() - t0
                    # Backend outages are infrastructure, not model quality: wait and retry,
                    # but record them (they are a real cost of this deployment).
                    crashed = health and not backend_up(health)
                    if (crashed or (isinstance(res, str) and ("Server disconnected" in res or "not reachable" in res))) and infra_retries < 3:
                        infra_retries += 1
                        print(f"  backend unavailable, retry {infra_retries}/3 (waiting for /health)", flush=True)
                        shutil.rmtree(ws, ignore_errors=True)
                        time.sleep(20)
                        continue
                    break
                if not isinstance(res, str):
                    res = str(res)
                ctx = T.Ctx(ws=ws, result=res, before=before, out=Path(target) if target else None)
                ok_tool = tool_ok(res)
                try:
                    accepted, why = task.accept(ctx) if (ok_tool or task.tool in ("read", "outline")) else (False, "tool failed")
                except Exception as e:  # noqa: BLE001
                    accepted, why = False, f"acceptance error: {type(e).__name__}: {e}"
                real = s._count_tokens(params_text) + s._count_tokens(res)
                base = base_cost(s, task, before, res)
                rec = {"kind": "call", "label": args.label, "idx": idx, "task": task.id, "tool": task.tool, "rep": rep,
                       "secs": round(dt, 2), "tool_ok": ok_tool, "accepted": accepted, "why": why,
                       "param_tokens": s._count_tokens(params_text), "result_tokens": s._count_tokens(res),
                       "real": real, "base": base, "infra_retries": infra_retries, "result_head": res[:240]}
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{task.id:24s} rep{rep} {dt:6.1f}s ok={ok_tool!s:5} accepted={accepted!s:5} real={real:5d} base={base:5d} {why[:60]}", flush=True)
                shutil.rmtree(ws, ignore_errors=True)
    print(f"results -> {out}")


# ------------------------------------------------------------------ report
def report(args) -> None:
    rows = [json.loads(l) for l in (RESULTS / f"{args.label}.jsonl").read_text().splitlines()]
    meta = [r for r in rows if r["kind"] == "meta"][-1]
    calls = [r for r in rows if r["kind"] == "call"]
    by_task: dict[str, list[dict]] = {}
    for r in calls:
        by_task.setdefault(r["task"], []).append(r)
    order = sorted(by_task, key=lambda t: by_task[t][0]["idx"])
    n = len(order)
    tpt = args.turns_per_task
    schema = meta["schema_tokens"]

    L = [f"# Benchmark `{args.label}`", "",
         f"Model `{meta['model']}` ({meta['provider']}), server rev `{meta['rev']}`, git HEAD `{meta['git_head']}`, "
         f"{meta['reps']} repetitions, schema {schema} token.", "",
         "| Task | Tool | Success | Mean s | real | base | cost_with | cost_without |", "|---|---|---|---|---|---|---|---|"]
    tot_with = tot_without = cum_with = cum_without = 0.0
    tool_acc: dict[str, list[float]] = {}
    for i, t in enumerate(order):
        rs = by_task[t]
        succ = statistics.mean(1.0 if r["accepted"] else 0.0 for r in rs)
        real = statistics.mean(r["real"] for r in rs)
        base = statistics.mean(r["base"] for r in rs)
        cw = statistics.mean(r["real"] if r["accepted"] else r["real"] + r["base"] for r in rs)
        turns_after = (n - i - 1) * tpt
        tot_with += cw; tot_without += base
        cum_with += cw * turns_after; cum_without += base * turns_after
        tool_acc.setdefault(rs[0]["tool"], []).append(succ)
        L.append(f"| {t} | {rs[0]['tool']} | {succ:.0%} | {statistics.mean(r['secs'] for r in rs):.1f} | {real:.0f} | {base:.0f} | {cw:.0f} | {base:.0f} |")

    session_turns = n * tpt
    w, wo = tot_with + schema + CACHE_READ_WEIGHT * (cum_with + schema * session_turns), tot_without + CACHE_READ_WEIGHT * cum_without
    w_ns = tot_with + CACHE_READ_WEIGHT * cum_with
    small = [t for t in order if statistics.mean(r["base"] for r in by_task[t]) <= 10000]
    sw = swo = 0.0
    for i, t in enumerate(small):
        rs = by_task[t]
        ta = (len(small) - i - 1) * tpt
        cw = statistics.mean(r["real"] if r["accepted"] else r["real"] + r["base"] for r in rs)
        b = statistics.mean(r["base"] for r in rs)
        sw += cw * (1 + CACHE_READ_WEIGHT * ta); swo += b * (1 + CACHE_READ_WEIGHT * ta)
    sw += schema * (1 + CACHE_READ_WEIGHT * len(small) * tpt)
    sens = 1 - sw / swo if swo else float("nan")
    L += ["", "## Success by tool", "", "| Tool | Tasks | Mean success |", "|---|---|---|"]
    for tool, v in tool_acc.items():
        L.append(f"| {tool} | {len(v)} | {statistics.mean(v):.0%} |")
    L += ["", "## Session saving (reference session = all tasks once, in order)", "",
          f"- cost without local-mcp: **{wo:.0f}** token-equivalents",
          f"- cost with local-mcp (schemas, retries, failures included): **{w:.0f}**",
          f"- **net saving: {1 - w / wo:+.1%}** (target: >= +25%)",
          f"- same without the schema cost: {1 - w_ns / wo:+.1%}",
          f"- first-pass only (no cache re-reads): with {tot_with + schema:.0f} vs without {tot_without:.0f}"
          f" -> {1 - (tot_with + schema) / tot_without:+.1%}",
          f"- overall acceptance rate: {statistics.mean(1.0 if r['accepted'] else 0.0 for r in calls):.0%};"
          f" tool-reported failures: {sum(1 for r in calls if not r['tool_ok'])}/{len(calls)}",
          f"- sensitivity, excluding tasks whose built-in cost exceeds 10k tokens (server.py fixtures): {sens:+.1%}",
          f"- total local time: {sum(r['secs'] for r in calls):.0f} s", ""]
    text = "\n".join(L)
    (RESULTS / f"{args.label}.md").write_text(text)
    print(text)


def main() -> None:
    logging.disable(logging.INFO)          # httpx logs every request at INFO
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--config")
    r.add_argument("--rev")
    r.add_argument("--reps", type=int, default=5)
    r.add_argument("--tasks")
    p = sub.add_parser("report")
    p.add_argument("--label", required=True)
    p.add_argument("--turns-per-task", type=int, default=2)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)


if __name__ == "__main__":
    main()
