#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mcp[cli]>=1.0.0,<2.0.0",
#   "httpx>=0.27.0",
#   "tree-sitter>=0.21",
#   "tree-sitter-java>=0.21",
# ]
# ///
"""
Local MCP Server: routes implementation work to local Ollama models.

The goal is to save Claude tokens: file contents are read, edited, and written
back entirely on the server side, so they almost never round-trip through
Claude's context. Claude only sees a short summary or a guard-rail rejection.

Tools (in order of token-efficiency):
  local_outline(files)             -> deterministic API skeleton, NO model call
  local_edit(files, instruction)   -> modifies existing files in place
  local_write(path, instruction)   -> creates a new file from scratch
  local_read(files, instruction)   -> analyzes files, returns text (map-reduce if large)

Single-model architecture:
  All Ollama-backed tools call one configured model (default gemma4:12b). The
  model is kept resident with keep_alive=-1, but that only holds while num_ctx
  stays constant: a different num_ctx makes Ollama reload the model (~5 s). For
  that reason every call uses one shared num_ctx (see NUM_CTX); num_predict and
  temperature are runtime params and can vary per call without a reload.

Notes:
  - Deletion and rename are intentionally NOT tools: they involve no file body,
    so they save no Claude tokens and would only add tool-schema overhead. Use
    the built-in tools or Bash for those.
  - Instructions are passed as written by default. With "translate": true,
    non-English instructions are translated to English at the boundary by
    _normalize_instruction(). The system prompt is English-only; the removal
    guard also knows Italian words.

Target OS: Windows 10. All file I/O is Windows-correct: CRLF preservation,
case-insensitive path normalization, locked-file detection, atomic rename via
same-directory temp file + os.replace.
"""
from __future__ import annotations

import ast
import json
import logging
import os
import re
import tempfile
import threading
import time
import concurrent.futures
from logging.handlers import RotatingFileHandler
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

# tree-sitter is optional: when present it lets local_read / local_outline
# extract Java structure deterministically with no model call (Task-023). If it
# is missing the server still runs; the structural paths fall back gracefully.
try:
    import tree_sitter_java as _tsjava
    from tree_sitter import Language as _TSLanguage, Parser as _TSParser

    _JAVA_LANGUAGE = _TSLanguage(_tsjava.language())
    try:
        _JAVA_PARSER = _TSParser(_JAVA_LANGUAGE)   # tree-sitter >= 0.22
    except TypeError:                              # older API
        _JAVA_PARSER = _TSParser()
        _JAVA_PARSER.set_language(_JAVA_LANGUAGE)
except Exception:
    _JAVA_PARSER = None

mcp = FastMCP("local-mcp")

# ---------------------------------------------------------------------------
# Opt-in debug logging (Task-008). Off by default and fully silent: a single
# NullHandler, nothing written to disk, nothing on stdout/stderr (stdout carries
# the MCP protocol and must never be touched). Enable with LOCAL_MCP_DEBUG=1 (or
# "log_level": "DEBUG" in model-config.json); output then goes to a rotating
# local-mcp.log next to this file. File bodies are only ever logged here, so
# normal operation stays quiet and private.
# ---------------------------------------------------------------------------
_log = logging.getLogger("local-mcp")
_log.propagate = False
_log.addHandler(logging.NullHandler())
_log.setLevel(logging.WARNING)


def _enable_debug_logging() -> None:
    """Attach a rotating file handler at DEBUG. Idempotent."""
    if any(isinstance(h, RotatingFileHandler) for h in _log.handlers):
        return
    logfile = Path(__file__).resolve().parent / "local-mcp.log"
    handler = RotatingFileHandler(
        logfile, maxBytes=1_000_000, backupCount=2, encoding="utf-8", delay=True
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _log.addHandler(handler)
    _log.setLevel(logging.DEBUG)


def _bound(text: str, limit: int = 2000) -> str:
    """Bound a value for logging so the log file cannot blow up."""
    text = str(text)
    return text if len(text) <= limit else f"{text[:limit]}... [+{len(text) - limit} chars]"


# Env var can enable debug BEFORE the config is read, so a malformed config file
# is itself logged. The config's log_level is honored too, just after load.
if os.environ.get("LOCAL_MCP_DEBUG", "").strip().lower() in ("1", "true", "yes", "on"):
    _enable_debug_logging()

# ---------------------------------------------------------------------------
# Model configuration; loaded from model-config.json (optional).
# See configs/ for ready-to-use templates.
# ---------------------------------------------------------------------------
_CONFIG_DEFAULTS: dict = {
    # Provider: "ollama" (default, local), "tensorfold" (local TensorFold native
    # server, OpenAI-compat) or "openrouter" (remote, OpenAI-compat).
    "provider": "ollama",
    "model": "gemma4:e4b",
    # TensorFold-specific (ignored unless provider="tensorfold"). Start the server
    # first, e.g. D:\github\TensorFold\scripts\start-gemma12b.ps1 (model name gemma12b).
    # Keep num_ctx equal to the server's --context.
    "tensorfold_url": "http://127.0.0.1:8080/v1/chat/completions",
    "tensorfold_extra_body": {},
    # Bearer token for a TensorFold server started with an API key (the AI Box
    # appliance does). Empty = no Authorization header (local server without key).
    # Keep it in model-config.json only: that file is git-ignored.
    "tensorfold_api_key": "",
    # Ollama-specific
    "ollama_url": "http://localhost:11434/api/chat",
    # OpenRouter-specific (ignored when provider="ollama")
    "openrouter_url": "https://openrouter.ai/api/v1/chat/completions",
    "openrouter_referer": "https://claude.ai/code",
    "openrouter_title": "local-mcp",
    "openrouter_extra_body": {},
    # Context window. ONE value for every Ollama call on purpose: changing
    # num_ctx between calls forces Ollama to reload the model (~5 s) and defeats
    # keep_alive, so snippet/translate no longer use smaller contexts. (Task-022)
    "num_ctx": 32768,
    # Max output tokens per call type. num_predict is a runtime parameter; it
    # does NOT trigger a reload, so it can vary freely. read_num_predict bounds
    # local_read: its output is the only cost that tool pays back into Claude's
    # context, so it must not run away. (Task-014)
    "read_num_predict": 1024,
    "snippet_num_predict": 1024,
    "translate_num_predict": 512,
    # Translate non-English instructions to English with the local model first.
    # Measured on Gemma 4 12B (TensorFold, 36 tasks in Italian): same pass count
    # with and without it (33/36), 9% slower with it, and it once rewrote a
    # literal to insert (' carico -> 'carico). The guards read Italian too.
    # Off by default; set true for a model that follows non-English poorly.
    "translate": False,
    # Sampling. temperature 0 keeps full-file regeneration deterministic and
    # format-clean; read_temperature adds a little fluency for analysis output.
    # repeat_penalty 1.0 disables the penalty (code legitimately repeats tokens,
    # which matters for verbose languages like Java). top_p/top_k/seed/num_gpu
    # are optional: when null the model's own default applies. (Task-018)
    "temperature": 0,
    "read_temperature": 0.2,
    "repeat_penalty": 1.0,
    "top_p": None,
    "top_k": None,
    "seed": None,
    "num_gpu": None,
    # Reasoning ("thinking") toggle for thinking-capable models (e.g. gemma4,
    # qwen3). These tools want the answer, not the chain-of-thought: when thinking
    # is on, the model spends its num_predict budget emitting a `thinking` stream
    # and can hit the token cap (done_reason="length") before producing ANY
    # `message.content`, which _stream_ollama then returns as "". Forcing it off
    # keeps the whole budget for the answer. Ollama ignores this key for models
    # that do not support thinking, so it is safe to always send. (Task-025)
    "think": False,
    "timeout": 1200,
    # Seconds to wait in the single-worker FIFO queue before giving up. Bounds
    # ONLY the wait to start, not generation; once a call begins streaming,
    # the per-chunk `timeout` above governs it. (Task-004)
    #
    # null (default) => derive it from `timeout`: a queued call must outwait the
    # calls ahead of it, so the queue wait is QUEUE_TIMEOUT_FACTOR x `timeout`
    # (room for several parallel calls to drain one-by-one). A standalone number
    # could sit BELOW `timeout`, letting a queued call give up before a single
    # call ahead can even finish; an explicit value below `timeout` is raised to
    # `timeout` for the same reason. The per-chunk `timeout` is the real stall
    # guard, so a generous queue wait is safe. (Task-026)
    "queue_timeout": None,
    # "WARNING" (default, silent) or "DEBUG" to trace to local-mcp.log. The
    # LOCAL_MCP_DEBUG=1 env var does the same and applies even before this file
    # is read. (Task-008)
    "log_level": "WARNING",
}

# A queued call must be willing to wait for the calls ahead of it to drain on the
# single GPU worker; one call is bounded by `timeout`, so the queue wait is a
# multiple of it. 4x leaves room for a handful of parallel calls (Claude Code
# fires tool calls in parallel) without rejecting work that would still be served
# shortly. (Task-026)
_QUEUE_TIMEOUT_FACTOR = 4


def _load_model_config() -> dict:
    """Load model-config.json from the same directory as server.py.

    Missing file or missing keys fall back to _CONFIG_DEFAULTS.
    """
    config_path = Path(__file__).resolve().parent / "model-config.json"
    cfg = dict(_CONFIG_DEFAULTS)
    user_cfg: dict = {}
    if config_path.is_file():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                user_cfg = loaded
                for key in _CONFIG_DEFAULTS:
                    if key in user_cfg:
                        cfg[key] = user_cfg[key]
                # Backward compat: older configs used edit_ctx (plus
                # snippet_ctx/translate_ctx). Map edit_ctx onto the unified
                # num_ctx; the smaller per-task contexts are intentionally
                # dropped because varying num_ctx reloads the model (Task-022).
                if "num_ctx" not in user_cfg and "edit_ctx" in user_cfg:
                    cfg["num_ctx"] = user_cfg["edit_ctx"]
        except (json.JSONDecodeError, OSError) as e:
            # Use defaults, but leave a trace (visible only when debug is on).
            _log.warning("malformed model-config.json (%s); using defaults", e)
    # Keep the queue wait aligned with the per-call timeout (Task-026). Derive it
    # when unset; if set explicitly but below one full call, raise it so a queued
    # call never gives up before a single call ahead of it can finish.
    if user_cfg.get("queue_timeout") is None:
        cfg["queue_timeout"] = cfg["timeout"] * _QUEUE_TIMEOUT_FACTOR
    elif cfg["queue_timeout"] < cfg["timeout"]:
        _log.warning(
            "queue_timeout (%s) is below timeout (%s); raising it to timeout so a "
            "queued call is not rejected before a single call ahead can finish.",
            cfg["queue_timeout"], cfg["timeout"],
        )
        cfg["queue_timeout"] = cfg["timeout"]
    return cfg


_cfg = _load_model_config()

# The config can enable debug too (env var already handled above).
if str(_cfg.get("log_level", "")).upper() == "DEBUG":
    _enable_debug_logging()

PROVIDER: str              = _cfg["provider"]
MODEL: str                 = _cfg["model"]
OLLAMA_URL: str            = _cfg["ollama_url"]
TENSORFOLD_URL: str        = _cfg["tensorfold_url"]
TENSORFOLD_EXTRA_BODY: dict = _cfg["tensorfold_extra_body"]
TENSORFOLD_API_KEY: str    = str(_cfg["tensorfold_api_key"] or "").strip()
OPENROUTER_URL: str        = _cfg["openrouter_url"]
OPENROUTER_REFERER: str    = _cfg["openrouter_referer"]
OPENROUTER_TITLE: str      = _cfg["openrouter_title"]
OPENROUTER_EXTRA_BODY: dict = _cfg["openrouter_extra_body"]
NUM_CTX: int               = _cfg["num_ctx"]
READ_NUM_PREDICT: int      = _cfg["read_num_predict"]
SNIPPET_NUM_PREDICT: int   = _cfg["snippet_num_predict"]
TRANSLATE_NUM_PREDICT: int = _cfg["translate_num_predict"]
TRANSLATE: bool            = bool(_cfg["translate"])
TEMPERATURE                = _cfg["temperature"]
READ_TEMPERATURE           = _cfg["read_temperature"]
REPEAT_PENALTY             = _cfg["repeat_penalty"]
TOP_P                      = _cfg["top_p"]
TOP_K                      = _cfg["top_k"]
SEED                       = _cfg["seed"]
NUM_GPU                    = _cfg["num_gpu"]
THINK                      = _cfg["think"]
TIMEOUT: int               = _cfg["timeout"]
QUEUE_TIMEOUT: int         = _cfg["queue_timeout"]

if PROVIDER == "openrouter":
    _OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
    if not _OPENROUTER_API_KEY:
        raise RuntimeError(
            "provider=openrouter requires the OPENROUTER_API_KEY environment variable. "
            'Set it before starting the server: $env:OPENROUTER_API_KEY = "sk-or-..."'
        )
else:
    _OPENROUTER_API_KEY = ""

# One GPU, one request at a time. Requests are queued FIFO by a single-worker
# executor so parallel agents wait rather than fail. _call_openrouter does not
# need this because it is a remote endpoint with no GPU contention.
_OLLAMA_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)

# Qwen3-specific: /no_think suppresses the reasoning chain, and a defensive
# stripper catches any <think> tags that leak through.
_IS_QWEN3: bool = "qwen3" in MODEL.lower()

# ---------------------------------------------------------------------------
# Guard-rail constants (tune freely)
# ---------------------------------------------------------------------------
# Reject a file edit if new size < SHRINK_RATIO * old size AND the instruction
# does not contain a removal keyword.
SHRINK_RATIO = 0.5

# English, plus Italian roots for untranslated instructions (translation is off
# by default; with "translate": true, _normalize_instruction() turns other
# languages into English first).
REMOVAL_KEYWORDS = (
    "delete", "remove", "strip", "drop", "clear", "empty", "shrink",
    "erase", "purge", "discard",
    # Italian, for instructions that are not translated
    "elimin", "rimuov", "rimozion", "cancell", "togli", "svuot", "scart",
)

# Patterns that indicate the caller wants the file echoed verbatim rather than
# analyzed. local_read is an analysis tool; verbatim retrieval belongs to the
# built-in Read tool. Checked after language normalization so translation is
# already in English.
_RETRIEVAL_RE = re.compile(
    r"\b(verbatim|word[\s\-]for[\s\-]word|every\s+line"
    r"|full\s+content|entire\s+content|complete\s+content"
    r"|exact\s+content|in\s+its\s+entirety"
    r"|testualmente|parola\s+per\s+parola|riga\s+per\s+riga|integralmente"
    r"|per\s+intero|contenuto\s+completo|tutto\s+il\s+contenuto)\b",
    re.IGNORECASE,
)

# Lazy-output markers; matched as WHOLE TRIMMED LINES, and only flagged when
# the same line was NOT already present in the original file. Whole-line +
# delta-against-original keeps false positives near zero.
TRUNCATION_MARKERS = (
    "... rest of file unchanged",
    "... rest of the file unchanged",
    "... rest of code unchanged",
    "// ... existing code ...",
    "// ... rest of code ...",
    "// ... rest of file ...",
    "/* ... existing code ... */",
    "# ... existing code ...",
    "# (unchanged)",
    "# rest of file unchanged",
    "<TRUNCATED>",
    "[TRUNCATED]",
)

# Extensions for which the bracket-delta guard runs.
BRACKET_CHECK_EXTS = {
    ".py", ".java", ".js", ".ts", ".tsx", ".jsx",
    ".go", ".rs", ".c", ".cpp", ".h", ".hpp", ".json",
}

# Max chars of raw model output to echo back when parsing fails even after
# retry. Kept small: Claude rarely reconstructs the fix from the raw dump, it
# just retries, so the extra context is mostly wasted. (Task-015)
PARSE_FAIL_ECHO_LIMIT = 200

# ---------------------------------------------------------------------------
# Java/Kotlin guard data (Task-020). Java and Spring are a top use-case and are
# exactly where a 12B model omits boilerplate or breaks the package/filename
# contract; these are catchable deterministically with no model call.
# ---------------------------------------------------------------------------
_JAVA_EXTS = {".java", ".kt"}

# Canonical "I omitted real code here" comment phrases. A new line is flagged
# only when, after stripping comment delimiters and filler (dots, parens, the
# article "the"), it reduces to one of these AND it was not already present in
# the original. The normalization keeps this conservative: only pure placeholder
# comments match, not comments that merely contain one of these words.
_JAVA_PLACEHOLDER_PHRASES = frozenset({
    "getters and setters", "getter and setter", "getters setters",
    "rest of class", "rest of file", "rest of code", "rest of method",
    "other methods", "other methods unchanged", "other fields",
    "other members", "other code",
    "existing methods", "existing code", "existing fields", "existing members",
    "remaining methods", "remaining fields", "remaining code",
    "constructors omitted", "constructor omitted", "methods omitted",
    "fields omitted", "imports omitted", "body omitted",
    "unchanged", "no change", "no changes",
})

_JAVA_COMMENT_PREFIX_RE = re.compile(r"^\s*(?://+|/\*+|\*+|#)")
_JAVA_COMMENT_OPEN_RE = re.compile(r"^\s*(?://+|/\*+|\*+|#)\s*")
_JAVA_COMMENT_CLOSE_RE = re.compile(r"\s*\*/\s*$")

# Source roots under which a file's package must mirror its directory layout.
_JAVA_SOURCE_ROOTS = (
    ("src", "main", "java"), ("src", "test", "java"),
    ("src", "main", "kotlin"), ("src", "test", "kotlin"),
)

# Kotlin omits the trailing semicolon, so it is optional here.
_PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)\s*;?", re.MULTILINE)
_PUBLIC_TYPE_RE = re.compile(
    r"\bpublic\s+(?:final\s+|abstract\s+|sealed\s+|non-sealed\s+|strictfp\s+)*"
    r"(?:class|interface|enum|record|@interface)\s+(\w+)"
)
_IMPORT_LINE_RE = re.compile(r"^\s*import\s+", re.MULTILINE)


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------
# Ollama sometimes 500s briefly while loading a cold model; retry once. (Task-009)
_OLLAMA_LOAD_RETRY_BACKOFF = 1.5


def _map_ollama_error(model: str, exc: Exception) -> str:
    """Turn a known Ollama failure into a one-line, actionable message. (Task-009)

    The not-set-up-correctly cases (Ollama down, model not pulled) are the most
    common first-run failures for this server, so they get a clear fix instead of
    a raw httpx string.
    """
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
        return (
            f"Ollama is not reachable at {OLLAMA_URL}. Is it running? "
            "Start Ollama, or fix 'ollama_url' in model-config.json."
        )
    if isinstance(exc, httpx.HTTPStatusError):
        resp = exc.response
        try:
            resp.read()
            body = resp.text
        except Exception:
            body = ""
        code = resp.status_code
        if code == 404:
            return (
                f"Model '{model}' is not available in Ollama (HTTP 404). "
                f"Pull it first: ollama pull {model}"
            )
        return f"Ollama returned HTTP {code}: {body[:300] or exc}"
    return f"Ollama call failed: {exc}"


class _Reply(str):
    """Model text that also says whether it stopped at the token limit."""
    truncated: bool = False


def _reply(text: str, truncated: bool) -> str:
    r = _Reply(text)
    r.truncated = truncated
    return r


def _was_truncated(text: str) -> bool:
    return bool(getattr(text, "truncated", False))


def _stream_ollama(payload: dict) -> str:
    """One streaming request to Ollama. Raises httpx errors; caller maps them."""
    chunks: list[str] = []
    saw_thinking = False
    done_reason: str | None = None
    with httpx.stream("POST", OLLAMA_URL, json=payload, timeout=TIMEOUT) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = data.get("message", {})
            content = message.get("content", "")
            if content:
                chunks.append(content)
            if message.get("thinking"):
                saw_thinking = True
            if data.get("done", False):
                done_reason = data.get("done_reason")
                break
    out = "".join(chunks)
    # A thinking-capable model can burn the whole num_predict budget on its
    # `thinking` stream and stop (done_reason="length") before emitting any
    # answer, leaving content empty. Surface that instead of returning "".
    # The fix is to keep thinking off (THINK=False) or raise num_predict. (Task-025)
    if not out and saw_thinking:
        raise httpx.HTTPError(
            "Model produced only reasoning ('thinking') and no answer before the "
            f"output budget ran out (done_reason={done_reason!r}). Set \"think\": "
            "false in model-config.json (or raise *_num_predict)."
        )
    return _reply(out, done_reason == "length")


def _call_ollama_impl(
    model: str,
    messages: list[dict],
    system: str | None,
    num_ctx: int | None,
    num_predict: int | None,
    temperature: float | None,
) -> str:
    """HTTP call to Ollama. Runs inside the single-worker executor."""
    options: dict = {"num_ctx": num_ctx if num_ctx is not None else NUM_CTX}
    if num_predict is not None:
        options["num_predict"] = num_predict
    # Sampling knobs (Task-018). temperature is per-call; the rest are global.
    # Only emit a key when it is set so the model's own default applies when null.
    if temperature is not None:
        options["temperature"] = temperature
    if REPEAT_PENALTY is not None:
        options["repeat_penalty"] = REPEAT_PENALTY
    if TOP_P is not None:
        options["top_p"] = TOP_P
    if TOP_K is not None:
        options["top_k"] = TOP_K
    if SEED is not None:
        options["seed"] = SEED
    if NUM_GPU is not None:
        options["num_gpu"] = NUM_GPU
    # Ollama's /api/chat IGNORES a top-level "system" field; the system prompt
    # must be a role:"system" message. Prepend it here. (Task-001)
    chat_messages = messages
    if system:
        chat_messages = [{"role": "system", "content": system}] + list(messages)
    payload: dict = {
        "model": model,
        "messages": chat_messages,
        "stream": True,
        # Keep the model resident. This only holds while num_ctx is constant
        # across calls; a different num_ctx forces a reload (~5 s), so every
        # call uses one shared NUM_CTX. (Task-022)
        "keep_alive": -1,
        # Disable the model's reasoning phase so num_predict is spent on the
        # answer, not a `thinking` stream (see THINK config). (Task-025)
        "think": THINK,
        "options": options,
    }
    # Streaming: timeout applies per-chunk, not to the whole response (avoids
    # false timeouts on large outputs). Connection/HTTP failures are mapped to
    # actionable messages; a transient 500 (cold-model load) is retried once. The
    # happy path runs the request once with no added latency. (Task-009)
    for attempt in range(2):
        try:
            return _stream_ollama(payload)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 500 and attempt == 0:
                time.sleep(_OLLAMA_LOAD_RETRY_BACKOFF)
                continue
            raise httpx.HTTPError(_map_ollama_error(model, e)) from e
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise httpx.HTTPError(_map_ollama_error(model, e)) from e
    # Unreachable: the loop either returns or raises.
    raise httpx.HTTPError(f"Ollama call to '{model}' failed after a load retry.")


def _call_ollama(
    model: str,
    messages: list[dict],
    system: str | None = None,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    temperature: float | None = None,
) -> str:
    """Submit an Ollama call to the single-worker queue and wait for the result.

    Parallel callers (e.g. agents) are queued FIFO and processed sequentially.
    QUEUE_TIMEOUT bounds ONLY the time spent waiting to start, not generation:
    once a call begins streaming, execution is governed by the per-chunk httpx
    timeout (TIMEOUT) inside _call_ollama_impl, so a long but healthy generation
    is never killed by a wall-clock cap. (Task-004)
    """
    started = threading.Event()

    def _job() -> str:
        started.set()  # set the moment the worker picks this up, before the HTTP call
        return _call_ollama_impl(
            model, messages, system, num_ctx, num_predict, temperature
        )

    future = _OLLAMA_EXECUTOR.submit(_job)
    if not started.wait(timeout=QUEUE_TIMEOUT):
        # Still queued behind other work after QUEUE_TIMEOUT; it has not begun.
        future.cancel()
        raise httpx.HTTPError(
            f"Ollama busy: still queued after {QUEUE_TIMEOUT} s behind other "
            "local-model calls. Try again shortly."
        )
    # Started: wait for completion with no wall-clock cap. A genuinely stalled
    # GPU is caught by the per-chunk streaming timeout in _call_ollama_impl.
    return future.result()


def _call_openrouter(
    model: str,
    messages: list[dict],
    system: str | None = None,
    num_ctx: int | None = None,       # accepted but ignored; OpenRouter decides context
    num_predict: int | None = None,   # -> max_tokens
    temperature: float | None = None,
) -> str:
    """Call an OpenAI-compatible remote endpoint (OpenRouter), non-streaming."""
    full_messages: list[dict] = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    payload: dict = {
        "model": model,
        "messages": full_messages,
        "stream": False,
    }
    if num_predict is not None:
        payload["max_tokens"] = num_predict
    if temperature is not None:
        payload["temperature"] = temperature
    if OPENROUTER_EXTRA_BODY:
        payload.update(OPENROUTER_EXTRA_BODY)

    headers = {
        "Authorization": f"Bearer {_OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": OPENROUTER_REFERER,
        "X-Title": OPENROUTER_TITLE,
    }

    try:
        resp = httpx.post(
            OPENROUTER_URL, json=payload, headers=headers, timeout=TIMEOUT
        )
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        body = e.response.text[:400]
        hint = ""
        if e.response.status_code in (401, 403):
            hint = " Check the OPENROUTER_API_KEY environment variable."
        elif e.response.status_code == 404:
            hint = f" Is the model slug '{model}' correct?"
        raise httpx.HTTPError(
            f"OpenRouter returned {e.response.status_code}: {body}{hint}"
        ) from e
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        raise httpx.HTTPError(
            f"OpenRouter is not reachable at {OPENROUTER_URL} ({e})."
        ) from e

    try:
        data = resp.json()
    except Exception as e:
        raise httpx.HTTPError(f"OpenRouter response is not valid JSON: {e}") from e

    choices = data.get("choices") or []
    if not choices:
        raise httpx.HTTPError(
            f"OpenRouter returned no choices. Response: {resp.text[:400]}"
        )
    return _reply(choices[0].get("message", {}).get("content") or "",
                  choices[0].get("finish_reason") == "length")


# ---------------------------------------------------------------------------
# TensorFold client (provider="tensorfold")
# ---------------------------------------------------------------------------
# TensorFold's native server speaks OpenAI /v1/chat/completions on this machine:
# no API key, one GPU (so calls are queued FIFO like Ollama's), and a few
# Gemma 4 quirks handled below.
_TF_CLIENT: httpx.Client | None = None


_TF_DOWN_SECS = 60.0
_TF_DOWN_UNTIL = 0.0


def _tf_post(url: str, json: dict | None = None, timeout: float | None = None) -> httpx.Response:
    """POST to the TensorFold server over one kept-alive connection. Measured on
    Windows: a new connection per request costs ~10 ms, a kept one ~1 ms (and a
    'localhost' URL ~2 s per request, so tensorfold_url should say 127.0.0.1)."""
    global _TF_CLIENT, _TF_DOWN_UNTIL
    left = _TF_DOWN_UNTIL - time.monotonic()
    if left > 0:
        # Fail fast: a backend that just refused or dropped a connection is not
        # asked again for _TF_DOWN_SECS (a crash restart takes about that long).
        raise httpx.ConnectError(f"backend marked down for {int(left)} more s (last connection failed)")
    if _TF_CLIENT is None:
        headers = {"Authorization": f"Bearer {TENSORFOLD_API_KEY}"} if TENSORFOLD_API_KEY else None
        _TF_CLIENT = httpx.Client(headers=headers)
    try:
        return _TF_CLIENT.post(url, json=json, timeout=timeout)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError) as e:
        _TF_DOWN_UNTIL = time.monotonic() + _TF_DOWN_SECS
        if isinstance(e, httpx.RemoteProtocolError):
            raise httpx.ConnectError(f"connection dropped by the backend ({e})") from e
        raise


_TF_EMPTY_THOUGHT_RE = re.compile(r"<\|channel>thought\n?<channel\|>")
# Gemma 4 writes its channel token where the «file» delimiters belong, e.g.
#   <|channel>::file path="P"\n ...content... \n<|channel>/file
# or, with several files, an opener right after the previous body and a bare
# <|channel> at the end (measured on TensorFold, gemma-4-12B MLX 4-bit: greedy
# edit calls do this every time; its first-token distribution puts the channel
# token at 23-100 % on these prompts). Rebuild proper «file» blocks from the
# openers so the strict parser sees what it expects.
# Openers only count at the start of a line, so a file whose own text contains
# «file path=...» strings (e.g. local-mcp's tests) is not split.
_TF_OPEN_RE = re.compile(r'^(?:«|<\|channel>[:/]*)file path="([^"]+)"»?\n?', re.MULTILINE)
# Closers seen: «/file», <|channel>, <|channel>/file, <|channel>:file, and a bare
# /file line (the channel token itself was not printed).
_TF_CLOSE_RE = re.compile(r"(?:(?:\s*(?:«/file»|<\|channel>[:/\w»]{0,10}))+|\n[:/]+file»?)\s*$")
# The same token can also loop forever (after a correct body, or from the first
# token). Greedy decoding never leaves such a loop, so stop at the second repeat.
_TF_LOOP_STOPS = [
    "<|channel>:\n<|channel>",
    "<|channel>thought\n<|channel>",
    "<channel|><|channel>thought\n<channel|><|channel>",
    # search/replace loop: the edit opener twice in a row (never in a sane reply)
    '»\n<|channel>edit path=',
]
_TF_JUNK_RE = re.compile(r"<\|channel>\S*|<channel\|>")


def _tensorfold_degenerate(text: str) -> bool:
    """True when nothing is left of a reply once channel tokens are removed."""
    return not _TF_JUNK_RE.sub("", text).strip(" \n:/")


def _tensorfold_clean(text: str) -> str:
    """Undo Gemma 4 channel-token leaks in a TensorFold reply."""
    text = _TF_EMPTY_THOUGHT_RE.sub("", text)
    if "<|channel>" not in text:
        return text
    opens = list(_TF_OPEN_RE.finditer(text))
    if not opens:
        return text
    parts = []
    for i, m in enumerate(opens):
        end = opens[i + 1].start() if i + 1 < len(opens) else len(text)
        body = _TF_CLOSE_RE.sub("", text[m.end():end]).strip("\n")
        parts.append(f'«file path="{m.group(1)}"»\n{body}\n«/file»')
    return "\n".join(parts)


def _call_tensorfold_impl(
    model: str,
    messages: list[dict],
    system: str | None,
    num_predict: int | None,
    temperature: float | None,
    prefill: str | None = None,
) -> str:
    """One non-streaming request to the TensorFold server (runs in the executor).

    With `prefill`, the reply is forced to start with that text: the chat is
    rendered to token ids by the server's own template (/tokenize), the prefill's
    ids are appended, and /v1/completions continues from there. This is how
    «file» replies avoid Gemma 4's <|channel> first token (measured: the plain
    chat call returned nothing, the prefilled one the correct file).
    """
    full_messages: list[dict] = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)
    template_kwargs = {"enable_thinking": bool(THINK)}
    payload: dict = {
        "model": model,
        "messages": full_messages,
        "stream": False,
        # Same intent as Ollama's think flag: spend the budget on the answer.
        "chat_template_kwargs": template_kwargs,
        "stop": _TF_LOOP_STOPS,
    }
    url = TENSORFOLD_URL
    if prefill and not THINK:
        base = TENSORFOLD_URL.split("/v1/", 1)[0]
        try:
            prompt_ids = _tf_post(f"{base}/tokenize", timeout=TIMEOUT, json={
                "messages": full_messages, "chat_template_kwargs": template_kwargs,
                "add_generation_prompt": True}).raise_for_status().json()["tokens"]
            prefill_ids = _tf_post(f"{base}/tokenize", timeout=TIMEOUT, json={
                "prompt": prefill, "add_special_tokens": False}).raise_for_status().json()["tokens"]
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise httpx.HTTPError(
                f"TensorFold is not reachable at {base} ({e}). Start it first; retrying "
                "is skipped for about a minute: use the built-in tools meanwhile."
            ) from e
        payload = {"model": model, "prompt": prompt_ids + prefill_ids,
                   "stream": False, "stop": _TF_LOOP_STOPS}
        url = f"{base}/v1/completions"
    else:
        prefill = None
    if num_predict is not None:
        payload["max_tokens"] = num_predict
    if temperature is not None:
        payload["temperature"] = temperature
    for key, value in (("top_p", TOP_P), ("top_k", TOP_K), ("seed", SEED)):
        if value is not None:
            payload[key] = value
    if TENSORFOLD_EXTRA_BODY:
        payload.update(TENSORFOLD_EXTRA_BODY)

    try:
        resp = _tf_post(url, json=payload, timeout=TIMEOUT)
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        body = e.response.text[:400]
        hint = ""
        if e.response.status_code == 400 and "context" in body.lower():
            hint = f" The prompt does not fit the server's --context (num_ctx={NUM_CTX})."
        elif e.response.status_code == 404:
            hint = f" Is the model name '{model}' the server's --name?"
        raise httpx.HTTPError(
            f"TensorFold returned {e.response.status_code}: {body}{hint}"
        ) from e
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        raise httpx.HTTPError(
            f"TensorFold is not reachable at {TENSORFOLD_URL} ({e}). Start it first "
            "(or fix 'tensorfold_url' in model-config.json). Retrying is skipped "
            "for about a minute: use the built-in tools meanwhile."
        ) from e

    try:
        data = resp.json()
    except Exception as e:
        raise httpx.HTTPError(f"TensorFold response is not valid JSON: {e}") from e
    choices = data.get("choices") or []
    if not choices:
        raise httpx.HTTPError(f"TensorFold returned no choices. Response: {resp.text[:400]}")
    if prefill:
        raw = prefill + (choices[0].get("text") or "")
        # The completions route prints end tokens as text; the chat route drops them.
        raw = re.sub(r"(?:<turn\|>|<eos>)\s*$", "", raw)
    else:
        raw = choices[0].get("message", {}).get("content") or ""
    # A reply that is only channel tokens is a greedy loop from the first token.
    # Neither sampling (0.7) nor thinking on got out of it (measured), so fail
    # fast with a clear message instead of retrying into a 3-5 minute timeout.
    if _tensorfold_degenerate(raw):
        raise httpx.HTTPError(
            "TensorFold/Gemma returned only channel tokens for this prompt (known "
            "model loop). Use the built-in tools for this edit, or switch provider."
        )
    truncated = choices[0].get("finish_reason") == "length"
    text = _tensorfold_clean(raw)
    if prefill and not truncated:
        # The reply ended on its own (not at the token limit) but sometimes
        # without its closing tag: measured, 2 of 3 correct new files came back
        # with no «/file» and were thrown away. Close what our opener began.
        if prefill.startswith("«file") and text.count("«file path=") == 1 and "«/file»" not in text:
            text = text.rstrip() + "\n«/file»"
        elif prefill.startswith("«edit") and "«/edit»" not in text:
            text = text.rstrip() + "\n>>>>>>> REPLACE\n«/edit»"
    return _reply(text, truncated)


def _call_tensorfold(
    model: str,
    messages: list[dict],
    system: str | None = None,
    num_ctx: int | None = None,       # accepted but ignored; the server's --context decides
    num_predict: int | None = None,
    temperature: float | None = None,
    prefill: str | None = None,
) -> str:
    """Queue a TensorFold call FIFO behind the single-worker executor.

    Same semantics as _call_ollama: QUEUE_TIMEOUT bounds only the wait to start.
    """
    started = threading.Event()

    def _job() -> str:
        started.set()
        return _call_tensorfold_impl(model, messages, system, num_predict, temperature, prefill)

    future = _OLLAMA_EXECUTOR.submit(_job)
    if not started.wait(timeout=QUEUE_TIMEOUT):
        future.cancel()
        raise httpx.HTTPError(
            f"TensorFold busy: still queued after {QUEUE_TIMEOUT} s behind other "
            "local-model calls. Try again shortly."
        )
    return future.result()


def _call_model(
    model: str,
    messages: list[dict],
    system: str | None = None,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    temperature: float | None = None,
    prefill: str | None = None,
) -> str:
    """Dispatch to the configured provider (Ollama, TensorFold or OpenRouter).

    `prefill` (the expected start of the reply) is used only by TensorFold.
    """
    if PROVIDER == "tensorfold":
        return _call_tensorfold(model, messages, system, num_ctx, num_predict, temperature, prefill)
    if PROVIDER == "openrouter":
        return _call_openrouter(model, messages, system, num_ctx, num_predict, temperature)
    return _call_ollama(model, messages, system, num_ctx, num_predict, temperature)


def _looks_looped(text: str, probes: int = 4, width: int = 60, times: int = 3) -> bool:
    """True when the reply ends in a repetition loop: one of `probes` slices of
    `width` chars from its tail occurs `times` times or more in the reply.

    Greedy decoding that starts repeating never stops before the token limit
    (measured: a one-line PowerShell snippet request repeated the same wrong
    command for 2,048 tokens on Gemma 4 12B, at temperature 0, 0.2 and 0.7).
    Only for prose/snippet replies: real code files (classic ASP) can repeat
    themselves legitimately.
    """
    t = text.rstrip()
    if len(t) < 600:
        return False
    tail = t[-(probes * width * 2):]
    for i in range(probes):
        p = tail[i * width * 2: i * width * 2 + width]
        if len(p) == width and t.count(p) >= times:
            return True
    return False


def _loop_error(tool: str, text: str) -> str:
    return (
        f"[{MODEL}] {tool}: the local model got stuck repeating itself "
        f"({len(text)} chars, no usable answer). Rephrase more specifically, or "
        "do this one with the built-in tools."
    )


def _strip_think_tags(text: str) -> str:
    """Strip <think>...</think> if a qwen3 model emits any. No-op for other models."""
    if not _IS_QWEN3:
        return text
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _maybe_no_think(prompt: str) -> str:
    """Append /no_think only for Qwen3 models that support it."""
    return f"{prompt}\n\n/no_think" if _IS_QWEN3 else prompt


# ---------------------------------------------------------------------------
# Language detection + translation pre-pass
# ---------------------------------------------------------------------------
# Tokens that strongly indicate the instruction is NOT English. Each entry
# would be unusual in an English code-edit instruction. The list is biased
# toward "false negative" (treat as English): if no marker fires, we skip the
# translation pre-pass entirely. The cost of a missed translation is just a
# slightly worse model output; the cost of a false positive is a wasted
# Ollama call.
_NON_ENGLISH_MARKERS = frozenset({
    # Italian
    "il", "lo", "gli", "che", "non", "del", "della", "dello", "delle", "degli",
    "nel", "nella", "alla", "agli", "questo", "questa", "quello", "quella",
    "rimuovi", "rimuovere", "elimina", "eliminare", "cancella", "cancellare",
    "aggiungi", "aggiungere", "modifica", "modificare", "togli", "togliere",
    "svuota", "scrivi", "scrivere", "crea", "creare", "leggi", "leggere",
    "metodo", "classe", "funzione", "rinomina", "rinominare",
    # French
    "supprime", "supprimer", "ajoute", "ajouter", "modifie", "modifier",
    "retire", "retirer", "fichier", "méthode", "renomme", "renommer",
    "écris", "écrire", "crée", "créer", "lis", "lire", "fonction",
    # Spanish
    "borra", "borrar", "añade", "añadir", "quita", "quitar", "archivo",
    "método", "renombra", "renombrar", "escribe", "escribir", "lee", "leer",
    "clase", "función",
    # German
    "lösche", "löschen", "entferne", "entfernen", "datei", "methode",
    "hinzufügen", "umbenennen", "schreibe", "schreiben", "erstelle",
    "erstellen", "lese", "lesen", "klasse", "funktion",
})

_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")


def _is_probably_english(text: str) -> bool:
    """
    Cheap, conservative English detector. Returns True if the text looks like
    English. Errs toward True (no translation) so the common case is free.
    Returns False on:
      - any non-ASCII Latin letter (à, é, ñ, ö, ß, ç, ...)
      - any token in _NON_ENGLISH_MARKERS
    """
    for ch in text:
        if ord(ch) > 127 and ch.isalpha():
            return False
    lowered = text.lower()
    for tok in _WORD_RE.findall(lowered):
        if tok in _NON_ENGLISH_MARKERS:
            return False
    return True


def _normalize_instruction(instruction: str) -> str:
    """
    If the instruction is not English, translate it to English using the same
    local model. This collapses every guard-rail into an English-only problem
    and improves model output quality (qwen3-coder is stronger on English
    instructions). On translation failure, return the original; better to
    attempt the edit than to hard-fail on a translation glitch.
    """
    if not TRANSLATE or _is_probably_english(instruction):
        return instruction
    try:
        translated = _call_model(
            MODEL,
            [{"role": "user", "content": (
                "Translate the following instruction to English. Output ONLY "
                "the translation as plain text; no preamble, no quotes, no "
                "explanation, no markdown.\n\n"
                f"{_maybe_no_think(instruction)}"
            )}],
            num_ctx=NUM_CTX,
            num_predict=TRANSLATE_NUM_PREDICT,
            temperature=TEMPERATURE,
        )
    except httpx.HTTPError as e:
        _log.warning("translation failed (%s); using original instruction", e)
        return instruction
    cleaned = _strip_think_tags(translated).strip()
    _log.debug("translated instruction: %r -> %r", instruction, cleaned)
    return cleaned or instruction


# ---------------------------------------------------------------------------
# System prompt for edit/write tools
# ---------------------------------------------------------------------------
EDIT_SYSTEM = """\
Code editing assistant. Output ONLY «file» blocks with the COMPLETE new content
of each modified file. No prose, no markdown fences, no other tags. Use the
exact absolute path from the input. Omit unchanged files. Never truncate,
never use "... rest unchanged" placeholders. Never emit any tag other than
«file»; these tools only read, edit, and create file contents.

Example A: add an int age field to Foo

INPUT:
«file path="/project/src/Foo.java"»
public record Foo(String name) {}
«/file»

OUTPUT:
«file path="/project/src/Foo.java"»
public record Foo(String name, int age) {}
«/file»

Example B: remove the unused method b

INPUT:
«file path="/project/src/Util.java"»
public class Util {
    public static int a() { return 1; }
    public static int b() { return 2; }
}
«/file»

OUTPUT:
«file path="/project/src/Util.java"»
public class Util {
    public static int a() { return 1; }
}
«/file»
"""

READ_SYSTEM = """\
File analysis assistant. You receive one or more files and an analysis instruction.
Answer in the fewest words that fully address the instruction. No preamble, no
restating the question, no closing summary, no markdown headings unless asked.
Do NOT output «file» blocks or code fences unless the instruction asks for code.
Answer EVERY point of the instruction, in order. Use plain bullets for lists and
keep each list to at most 10 short items unless the instruction asks for more.
"""

# Appended to EDIT_SYSTEM only when a Java/Kotlin file is the target (Task-021).
# It costs nothing on non-Java calls and steers the model away from the exact
# mistakes the Task-020 guards reject, so they fire less often.
JAVA_RULES = """\
Java/Kotlin file in play, so also:
- Emit the package declaration that matches the file's directory; do not alter it.
- Preserve every import and annotation. Never replace getters, setters,
  constructors, or any member with a comment like "// getters and setters".
- The public top-level type must match the filename (Foo.java -> public ... Foo).
- Use idiomatic Spring: constructor injection; @Service/@Repository/@RestController
  where implied; JPA annotations (@Entity, @Id, @GeneratedValue, @Column) on entities.
"""


def _edit_system_for(paths: list[str]) -> str:
    """EDIT_SYSTEM, plus the Java rules block when any target is Java/Kotlin."""
    if any(Path(p).suffix.lower() in _JAVA_EXTS for p in paths):
        return f"{EDIT_SYSTEM}\n{JAVA_RULES}"
    return EDIT_SYSTEM


# ---------------------------------------------------------------------------
# Search/replace edits for larger files
# ---------------------------------------------------------------------------
# Regenerating a whole 5-6k-token file is slow and error-prone on a 12B model
# (measured on classic ASP pages: up to 300 s, timeouts, unrelated lines
# changed, missing «file» blocks). Above this size the model emits only the
# changed regions as SEARCH/REPLACE pairs and local-mcp splices them in.
EDIT_SR_SYSTEM = """\
Code editing assistant. Output ONLY «edit» blocks, one per change, in this form:

«edit path="/abs/path/File.ext"»
<<<<<<< SEARCH
lines copied EXACTLY from the file (same indentation and text)
=======
the new lines that replace them
>>>>>>> REPLACE
«/edit»

Rules: SEARCH must match exactly one place in the file; keep it short (the
lines that change, plus a neighbor line only if needed to be unique). Emit one
pair for EVERY place that changes: a rename needs a pair for each line that
uses the name, and the same line in two places needs the pair twice. To insert
a line, SEARCH its neighbor line and repeat that line in REPLACE next to the new
one. To delete lines, leave REPLACE empty. Change only what the instruction
asks. No prose, no markdown fences, no other tags.

Example: rename the variable n to count in Foo.java

INPUT:
«file path="/project/src/Foo.java"»
class Foo {
    int n = 0;
    String name = "foo";

    void inc() { n++; }
}
«/file»

OUTPUT:
«edit path="/project/src/Foo.java"»
<<<<<<< SEARCH
    int n = 0;
=======
    int count = 0;
>>>>>>> REPLACE
<<<<<<< SEARCH
    void inc() { n++; }
=======
    void inc() { count++; }
>>>>>>> REPLACE
«/edit»
"""

# Editable size (tokens) above which TensorFold edits use search/replace, and
# the reply budget for it (a few pairs; a loop then fails fast). Measured on
# real ASP pages: at 1.5-3.3k tokens search/replace is 3-4x faster, and the
# whole-file rewrite of a 3.3k-token page changed two unrelated lines.
EDIT_SR_MIN_TOKENS = 1500
_EDIT_SR_NUM_PREDICT = 4096

# Gemma 4 on TensorFold writes its <|channel> token where a delimiter belongs
# (measured: in place of "=======", ">>>>>>> REPLACE" and "«edit", plus stray
# "<|channel>xyz" lines between pairs), so pairs are read line by line and a
# <|channel> line counts as whichever delimiter comes next.
_SR_MARKER_RE = re.compile(r"^\s*(?:<<<<<<<|=======|>>>>>>>)", re.MULTILINE)
_SR_OPEN_RE = re.compile(r'^(?:«|<\|channel>)edit path="([^"]+)"»?$')


def _parse_sr_blocks(text: str) -> list[tuple[str, str, str]]:
    """(path, search, replace) for every complete SEARCH/REPLACE pair, in order."""
    out: list[tuple[str, str, str]] = []
    path: str | None = None
    state, search, replace = "idle", [], []
    for line in text.split("\n"):
        st = line.strip()
        opener = _SR_OPEN_RE.match(st)
        if state == "search":
            if st.startswith("=======") or st.startswith("<|channel>"):
                state = "replace"
            elif st in ("«/file»", "«/edit»"):
                continue  # stray closer copied into SEARCH (measured: appends at EOF)
            else:
                search.append(line)
            continue
        if state == "replace":
            if st.startswith("======="):
                replace = []  # the model restarted its replacement: the last one counts
                continue
            if st.startswith("<|channel>") and not replace and not opener:
                continue  # a garbled divider, not the end: an empty REPLACE would delete
            if st.startswith((">>>>>>>", "<|channel>", "«/edit»", "«/file»")):
                out.append((path, "\n".join(search), "\n".join(replace)))
                state = "idle"
                if not opener:
                    continue
            else:
                replace.append(line)
                continue
        if opener:
            path = opener.group(1)
        elif path and (st.startswith("<<<<<<< SEARCH")
                       or (st.startswith("<|channel>") and st.endswith("SEARCH"))):
            state, search, replace = "search", [], []
        # anything else between pairs (stray channel tokens, «/edit») is ignored
    return out


def _reindent(orig_block: list[str], want: list[str], new: list[str]) -> list[str]:
    """Replacement lines for a match that ignored leading whitespace: lines the
    model copied keep the original's text; added lines take the indentation of
    the original line before them."""
    by_text = {w.strip(): o for w, o in zip(want, orig_block)}
    out, indent = [], re.match(r"\s*", orig_block[0]).group(0)
    for ln in new:
        if ln.strip() in by_text:
            o = by_text[ln.strip()]
            indent = re.match(r"\s*", o).group(0)
            out.append(o)
        else:
            out.append(indent + ln.strip() if ln.strip() else "")
    return out


def _apply_sr(content: str, search: str, replace: str, times: int = 1) -> tuple[str | None, str]:
    """Splice one pair into content. `times` is how often the model emitted this
    exact pair: a SEARCH found in up to that many places is replaced in all of
    them (one pair per place), found in more places it is ambiguous. Matching is
    exact, else ignoring trailing whitespace, else ignoring indentation."""
    if not search.strip():
        return None, "empty SEARCH"
    if _SR_MARKER_RE.search(replace) or _SR_MARKER_RE.search(search):
        return None, "malformed pair (a delimiter inside SEARCH or REPLACE)"
    if not replace and 1 <= content.count(search + "\n") <= times:
        return content.replace(search + "\n", ""), ""  # deleting lines takes their newline
    n = content.count(search)
    if 1 <= n <= times:
        return content.replace(search, replace), ""
    if n > times:
        return None, f"SEARCH matches {n} places"
    lines = content.split("\n")
    want = search.split("\n")
    new = replace.split("\n") if replace else []
    for key in (str.rstrip, str.strip):
        k = [key(w) for w in want]
        hits = [i for i in range(len(lines) - len(want) + 1)
                if [key(x) for x in lines[i:i + len(want)]] == k]
        if not hits:
            continue
        if len(hits) > times:
            return None, f"SEARCH matches {len(hits)} places"
        for i in reversed(hits):
            block = lines[i:i + len(want)]
            rep = new if key is str.rstrip else _reindent(block, want, new)
            lines[i:i + len(want)] = rep
        return "\n".join(lines), ""
    return None, "SEARCH not found"


def _sr_changes(
    raw: str, originals: dict[str, str], instruction: str = "",
) -> tuple[dict[str, str] | None, str]:
    """Apply every pair to the matching original; all or nothing. Identical
    pairs are applied once, with their count as the number of places allowed.
    A pair that deletes (empty REPLACE) needs a removal word in the instruction:
    measured, a garbled delimiter once turned an insert into a deletion."""
    pairs = _parse_sr_blocks(raw)
    if not pairs:
        return None, "no «edit» blocks found"
    if any(not r.strip() for _, _, r in pairs) and not _instruction_allows_shrink(instruction):
        return None, "a pair deletes lines but the instruction asks for no removal"
    by_norm = {_norm_path(p): p for p in originals}
    out: dict[str, str] = {}
    for pair in dict.fromkeys(pairs):
        emitted, search, replace = pair
        path = by_norm.get(_norm_path(emitted))
        if path is None and len(originals) == 1:
            only = next(iter(originals))
            if Path(emitted.replace("\\", "/")).name.lower() == Path(only).name.lower():
                path = only
        if path is None:
            return None, f"path not in the input allowlist: {emitted}"
        new, err = _apply_sr(out.get(path, originals[path]), search, replace, pairs.count(pair))
        if new is None:
            return None, f"{err} in {Path(path).name}: {_bound(search, 160)!r}"
        out[path] = new
    return out, ""


_RENAME_RE = re.compile(
    r"\brename\b(?:\s+(?:the|all|every))?(?:\s+(?:shell|bash|python|java|javascript|sql|private|public|static|global|local))?(?:\s+(?:variable|function|method|class|"
    r"field|property|parameter|constant|sub|column))?\s+[`'\"]?([A-Za-z_]\w*)[`'\"]?"
    r"(?:\s+\w+){0,3}?\s+(?:to|into|as)\s+[`'\"]?([A-Za-z_]\w*)", re.IGNORECASE)


_RENAME_IT_RE = re.compile(
    r"\brinomin\w*(?:\s+(?:la|il|lo|l'|i|gli|le|tutte\s+le|tutti\s+i))?(?:\s*(?:variabile|"
    r"funzione|metodo|classe|campo|propriet\w+|parametro|costante|sub|colonna))?\s+"
    r"[`'\"]?([A-Za-z_]\w*)[`'\"]?(?:\s+\w+){0,3}?\s+(?:in|a|come)\s+[`'\"]?([A-Za-z_]\w*)",
    re.IGNORECASE)


def _rename_leftovers(instruction: str, changes: dict[str, str]) -> str:
    """For "rename X to Y" ("rinomina X in Y"): the lines where X still appears
    as a whole word (measured: search/replace renamed only the first of four
    uses, 3 runs of 3)."""
    m = _RENAME_RE.search(instruction) or _RENAME_IT_RE.search(instruction)
    if not m or m.group(1).lower() == m.group(2).lower():
        return ""
    word = re.compile(rf"\b{re.escape(m.group(1))}\b")
    hits = [f"{Path(p).name}:{i}: {ln.strip()[:120]}"
            for p, text in changes.items()
            for i, ln in enumerate(text.split("\n"), 1) if word.search(ln)]
    return "\n".join(hits[:20])


def _call_sr_edit(
    user_msg: str, originals: dict[str, str], num_predict: int, system: str,
    instruction: str = "",
) -> tuple[dict[str, str] | None, str]:
    """One search/replace call, plus one retry that names the failed pair."""
    first = next(iter(originals))
    prefill = f'«edit path="{first}"»\n<<<<<<< SEARCH\n'
    msg, err = user_msg, ""
    for attempt in range(2):
        try:
            raw = _call_model(
                MODEL, [{"role": "user", "content": msg}], system=system,
                num_ctx=NUM_CTX, num_predict=num_predict, temperature=TEMPERATURE,
                prefill=prefill,
            )
        except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
            return None, f"Model call failed: {e}"
        raw = _strip_think_tags(raw)
        _log.debug("search/replace output (attempt %d): %s", attempt + 1, _bound(raw))
        changes, err = _sr_changes(raw, originals, instruction)
        if changes is not None:
            left = _rename_leftovers(instruction, changes)
            if not left:
                return changes, ""
            err = f"the old name is still used on these lines:\n{left}"
            msg = (f"Your previous edit was incomplete: {err}\nEmit one pair for each "
                   f"of those lines too.\n\n{user_msg}")
            continue
        msg = (f"Your previous edit could not be applied: {err}. Copy the SEARCH "
               f"lines exactly from the file and make each one unique.\n\n{user_msg}")
    return None, f"Search/replace edit could not be applied after retry: {err}"


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------
_FILE_BLOCK_RE = re.compile(r'«file path="([^"]+)"»\n?(.*?)\n?«/file»', re.DOTALL)


def _parse_file_blocks(text: str) -> dict[str, str]:
    return {path: content for path, content in _FILE_BLOCK_RE.findall(text)}


def _fallback_markdown_extract(text: str, files: list[str]) -> dict[str, str]:
    """If the model returned a fenced code block instead of a «file» block,
    map it to the only input file. Single-file only."""
    if len(files) != 1:
        return {}
    match = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if not match:
        return {}
    return {files[0]: match.group(1)}


def _extract_file_changes(raw: str, fallback_files: list[str]) -> dict[str, str]:
    """Try «file» block parsing, then fall back to fenced markdown."""
    changes = _parse_file_blocks(raw)
    if changes:
        return changes
    return _fallback_markdown_extract(raw, fallback_files)


def _call_with_parse_retry(
    first_msg: str,
    fallback_files: list[str],
    num_predict: int | None = None,
    system: str = EDIT_SYSTEM,
) -> tuple[dict[str, str] | None, str]:
    """
    Call the model with first_msg. If the output cannot be parsed into any
    «file» block (nor a markdown-fenced fallback), retry ONCE with a stricter
    user message that tells the model its previous output was malformed. If
    the retry also fails, return a bounded error; the raw output is truncated
    to PARSE_FAIL_ECHO_LIMIT chars so the caller's context is not blown up.

    Returns (changes, error). On success, error is ''. On failure, changes is
    None and error is a human-readable diagnostic.
    """
    # The reply must start with the first target's «file» opener (an edit may
    # re-emit an unchanged file; the guards and the diff treat that as no change).
    prefill = f'«file path="{fallback_files[0]}"»\n' if fallback_files else None
    try:
        raw = _call_model(
            MODEL, [{"role": "user", "content": first_msg}], system=system,
            num_ctx=NUM_CTX, num_predict=num_predict, temperature=TEMPERATURE,
            prefill=prefill,
        )
    except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
        return None, f"Model call failed: {e}"
    raw = _strip_think_tags(raw)
    _log.debug("model raw output (%d chars): %s", len(raw), _bound(raw))

    changes = _extract_file_changes(raw, fallback_files)
    if changes:
        return changes, ""

    # Retry with a stricter prompt. We keep the same system prompt and resend
    # the original task, but prepend a hard instruction about format.
    _log.warning("parse-retry: no «file» blocks in first output; retrying once")
    retry_msg = (
        "Previous output was MALFORMED and unparseable. "
        "Output ONLY «file» blocks. Try again.\n\n"
        f"{first_msg}"
    )
    try:
        raw = _call_model(
            MODEL, [{"role": "user", "content": retry_msg}], system=system,
            num_ctx=NUM_CTX, num_predict=num_predict, temperature=TEMPERATURE,
            prefill=prefill,
        )
    except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
        return None, f"Model call failed on retry: {e}"
    raw = _strip_think_tags(raw)
    _log.debug("model raw output on retry (%d chars): %s", len(raw), _bound(raw))

    changes = _extract_file_changes(raw, fallback_files)
    if changes:
        return changes, ""

    _log.warning("parse failure persisted after retry; surfacing bounded error")
    truncated = raw[:PARSE_FAIL_ECHO_LIMIT]
    if len(raw) > PARSE_FAIL_ECHO_LIMIT:
        truncated += f"\n... [{len(raw) - PARSE_FAIL_ECHO_LIMIT} more chars truncated]"
    return None, (
        "No «file» blocks found after retry. Raw output (truncated):\n"
        f"{truncated}"
    )


# ---------------------------------------------------------------------------
# Path normalization (Windows-aware: case-insensitive, slash-agnostic)
# ---------------------------------------------------------------------------
def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


# ---------------------------------------------------------------------------
# File I/O; preserves original line endings (CRLF on Windows must NOT be
# silently rewritten to LF on every edit).
# ---------------------------------------------------------------------------
def _read_file(path: Path) -> tuple[str, bytes, bytes]:
    """
    Returns (lf_text, original_eol, original_bytes).
    The text is normalized to LF for the model; eol is captured to re-apply on write.

    Raises UnicodeDecodeError for binary content (NUL byte sniff) or non-UTF-8
    encodings; callers turn that into a clean diagnostic instead of crashing the
    whole tool call. (Task-003)
    """
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise UnicodeDecodeError("utf-8", raw[:1], 0, 1, "NUL byte: file looks binary")
    eol = b"\r\n" if raw.count(b"\r\n") > 0 else b"\n"
    text = raw.decode("utf-8")
    lf_text = text.replace("\r\n", "\n").replace("\r", "\n")
    return lf_text, eol, raw


def _encode_with_eol(lf_text: str, eol: bytes) -> bytes:
    """Encode LF text back to bytes using the requested line ending."""
    normalized = lf_text.replace("\r\n", "\n").replace("\r", "\n")
    if eol == b"\r\n":
        normalized = normalized.replace("\n", "\r\n")
    return normalized.encode("utf-8")


def _atomic_write(target: Path, content: bytes) -> None:
    """
    Atomic write on Windows: temp file in the SAME directory, then os.replace.
    Raises PermissionError/OSError on locked or unwritable files; caller handles those.
    """
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(parent), prefix=".local-mcp-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.replace(tmp, str(target))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_context_blocks(
    context_files: list[str], edit_tool: str
) -> tuple[list[str] | None, str]:
    """Read read-only reference files into «context» blocks for the prompt.

    These are embedded for the model to consult but are NOT added to the
    editable allowlist, so any block the model emits for them is rejected like
    any other out-of-allowlist path. Same UTF-8/binary handling as the editable
    files (Task-003). Returns (blocks, "") on success, or (None, error). (Task-012)
    """
    blocks: list[str] = []
    for raw_path in context_files:
        p = Path(raw_path)
        if not p.exists():
            return None, f"Error: context file not found: {raw_path}"
        if not p.is_file():
            return None, f"Error: context path is not a regular file: {raw_path}"
        try:
            lf, _eol, _raw = _read_file(p)
        except UnicodeDecodeError:
            return None, (
                f"Error: context file {raw_path} is not UTF-8 text (binary or "
                f"unknown encoding); use the built-in {edit_tool} tool for this file."
            )
        except OSError as e:
            return None, f"Error reading context file {raw_path}: {e}"
        blocks.append(f'«context path="{raw_path}"»\n{lf}\n«/context»')
    return blocks, ""


# Header that precedes «context» blocks so the model knows they are reference
# material it must not rewrite. Only added when context_files are present, so it
# costs nothing on the common no-context call. (Task-012)
_CONTEXT_PREAMBLE = (
    "The «context» blocks below are READ-ONLY references. Do NOT output them; "
    "only output «file» blocks for files you actually changed.\n\n"
)


# ---------------------------------------------------------------------------
# Input-size guard; pre-model-call validation
# ---------------------------------------------------------------------------
# Conservative character-per-token ratio. Code typically runs 3-4 chars/token;
# using 3 over-estimates token usage, providing a safety margin.
_CHARS_PER_TOKEN = 3

# Budget reserved for the system prompt, instruction text, and framing.
# EDIT_SYSTEM ~250 tokens, READ_SYSTEM ~80 tokens, instruction up to 200 tokens;
# 512 covers all cases with headroom.
_PROMPT_OVERHEAD_TOKENS = 512


def _count_tokens(text: str) -> int:
    """Token count of *text*: exact from the TensorFold server, else estimated.

    The 3 chars/token estimate is not conservative for every file: measured on
    the Gemma 4 tokenizer, classic ASP runs 2.62 chars/token (a 206k-char file
    is 78.5k tokens, not 68.6k), so estimated prompts overflowed the window.
    """
    if PROVIDER == "tensorfold":
        key = hash(text)
        if key in _TOKEN_COUNTS:
            return _TOKEN_COUNTS[key]
        base = TENSORFOLD_URL.split("/v1/", 1)[0]
        try:
            r = _tf_post(f"{base}/tokenize", timeout=60,
                           json={"prompt": text, "add_special_tokens": False})
            r.raise_for_status()
            n = int(r.json()["count"])
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return len(text) // _CHARS_PER_TOKEN  # server unreachable: the model call reports it
        if len(_TOKEN_COUNTS) >= 256:
            _TOKEN_COUNTS.clear()
        _TOKEN_COUNTS[key] = n
        return n
    return len(text) // _CHARS_PER_TOKEN


# Exact counts already asked of the server (one tool call counts the same file
# body several times: size check, output budget, search/replace threshold).
_TOKEN_COUNTS: dict[int, int] = {}


def _token_bound(text: str, cap: int) -> int:
    """An upper bound on the tokens of *text* that is exact enough to compare
    with `cap`: the UTF-8 byte length (a token covers at least one byte) when
    that is already <= cap, so small texts need no /tokenize round trip."""
    n = len(text.encode("utf-8"))
    return n if n <= cap else _count_tokens(text)


def _check_input_size(content: str, ctx_limit: int, label: str) -> str | None:
    """
    Count the tokens of *content* and reject if it will not fit as input.

    In Ollama, num_ctx covers prompt PLUS completion. This checks only that the
    input fits; reserving room for the OUTPUT (the regenerated editable files) is
    done by the caller, which knows how much of the input will be re-emitted
    versus consulted as read-only context. (Task-006, Task-012)

    Returns None if acceptable, or a human-readable error string.
    """
    available = ctx_limit - _PROMPT_OVERHEAD_TOKENS
    if len(content.encode("utf-8")) <= available:
        return None  # a token covers at least one UTF-8 byte: fits without counting
    estimated_tokens = _count_tokens(content)
    if estimated_tokens > available:
        return (
            f"Error: {label} is too large to send to the model "
            f"(estimated ~{estimated_tokens} tokens; limit after overhead is "
            f"{available} of num_ctx={ctx_limit}). Use the built-in tools for this file."
        )
    return None


# ---------------------------------------------------------------------------
# Guard-rails; pre-write validation
# ---------------------------------------------------------------------------
def _instruction_allows_shrink(instruction: str) -> bool:
    low = instruction.lower()
    return any(kw in low for kw in REMOVAL_KEYWORDS)


def _check_non_empty(content: str) -> str | None:
    if not content.strip():
        return "empty content (use the built-in tools to remove a file)"
    return None


# Chat-template control tokens (Gemma 4, Qwen/ChatML) never belong in a file.
_SPECIAL_TOKEN_RE = re.compile(
    r"<\|channel>|<channel\|>|<\|turn>|<turn\|>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>")


def _check_special_tokens(new: str, original: str | None) -> str | None:
    """Reject model control tokens that the original did not contain (measured:
    a whole-file ASP edit on TensorFold ended in 1,300 lines of
    '<|channel>video_file_path=...' and was written without this check)."""
    found = set(_SPECIAL_TOKEN_RE.findall(new)) - set(_SPECIAL_TOKEN_RE.findall(original or ""))
    if found:
        return f"model control tokens in the output: {sorted(found)}"
    return None


def _check_truncation_markers(new: str, original: str | None) -> str | None:
    original_lines: set[str] = set()
    if original is not None:
        original_lines = {line.strip() for line in original.splitlines()}
    for line in new.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        for marker in TRUNCATION_MARKERS:
            if stripped == marker and stripped not in original_lines:
                return f"truncation marker on its own line: {marker!r}"
    return None


def _check_shrink(new: str, original: str, instruction: str) -> str | None:
    if len(original) == 0:
        return None
    if len(new) >= SHRINK_RATIO * len(original):
        return None
    if _instruction_allows_shrink(instruction):
        return None
    return (
        f"suspicious shrink ({len(original)} -> {len(new)} chars, "
        f"instruction had no removal keyword)"
    )


def _bracket_delta(text: str) -> tuple[int, int, int]:
    return (
        text.count("{") - text.count("}"),
        text.count("(") - text.count(")"),
        text.count("[") - text.count("]"),
    )


def _check_parses(content: str, ext: str) -> str | None:
    """
    Semantic guard: for languages with a free stdlib parser, actually parse
    the new content and reject on syntax errors. This catches mid-stream
    truncation and malformed edits that the bracket-delta heuristic misses
    (e.g. unterminated strings, stray indentation, missing commas in JSON).
    Only runs for .py and .json; adding JS/TS would require shelling out.
    """
    ext = ext.lower()
    if ext == ".py":
        try:
            ast.parse(content)
        except SyntaxError as e:
            line = e.lineno if e.lineno is not None else "?"
            return f"python syntax error at line {line}: {e.msg}"
    elif ext == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as e:
            return f"json parse error at line {e.lineno}: {e.msg}"
    return None


def _check_bracket_delta(new: str, original: str | None, ext: str) -> str | None:
    if ext.lower() not in BRACKET_CHECK_EXTS:
        return None
    new_d = _bracket_delta(new)
    if original is None:
        # Absolute balance check (used by local_write; no original to diff against)
        if new_d != (0, 0, 0):
            return (
                f"unbalanced brackets in new file: "
                f"{{}}={new_d[0]} ()={new_d[1]} []={new_d[2]}"
            )
        return None
    old_d = _bracket_delta(original)
    if new_d != (0, 0, 0) and new_d != old_d:
        return (
            f"bracket delta changed: old={old_d} new={new_d} "
            "(possible mid-stream truncation)"
        )
    return None


def _java_placeholder_phrase(line: str) -> str | None:
    """Reduce a comment-only line to its canonical placeholder phrase, or None.

    Strips comment delimiters and filler (dots, parens/brackets, the article
    "the") so that "// ... rest of the class ..." normalizes to "rest of class".
    Returns None for any line that is not a pure comment.
    """
    if not _JAVA_COMMENT_PREFIX_RE.match(line):
        return None
    s = _JAVA_COMMENT_OPEN_RE.sub("", line.strip())
    s = _JAVA_COMMENT_CLOSE_RE.sub("", s)
    s = re.sub(r"[.()\[\]*/]", " ", s)
    s = re.sub(r"\bthe\b", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s or None


def _expected_java_package(path: str) -> str | None:
    """Package a file should declare, derived from its path under a source root.

    Returns the dotted package (possibly "" for a file directly in the root), or
    None when no `src/{main,test}/{java,kotlin}` root is present in the path (so
    the guard simply does not run for files outside a standard layout).
    """
    parts = Path(path).parts
    lowered = [p.lower() for p in parts]
    for root in _JAVA_SOURCE_ROOTS:
        n = len(root)
        for i in range(len(lowered) - n + 1):
            if tuple(lowered[i:i + n]) == root:
                return ".".join(parts[i + n:-1])
    return None


def _check_java(
    new: str, original: str | None, path: str, instruction: str
) -> list[str]:
    """Java/Kotlin-specific guards (Task-020). No-op for other extensions.

    Catches the dominant small-model failures on this verbose, top use-case:
    omitted boilerplate, a package that contradicts the file location, a public
    type that does not match the filename, and silently dropped imports.
    """
    ext = Path(path).suffix.lower()
    if ext not in _JAVA_EXTS:
        return []
    failures: list[str] = []

    # 1. Omission placeholders (delta against the original, like truncation markers)
    original_phrases: set[str] = set()
    if original is not None:
        for line in original.splitlines():
            ph = _java_placeholder_phrase(line)
            if ph:
                original_phrases.add(ph)
    for line in new.splitlines():
        ph = _java_placeholder_phrase(line)
        if ph and ph in _JAVA_PLACEHOLDER_PHRASES and ph not in original_phrases:
            failures.append(f"java omission placeholder on its own line: {line.strip()!r}")
            break

    # 2. Package must match the directory under a detected source root
    expected = _expected_java_package(path)
    if expected:
        m = _PACKAGE_RE.search(new)
        declared = m.group(1) if m else ""
        if declared != expected:
            failures.append(
                f"package {declared!r} does not match location (expected {expected!r})"
                if declared else f"missing package declaration (expected {expected!r})"
            )

    # 3. Public top-level type must match the filename (.java only; Kotlin allows
    #    multiple top-level types and does not tie them to the filename)
    if ext == ".java":
        stem = Path(path).stem
        if stem not in ("package-info", "module-info"):
            m = _PUBLIC_TYPE_RE.search(new)
            if m and m.group(1) != stem:
                failures.append(
                    f"public type {m.group(1)!r} does not match filename {stem!r}"
                )

    # 4. Import-loss heuristic (edit only; mirrors the shrink guard, scoped to
    #    imports). Only fires on a material drop so removing one unused import is
    #    not flagged.
    if original is not None and not _instruction_allows_shrink(instruction):
        old_imp = len(_IMPORT_LINE_RE.findall(original))
        new_imp = len(_IMPORT_LINE_RE.findall(new))
        if old_imp >= 4 and new_imp < old_imp * 0.7:
            failures.append(
                f"import count dropped {old_imp} -> {new_imp} with no removal keyword"
            )

    return failures


# ---------------------------------------------------------------------------
# Deterministic structural extraction (Task-023)
# Turns a code file into a compact API skeleton (package, types, annotations,
# fields, method signatures) with NO model call. Used by local_outline to answer
# structural questions exactly, and by local_read to feed condensed context to
# the model instead of full file bodies.
# ---------------------------------------------------------------------------
_OUTLINE_EXTS = {".java", ".py", ".sh", ".bash", ".md", ".markdown", ".json", ".yml", ".yaml"}


def _ts_text(code: bytes, node) -> str:
    return code[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _ts_annotations(code: bytes, node) -> list[str]:
    out: list[str] = []
    for child in node.children:
        if child.type == "modifiers":
            for m in child.children:
                if m.type in ("annotation", "marker_annotation"):
                    out.append(_ts_text(code, m))
    return out


def _java_outline(lf_text: str) -> str | None:
    """Compact Java API skeleton via tree-sitter, or None if unavailable/empty.

    Emits the package, each type with its annotations, field declarations, and
    method/constructor signatures (return type, name, parameters, annotations).
    Method bodies are dropped, which is where almost all the bytes are.
    """
    if _JAVA_PARSER is None:
        return None
    code = lf_text.encode("utf-8")
    tree = _JAVA_PARSER.parse(code)
    lines: list[str] = []

    pkg = re.search(r"^\s*package\s+([\w.]+)", lf_text, re.MULTILINE)
    if pkg:
        lines.append(f"package {pkg.group(1)}")

    def emit(node, depth: int) -> None:
        pad = "  " * depth
        for child in node.children:
            if child.type in ("class_declaration", "interface_declaration",
                               "record_declaration", "enum_declaration"):
                name = child.child_by_field_name("name")
                anns = _ts_annotations(code, child)
                ann_s = (" ".join(anns) + " ") if anns else ""
                kind = child.type.split("_")[0]
                nm = _ts_text(code, name) if name else "?"
                # record_declaration carries its components like a param list
                params = child.child_by_field_name("parameters")
                psig = _ts_text(code, params) if params else ""
                lines.append(f"{pad}{ann_s}{kind} {nm}{psig}")
                body = child.child_by_field_name("body")
                if body:
                    emit(body, depth + 1)
            elif child.type == "field_declaration":
                anns = _ts_annotations(code, child)
                ann_s = (" ".join(anns) + " ") if anns else ""
                ftype = child.child_by_field_name("type")
                decl = child.child_by_field_name("declarator")
                fname = decl.child_by_field_name("name") if decl else None
                if ftype and fname:
                    lines.append(
                        f"{pad}{ann_s}field {_ts_text(code, ftype)} {_ts_text(code, fname)}"
                    )
            elif child.type in ("method_declaration", "constructor_declaration"):
                name = child.child_by_field_name("name")
                params = child.child_by_field_name("parameters")
                rtype = child.child_by_field_name("type")
                anns = _ts_annotations(code, child)
                ann_s = (" ".join(anns) + " ") if anns else ""
                rt = (_ts_text(code, rtype) + " ") if rtype else ""
                nm = _ts_text(code, name) if name else "?"
                ps = _ts_text(code, params) if params else "()"
                lines.append(f"{pad}{ann_s}{rt}{nm}{ps}")
            else:
                emit(child, depth)

    emit(tree.root_node, 0)
    body_lines = [ln for ln in lines if not ln.startswith("package ")]
    return "\n".join(lines) if body_lines else None


def _python_outline(lf_text: str) -> str | None:
    """Compact Python API skeleton via the stdlib ast, or None on syntax error."""
    try:
        tree = ast.parse(lf_text)
    except SyntaxError:
        return None
    lines: list[str] = []

    def sig(fn: ast.AST) -> str:
        try:
            args = ast.unparse(fn.args)
        except Exception:
            args = "..."
        ret = ""
        if getattr(fn, "returns", None) is not None:
            try:
                ret = f" -> {ast.unparse(fn.returns)}"
            except Exception:
                ret = ""
        kw = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
        return f"{kw} {fn.name}({args}){ret}"

    def decos(node: ast.AST, pad: str) -> None:
        for d in getattr(node, "decorator_list", []):
            try:
                lines.append(f"{pad}@{ast.unparse(d)}")
            except Exception:
                pass

    def emit(body: list[ast.stmt], depth: int) -> None:
        pad = "  " * depth
        for node in body:
            if isinstance(node, ast.ClassDef):
                bases = ", ".join(
                    b for b in (_safe_unparse(x) for x in node.bases) if b
                )
                decos(node, pad)
                lines.append(f"{pad}class {node.name}({bases})" if bases
                             else f"{pad}class {node.name}")
                emit(node.body, depth + 1)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decos(node, pad)
                lines.append(f"{pad}{sig(node)}")
    emit(tree.body, 0)
    return "\n".join(lines) if lines else None


def _safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


_SH_FUNC_RE = re.compile(r"^\s*(?:function\s+([A-Za-z_][\w:.-]*)\s*(?:\(\s*\))?|([A-Za-z_][\w:.-]*)\s*\(\s*\))\s*\{?")


def _shell_outline(text: str) -> str | None:
    """Functions (with line numbers) and the leading comment of a shell script."""
    out: list[str] = []
    lines = text.split("\n")
    for ln in lines[:12]:
        if ln.startswith("#") and not ln.startswith("#!"):
            out.append(ln.strip())
            break
    for i, ln in enumerate(lines, 1):
        m = _SH_FUNC_RE.match(ln)
        if m and not ln.lstrip().startswith("#"):
            out.append(f"L{i} {(m.group(1) or m.group(2))}()")
    return "\n".join(out) if any(x.startswith("L") for x in out) else None


def _markdown_outline(text: str) -> str | None:
    """Headings with line numbers, skipping fenced code."""
    out, fence = [], False
    for i, ln in enumerate(text.split("\n"), 1):
        if ln.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence and re.match(r"#{1,6}\s+\S", ln):
            out.append(f"L{i} {ln.rstrip()}")
    return "\n".join(out) if out else None


def _json_shape(v, depth: int) -> str:
    if isinstance(v, dict):
        if depth <= 0 or not v:
            return f"object({len(v)} keys)"
        return "{" + ", ".join(f"{k}: {_json_shape(x, depth - 1)}" for k, x in list(v.items())[:40]) + "}"
    if isinstance(v, list):
        return f"array({len(v)})" + (f" of {_json_shape(v[0], depth - 1)}" if v and depth > 0 else "")
    return type(v).__name__ if v is not None else "null"


def _json_outline(text: str) -> str | None:
    try:
        return _bound(_json_shape(json.loads(text), 2), 3000)
    except ValueError:
        return None


def _yaml_outline(text: str) -> str | None:
    """Top-level keys (with line numbers) and their direct child keys."""
    out, cur = [], None
    for i, ln in enumerate(text.split("\n"), 1):
        m = re.match(r"^([A-Za-z_][\w.-]*):", ln)
        if m:
            cur = m.group(1)
            out.append(f"L{i} {cur}:")
            continue
        c = re.match(r"^(  |\t)([A-Za-z_][\w.-]*):", ln)
        if c and cur and sum(1 for x in out[-30:] if x.startswith("  ")) < 12:
            out.append(f"    L{i} {c.group(2)}")
    return "\n".join(out) if out else None


def _outline_text(path: str, lf_text: str) -> str | None:
    """Dispatch to a language-specific outliner, or None if unsupported/empty."""
    ext = Path(path).suffix.lower()
    if ext == ".java":
        return _java_outline(lf_text)
    if ext == ".py":
        return _python_outline(lf_text)
    if ext in (".sh", ".bash"):
        return _shell_outline(lf_text)
    if ext in (".md", ".markdown"):
        return _markdown_outline(lf_text)
    if ext == ".json":
        return _json_outline(lf_text)
    if ext in (".yml", ".yaml"):
        return _yaml_outline(lf_text)
    return None


# ---------------------------------------------------------------------------
# Map-reduce for oversized local_read inputs (Task-023)
# The local model is free, so an input larger than one context window is handled
# by summarizing each file/chunk in its own call and synthesizing the partials,
# rather than refusing. Each partial is bounded so the synthesis stays small.
# ---------------------------------------------------------------------------
# Per-file/per-chunk partials are bounded tighter than the final answer; the
# synthesis is bounded by READ_NUM_PREDICT, the same cap as a single-pass read.
_MAPREDUCE_PARTIAL_NUM_PREDICT = 768
# Largest prompt one read call sends (single pass or one part). Long parts both
# miss the TensorFold prompt cache (a 59.7k-token part was never resumed: 4
# questions in a row took 43-46 s each) and lose instructions (at 59k tokens a
# list request ran to the token limit); 28k-token parts fit the cache.
_READ_PASS_TOKENS = 28000
# Room kept for the instruction after a part, so cut points never depend on it.
_READ_INSTRUCTION_RESERVE = 1024


def _read_model_call(content: str, num_predict: int | None) -> str:
    raw = _call_model(
        MODEL, [{"role": "user", "content": _maybe_no_think(content)}],
        system=READ_SYSTEM, num_ctx=NUM_CTX, num_predict=num_predict,
        temperature=READ_TEMPERATURE,
    )
    out = _strip_think_tags(raw)
    if _looks_looped(out):
        raise ValueError("the local model got stuck repeating itself")
    return _reply(out, _was_truncated(raw))


def _cut_note(num_predict: int) -> str:
    """Appended when an answer stopped at its token limit instead of ending."""
    return (
        f"\n\n[{MODEL}: answer cut off at the {num_predict}-token limit, so it may "
        "miss parts of the instruction; ask one narrower question per call]"
    )


def _chunk_by_lines(lf: str, char_budget: int) -> list[str]:
    """Split text into chunks of at most char_budget chars, breaking on lines."""
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lf.splitlines(keepends=True):
        if cur and cur_len + len(ln) > char_budget:
            chunks.append("".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln)
    if cur:
        chunks.append("".join(cur))
    return chunks


def _chunk_to_fit(lf: str, tok_budget: int) -> list[str]:
    """Split on lines into chunks of at most tok_budget tokens (counted, not
    estimated: the char budget comes from this text's own chars/token, and a
    chunk still over budget is halved again)."""
    total = max(1, _count_tokens(lf))
    char_budget = max(500, int(tok_budget * len(lf) / total * 0.95))
    out: list[str] = []
    for ch in _chunk_by_lines(lf, char_budget):
        lines = ch.splitlines(keepends=True)
        if len(lines) > 1 and _count_tokens(ch) > tok_budget:
            half = len(lines) // 2
            out += _chunk_to_fit("".join(lines[:half]), tok_budget)
            out += _chunk_to_fit("".join(lines[half:]), tok_budget)
        else:
            out.append(ch)
    return out


def _read_mapreduce(files_data: list[tuple[str, str]], instruction: str) -> str:
    """Summarize each file/chunk in its own free local call, then synthesize.

    Oversized files are first reduced to a deterministic skeleton when possible
    (no extra model cost); only when even the skeleton will not fit is the raw
    file chunked. Returns the final answer text, or an error string.
    """
    available = NUM_CTX - _PROMPT_OVERHEAD_TOKENS
    map_tok_budget = max(300, min(available - _MAPREDUCE_PARTIAL_NUM_PREDICT, _READ_PASS_TOKENS))
    suffix = f"\n\nInstruction: {instruction}\n\nAnswer for THIS FILE ONLY, concisely."
    # A part must not speak for the whole file: measured on a 5,281-line ASP
    # file, every part without the debug block answered "the file has no debug
    # differences", and the synthesis followed that majority.
    # The file comes first and the instruction last, and the cut points do not
    # depend on the instruction, so a second question on the same file resumes
    # each part from the server's prompt cache.
    part_suffix = (
        f"\n\nInstruction: {instruction}\n\nThis is ONE PART of a larger "
        "file. Answer for THIS PART ONLY. Answer EVERY point of the instruction, in "
        "order; keep any list to at most 10 short items so the answer fits. For a "
        "point this part does not cover, write 'not in this part'; never claim that "
        "the whole file lacks something."
    )
    partials: list[str] = []

    def mapped(header: str, content: str) -> str:
        out = _read_model_call(content, _MAPREDUCE_PARTIAL_NUM_PREDICT)
        cut = "\n[this partial was cut off at its token limit]" if _was_truncated(out) else ""
        return f"=== {header} ===\n{out}{cut}"

    for path, lf in files_data:
        block = f'«file path="{path}"»\n{lf}\n«/file»'
        try:
            if _count_tokens(block + suffix) <= map_tok_budget:
                partials.append(mapped(path, block + suffix))
                continue
            skel = _outline_text(path, lf)
            if skel and _count_tokens(skel + suffix) + 64 <= map_tok_budget:
                content = (
                    f'«outline path="{path}"»\n{skel}\n«/outline»'
                    f"\n\nInstruction: {instruction}\n\nThis is a signatures-only "
                    "skeleton (method bodies omitted). Answer for THIS FILE ONLY, concisely."
                )
                partials.append(mapped(f"{path} (outline)", content))
                continue
            # 64 tokens cover the «file … part i/n» framing around each chunk.
            chunks = _chunk_to_fit(lf, map_tok_budget - _READ_INSTRUCTION_RESERVE)
            for i, ch in enumerate(chunks):
                content = (f'«file path="{path}" part {i+1}/{len(chunks)}»\n'
                           f'{ch}\n«/file»' + part_suffix)
                partials.append(mapped(f"{path} part {i+1}/{len(chunks)}", content))
        except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
            return f"Model call failed during map pass on {path}: {e}"

    if len(partials) == 1:
        head, _, body = partials[0].partition("\n")
        return body or head

    joined = "\n\n".join(partials)
    reduce_msg = (
        f"These are partial analyses of separate files, or of separate parts of "
        f"one file:\n\n{joined}"
        f"\n\nInstruction: {instruction}\n\nSynthesize ONE coherent answer to the "
        "instruction. A fact reported by any part holds for its file; 'not in this "
        "part' only means that part lacks it, so never let it cancel a fact another "
        "part reports. If a partial was cut off and no part answers a point, say "
        "that point could not be determined. Do not repeat the per-file headers."
    )
    if _check_input_size(reduce_msg, NUM_CTX - READ_NUM_PREDICT, "partial summaries") is None:
        try:
            out = _read_model_call(reduce_msg, READ_NUM_PREDICT)
            return out + _cut_note(READ_NUM_PREDICT) if _was_truncated(out) else out
        except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
            return f"Model call failed during reduce pass: {e}"
    # Too many partials to synthesize in one pass: return them as-is.
    return joined


# ---------------------------------------------------------------------------
# local_outline
# ---------------------------------------------------------------------------
_METRICS_FILE = Path(__file__).resolve().parent / "local-mcp-metrics.jsonl"
_FAIL_MARKERS = ("REJECTED", "Model call failed", "could not be applied", "not reachable",
                 "Error:", "too large")


def _metered(fn):
    """Append one JSON line per tool call (no file contents): tool, seconds, ok,
    file count and the characters of parameters and result, which is what the
    Claude side pays for (~4 chars/token). Set LOCAL_MCP_METRICS=0 to disable."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = fn(*args, **kwargs)
        if os.environ.get("LOCAL_MCP_METRICS", "1") != "0":
            try:
                params = list(args) + list(kwargs.values())
                files = next((a for a in params if isinstance(a, list)), [])
                text = res if isinstance(res, str) else str(res)
                rec = {"ts": round(time.time(), 1), "tool": fn.__name__, "model": MODEL,
                       "secs": round(time.perf_counter() - t0, 2),
                       "ok": not any(m in text[:400] for m in _FAIL_MARKERS),
                       "files": len(files),
                       "param_chars": sum(len(a) if isinstance(a, str) else sum(len(x) for x in a if isinstance(x, str))
                                          for a in params if isinstance(a, (str, list))),
                       "result_chars": len(text)}
                with _METRICS_FILE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            except Exception:  # noqa: BLE001  metrics must never break a tool call
                _log.debug("metrics write failed", exc_info=True)
        return res

    return wrapper


@mcp.tool()
@_metered
def local_outline(files: list[str]) -> str:
    """Deterministic skeleton, no model call: signatures of .java/.py, functions of
    .sh, headings of .md, key shape of .json/.yaml. Cheaper than reading the file. files: absolute paths."""
    sections: list[str] = []
    for raw_path in files:
        p = Path(raw_path)
        if not p.exists():
            return f"Error: file not found: {raw_path}"
        if not p.is_file():
            return f"Error: not a regular file: {raw_path}"
        if p.suffix.lower() not in _OUTLINE_EXTS:
            return (
                f"Error: local_outline supports {sorted(_OUTLINE_EXTS)} only; "
                f"{raw_path} is unsupported. Use local_read for prose analysis."
            )
        try:
            lf, _eol, _raw = _read_file(p)
        except UnicodeDecodeError:
            return f"Error: {raw_path} is not UTF-8 text."
        except OSError as e:
            return f"Error reading {raw_path}: {e}"
        skel = _outline_text(raw_path, lf)
        if skel is None:
            if p.suffix.lower() == ".java" and _JAVA_PARSER is None:
                return (
                    "Error: Java outline needs tree-sitter, which is not installed. "
                    "Run via 'uv run server.py' (it declares the dependency) or use local_read."
                )
            return f"Error: could not extract an outline from {raw_path} (syntax error or empty)."
        sections.append(f"{raw_path}\n{skel}")
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# local_read
# ---------------------------------------------------------------------------
# Answer budget of one local_read call (D17): what Claude pays for is the
# answer, so it is short by default; a broad question gets a cut note.
READ_ANSWER_TOKENS = 360
# Identifier-like tokens in an answer: snake_case, camelCase/PascalCase with an
# inner capital, or a call "name(". Prose rarely has these, code answers do.
_IDENT_RE = re.compile(r"\b(?:[A-Za-z]+(?:_[A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Za-z_]\w*(?=\())")


def _ungrounded_identifiers(answer: str, files_data: list[tuple[str, str]]) -> list[str]:
    """Identifier-like names in the answer that appear in none of the input
    files or in the instruction: a small model that invents a function name is
    caught here, without trusting the model to cite anything."""
    corpus = "\n".join(lf for _, lf in files_data)
    seen: dict[str, None] = {}
    for m in _IDENT_RE.finditer(answer):
        name = m.group(0)
        if name not in corpus:
            seen[name] = None
    return list(seen)


@mcp.tool()
@_metered
def local_read(files: list[str], instruction: str) -> str:
    """Ask the local model ONE focused question about files; returns a short
    answer, never modifies files. Not for verbatim text (use Read)."""
    instruction = _normalize_instruction(instruction)

    if _RETRIEVAL_RE.search(instruction):
        return "Error: verbatim retrieval is not for local_read; use Read."

    files_data: list[tuple[str, str]] = []
    for raw_path in files:
        p = Path(raw_path)
        if not p.exists():
            return f"Error: file not found: {raw_path}"
        if not p.is_file():
            return f"Error: not a regular file: {raw_path}"
        try:
            lf, _eol, _raw = _read_file(p)
        except UnicodeDecodeError:
            return f"Error: {raw_path} is not UTF-8 text; use Read."
        except OSError as e:
            return f"Error reading {raw_path}: {e}"
        files_data.append((raw_path, lf))

    file_blocks = [f'«file path="{path}"»\n{lf}\n«/file»' for path, lf in files_data]
    # Files first, instruction last: a follow-up question on the same files
    # then resumes from the server's prompt cache.
    user_msg = "\n\n".join(file_blocks) + f"\n\nInstruction: {instruction}"
    user_msg = _maybe_no_think(user_msg)

    # When everything fits in one pass, a single pass is cheapest. Otherwise
    # map-reduce over free local calls instead of refusing the input. (Task-023)
    # The reply needs room too: the window covers prompt plus answer.
    single_limit = min(NUM_CTX - READ_NUM_PREDICT,
                       _READ_PASS_TOKENS + _PROMPT_OVERHEAD_TOKENS)
    if _check_input_size(user_msg, single_limit, f"{len(files)} file(s)") is not None:
        out = _read_mapreduce(files_data, instruction)
        bad = [n for n in _ungrounded_identifiers(out, files_data) if n not in instruction]
        if bad and not out.startswith(("Error", f"[{MODEL}]")):
            return f"[{MODEL}] REJECTED: names not in the files ({', '.join(bad[:3])}); use Read."
        return out

    try:
        raw = _call_model(
            MODEL,
            [{"role": "user", "content": user_msg}],
            system=READ_SYSTEM,
            num_ctx=NUM_CTX,
            num_predict=min(READ_NUM_PREDICT, READ_ANSWER_TOKENS),
            temperature=READ_TEMPERATURE,
        )
    except (httpx.HTTPError, IndexError, KeyError, ValueError) as e:
        return f"[{MODEL}] Model call failed: {e}"
    cut = _was_truncated(raw)
    raw = _strip_think_tags(raw)
    if _looks_looped(raw):
        return _loop_error("local_read", raw)
    bad = [n for n in _ungrounded_identifiers(raw, files_data) if n not in instruction]
    if bad:
        return f"[{MODEL}] REJECTED: names not in the files ({', '.join(bad[:3])}); use Read."
    return raw + _cut_note(min(READ_NUM_PREDICT, READ_ANSWER_TOKENS)) if cut else raw


# ---------------------------------------------------------------------------
# local_edit
# ---------------------------------------------------------------------------
@mcp.tool()
@_metered
def local_edit(
    files: list[str], instruction: str, context_files: list[str] | None = None
) -> str:
    """Edit existing files via the local model; contents never enter your context.
    Name exact identifiers and text. Include a removal verb (delete/remove) for
    large reductions. files: absolute paths, edited in place. context_files:
    read-only references."""
    # 0. Normalize instruction to English (no-op if already English)
    instruction = _normalize_instruction(instruction)

    # 1. Read inputs (preserve line endings, build allowlist of normalized paths)
    originals: dict[str, tuple[str, bytes, bytes]] = {}
    canonical: dict[str, str] = {}  # normalized -> original input string
    for raw_path in files:
        p = Path(raw_path)
        if not p.exists():
            return f"Error: file not found: {raw_path}"
        if not p.is_file():
            return f"Error: not a regular file: {raw_path}"
        try:
            lf, eol, raw = _read_file(p)
        except UnicodeDecodeError:
            return (
                f"Error: {raw_path} is not UTF-8 text (binary or unknown "
                "encoding); use the built-in Edit tool for this file."
            )
        except OSError as e:
            return f"Error reading {raw_path}: {e}"
        originals[raw_path] = (lf, eol, raw)
        canonical[_norm_path(raw_path)] = raw_path

    # 1b. Read read-only context files (consulted, never editable). (Task-012)
    context_block = ""
    if context_files:
        ctx_blocks, ctx_err = _read_context_blocks(context_files, "Edit")
        if ctx_blocks is None:
            return ctx_err
        context_block = _CONTEXT_PREAMBLE + "\n\n".join(ctx_blocks) + "\n\n"

    # 2. Build prompt; embed LF-normalized contents
    files_block = "\n\n".join(
        f'«file path="{path}"»\n{originals[path][0]}\n«/file»'
        for path in files
    )
    user_msg = f"{context_block}{files_block}\n\nInstruction: {instruction}"
    user_msg = _maybe_no_think(user_msg)

    label = f"{len(files)} file(s)"
    if context_files:
        label += f" + {len(context_files)} context file(s)"

    _log.debug(
        "local_edit: model=%s files=%s context=%s instruction=%r",
        MODEL, files, context_files or [], _bound(instruction, 300),
    )

    # The whole prompt (editable + context) must fit as input.
    size_err = _check_input_size(user_msg, NUM_CTX, label)
    if size_err:
        return size_err

    # Reserve room for the OUTPUT, which is only the editable files regenerated
    # in full (context files are never re-emitted). cap num_predict at the
    # context left after the whole input; reject if that is not enough to
    # re-emit the editable files. (Task-006, generalized for context in Task-012)
    # Byte-length bounds where they decide the same way as an exact count: a
    # small prompt leaves most of the window anyway, and a body under
    # EDIT_SR_MIN_TOKENS bytes is under that many tokens.
    estimated_input = _token_bound(user_msg, NUM_CTX // 4)
    editable_output_tokens = sum(_token_bound(originals[p][0], EDIT_SR_MIN_TOKENS) for p in files)
    edit_num_predict = max(256, (NUM_CTX - _PROMPT_OVERHEAD_TOKENS) - estimated_input)

    # 3a. Larger files: search/replace pairs instead of whole files (TensorFold).
    if PROVIDER == "tensorfold":  # always search/replace: never regenerate a whole file (D13)
        sr_system = EDIT_SR_SYSTEM + (f"\n{JAVA_RULES}" if _edit_system_for(files) != EDIT_SYSTEM else "")
        sr_changes, err = _call_sr_edit(
            user_msg, {p: originals[p][0] for p in files},
            min(_EDIT_SR_NUM_PREDICT, edit_num_predict), sr_system, instruction,
        )
        if sr_changes is None:
            return f"[{MODEL}] {err}"
        file_changes_raw = sr_changes
    elif edit_num_predict < editable_output_tokens:
        return (
            f"Error: {label} too large to regenerate in one pass "
            f"(input ~{estimated_input} tokens leaves room for ~{edit_num_predict} "
            f"output tokens, but the editable files need ~{editable_output_tokens} "
            f"within num_ctx={NUM_CTX}). Use the built-in Edit tool, or pass fewer "
            "context files."
        )
    else:
        # 3. Call model (with one automatic retry on parse failure). Java/Kotlin
        #    targets get the Java rules appended to the system prompt. (Task-021)
        file_changes_raw, err = _call_with_parse_retry(
            user_msg, files, num_predict=edit_num_predict,
            system=_edit_system_for(files),
        )
        if file_changes_raw is None:
            return f"[{MODEL}] {err}"

    # 4. Resolve emitted paths against the allowlist (Windows-aware normalize)
    file_changes: dict[str, str] = {}
    unknown: list[str] = []
    for emitted_path, content in file_changes_raw.items():
        norm = _norm_path(emitted_path)
        if norm not in canonical:
            unknown.append(emitted_path)
            continue
        file_changes[canonical[norm]] = content

    if unknown:
        _log.debug("rejected out-of-allowlist paths: %s", unknown)
        return (
            f"[{MODEL}] REJECTED; model emitted paths not in the input allowlist:\n"
            + "\n".join(f"  - {p}" for p in unknown)
            + "\nNo files were modified."
        )

    # 4b. The «file» parser drops the newline before «/file», so keep the
    #     original's final-newline state (also lets an unchanged file that the
    #     model re-emitted count as a no-op below).
    for path, content in file_changes.items():
        had_nl = originals[path][0].endswith("\n")
        if had_nl and content and not content.endswith("\n"):
            file_changes[path] = content + "\n"
        elif not had_nl and content.endswith("\n"):
            file_changes[path] = content.rstrip("\n")

    # 5. Identity no-op: silently drop unchanged files
    no_ops: list[str] = []
    for path in list(file_changes.keys()):
        if file_changes[path] == originals[path][0]:
            no_ops.append(path)
            del file_changes[path]

    # 6. Run guards on remaining file changes
    failures: list[str] = []
    for path, new_content in file_changes.items():
        original_lf = originals[path][0]
        ext = Path(path).suffix
        for check in (
            _check_non_empty(new_content),
            _check_special_tokens(new_content, original_lf),
            _check_truncation_markers(new_content, original_lf),
            _check_shrink(new_content, original_lf, instruction),
            _check_bracket_delta(new_content, original_lf, ext),
            _check_parses(new_content, ext),
        ):
            if check:
                failures.append(f"{path}: {check}")
        for jcheck in _check_java(new_content, original_lf, path, instruction):
            failures.append(f"{path}: {jcheck}")

    if failures:
        _log.debug(
            "guard rejections: %s; rejected content: %s",
            failures, {p: _bound(c, 500) for p, c in file_changes.items()},
        )
        return (
            f"[{MODEL}] REJECTED; guard-rail failures:\n"
            + "\n".join(f"  - {f}" for f in failures)
            + "\nNo files were modified."
        )

    if not file_changes:
        _log.debug(
            "no-op: all emitted content matched originals (unchanged=%s)",
            [Path(p).name for p in no_ops],
        )
        return "No changes proposed (model output matched originals)."

    # 7. Atomic apply with revert on failure
    written: list[str] = []
    try:
        for path, new_content in file_changes.items():
            eol = originals[path][1]
            _atomic_write(Path(path), _encode_with_eol(new_content, eol))
            written.append(path)
    except OSError as e:
        # Revert any successful writes by restoring original bytes
        for path in written:
            try:
                Path(path).write_bytes(originals[path][2])
            except OSError:
                pass
        msg = str(e)
        if isinstance(e, PermissionError):
            msg = f"file is locked or not writable ({e})"
        _log.warning("write failed (%s); reverted %d file(s)", e, len(written))
        return (
            f"[{MODEL}] REJECTED during apply; {msg}\n"
            f"All successful writes have been reverted. No files modified."
        )

    # Report by exception: Claude already knows the paths it passed, so on
    # all-success just give the count; only name the surprising no-op minority.
    summary = f"Modified {len(file_changes)} file(s)."
    if no_ops:
        summary += " Unchanged: " + ", ".join(Path(p).name for p in no_ops)
    _log.debug("local_edit applied: %s (written=%s)", summary, written)
    return summary


# ---------------------------------------------------------------------------
# local_write
# ---------------------------------------------------------------------------
@mcp.tool()
@_metered
def local_write(
    path: str, instruction: str, context_files: list[str] | None = None
) -> str:
    """Create a NEW file via the local model (stubs, boilerplate, scaffolds); never
    overwrites (use local_edit). path: absolute. instruction: concise spec naming
    exact identifiers. context_files: read-only references."""
    target = Path(path)
    if target.exists():
        return f"Error: path already exists (use local_edit instead): {path}"

    instruction = _normalize_instruction(instruction)

    context_block = ""
    if context_files:
        ctx_blocks, ctx_err = _read_context_blocks(context_files, "Write")
        if ctx_blocks is None:
            return ctx_err
        context_block = _CONTEXT_PREAMBLE + "\n\n".join(ctx_blocks) + "\n\n"

    user_msg = (
        f"{context_block}"
        f'Create a new file at the absolute path "{path}".\n\n'
        f"Instruction: {instruction}"
    )
    user_msg = _maybe_no_think(user_msg)

    if context_files:
        size_err = _check_input_size(
            user_msg, NUM_CTX, f"{len(context_files)} context file(s)"
        )
        if size_err:
            return size_err

    file_changes_raw, err = _call_with_parse_retry(
        user_msg, [path], system=_edit_system_for([path])
    )
    if file_changes_raw is None:
        return f"[{MODEL}] {err}"

    if len(file_changes_raw) != 1:
        return (
            f"[{MODEL}] REJECTED; local_write expects exactly 1 «file» block, "
            f"got {len(file_changes_raw)}."
        )

    emitted_path, content = next(iter(file_changes_raw.items()))
    if _norm_path(emitted_path) != _norm_path(path):
        return (
            f"[{MODEL}] REJECTED; model wrote to a different path than requested.\n"
            f"  requested: {path}\n  emitted:   {emitted_path}"
        )
    # The «file» parser drops the newline before «/file»; new files end with one.
    if content.strip() and not content.endswith("\n"):
        content += "\n"

    # Guards (no original; use absolute bracket balance)
    failures: list[str] = []
    for check in (
        _check_non_empty(content),
        _check_special_tokens(content, None),
        _check_truncation_markers(content, None),
        _check_bracket_delta(content, None, target.suffix),
        _check_parses(content, target.suffix),
    ):
        if check:
            failures.append(f"{path}: {check}")
    for jcheck in _check_java(content, None, path, instruction):
        failures.append(f"{path}: {jcheck}")
    if failures:
        return (
            f"[{MODEL}] REJECTED; guard-rail failures:\n"
            + "\n".join(f"  - {f}" for f in failures)
            + "\nFile was not created."
        )

    # Write (new file -> default to LF)
    try:
        _atomic_write(target, _encode_with_eol(content, b"\n"))
    except OSError as e:
        msg = f"file is locked or not writable ({e})" if isinstance(e, PermissionError) else str(e)
        return f"[{MODEL}] REJECTED during apply; {msg}\nFile was not created."

    line_count = content.count("\n") + (0 if content.endswith("\n") else 1)
    return f"Created {path} ({line_count} lines)"


if __name__ == "__main__":
    mcp.run()
