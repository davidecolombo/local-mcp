#!/usr/bin/env bash
# setup-project.sh -- Bash equivalent of Setup-Project.ps1
#
# Configures a project so Claude Code uses the local-mcp server
# (qwen3-coder:30b) for file edits and writes. Idempotent: safe to re-run.
#
# Creates / merges:
#   <project>/.claude/settings.json   -- manages permissions.deny
#   <project>/CLAUDE.md               -- appends a guidance block delimited by markers
#
# With --remove, the inverse: pulls the managed entries out of the deny array
# and removes the marker block from CLAUDE.md, leaving everything else intact.
#
# Requires: bash 4+, python3 (stdlib json only).
#
# Usage:
#   setup-project.sh [-p|--path DIR] [-r|--remove] [-h|--help]
#
# Examples:
#   ~/.claude/local-mcp/setup-project.sh
#   ~/.claude/local-mcp/setup-project.sh --path ~/dev/my-project
#   ~/.claude/local-mcp/setup-project.sh --remove

set -Eeuo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2; exit 2' ERR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DENY_ENTRIES=()
# Full set of entries this script has ever managed; used to prune stale denies
# from projects set up with an older version of this script.
MANAGED_DENY_ENTRIES=(Edit Write)
BEGIN_MARKER='<!-- BEGIN local-mcp -->'
END_MARKER='<!-- END local-mcp -->'

CLAUDE_MD_BODY=$(cat <<'EOF'
## local-mcp tools

Route file operations to save tokens. With local-mcp tools, file contents stay server-side; Claude only sees short summaries. Instructions can be in any language (translated server-side).

**Editing decision:**
- File NOT yet in context + non-trivial change -> `local_edit` (saves reading + writing tokens)
- File already in context OR small surgical fix -> `Edit` (diff-only, no external model risk)

| Task | Tool | Notes |
|------|------|-------|
| Need an interface / signatures, not bodies | `local_outline` | Deterministic, no model call; a few hundred tokens vs the whole file. Prefer over `Read` for "what does this class expose" (.java/.py). |
| Edit (file not in context) | `local_edit` | Sends paths + instruction; file never enters Claude context. |
| Edit (file in context / small fix) | `Edit` | Diff-only; cheaper and more reliable than an external model call. |
| Create new files | `local_write` | Only when instruction is much shorter than the output. Use `Write` for dictated content. |
| Analyze / summarize files | `local_read` | Read-only; returns analysis text. Good for code review, pattern search. NEVER use to retrieve verbatim content; use `Read` for that. |
| Short snippets (no file dest) | `local_snippet` | Output costs Claude tokens. Use sparingly. |

Delete and rename are not local-mcp tools (they save no tokens); use the built-in tools or `Bash`.

**Spring/Java boilerplate** (JPA entity, Spring Data repository, `@RestController` + DTO, `@Service`, `@Configuration` bean, mapper, test stub) from a one-line spec -> `local_write`: the large annotated output never enters Claude's context.

**Cheapest order (save the most tokens):**
- If the result lands in a file, never let its bytes touch context: prefer the one-line-return tools (`local_edit`/`local_write`) over the text-return tools (`local_read`/`local_snippet`).
- Fix in one call: give `local_edit` a diagnostic instruction ("fix the off-by-one that skips the last element") instead of `local_read` -> reason -> `local_edit`. Use `local_read` only when you need the *answer* in context.
- Describe intent / end-state; do not dictate line-by-line content to `local_edit`.
- Need a dependency's shape? `local_outline` it, or pass it as `context_files` to `local_edit`/`local_write` rather than `Read`-ing it into context.

**Trust tool results.** Do not re-read files to verify unless the tool returned `REJECTED` or `Error`.
EOF
)
CLAUDE_MD_BLOCK="${BEGIN_MARKER}"$'\n'"${CLAUDE_MD_BODY}"$'\n'"${END_MARKER}"

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

if [[ -t 1 ]]; then
    C_CYAN=$'\033[36m'; C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'
    C_GRAY=$'\033[90m'; C_RED=$'\033[31m'; C_OFF=$'\033[0m'
else
    C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_GRAY=''; C_RED=''; C_OFF=''
fi

say() { printf '%s%s%s\n' "$1" "$2" "$C_OFF"; }

usage() {
    sed -n '2,/^[^#]/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"
}

# ---------------------------------------------------------------------------
# JSON helper (python3, stdlib only). Prints one |-separated status line.
#   apply  <file> <deny,csv> <managed,csv>
#   remove <file> <deny,csv>
# ---------------------------------------------------------------------------

read -r -d '' PY_JSON <<'PY' || true
import json, os, sys

def csv(s):
    return [x for x in s.split(",") if x]

def load(path):
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    if not raw.strip():
        return {}
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("%s: top-level JSON value is not an object" % path)
    return obj

def save(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")

def as_list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, list) else [v]

def apply(path, deny, managed):
    if not os.path.exists(path):
        save(path, {"permissions": {"deny": deny}})
        return "created"
    obj = load(path)
    perms = obj.setdefault("permissions", {})
    if not isinstance(perms, dict):
        raise ValueError("'permissions' is not an object")
    existing = as_list(perms.get("deny"))
    pruned = [e for e in existing if e in managed and e not in deny]
    kept = [e for e in existing if e not in pruned]
    added = [e for e in deny if e not in kept]
    perms["deny"] = kept + added
    if not added and not pruned:
        return "uptodate"
    save(path, obj)
    return "updated|%s|%s" % (", ".join(added), ", ".join(pruned))

def remove(path, deny):
    if not os.path.exists(path):
        return "nofile"
    obj = load(path)
    perms = obj.get("permissions")
    if perms is None:
        return "noperms"
    if not isinstance(perms, dict) or "deny" not in perms:
        return "nodeny"
    existing = as_list(perms["deny"])
    filtered = [e for e in existing if e not in deny]
    if len(filtered) == len(existing):
        return "nomanaged"
    if filtered:
        perms["deny"] = filtered
    else:
        del perms["deny"]
    if not perms:
        del obj["permissions"]
    if not obj:
        os.remove(path)
        return "deleted"
    save(path, obj)
    return "updated"

try:
    op, path = sys.argv[1], sys.argv[2]
    if op == "apply":
        print(apply(path, csv(sys.argv[3]), csv(sys.argv[4])))
    else:
        print(remove(path, csv(sys.argv[3])))
except Exception as e:
    sys.stderr.write("ERROR: %s\n" % e)
    sys.exit(1)
PY

py_json() { python3 -I -c "$PY_JSON" "$@"; }

join_csv() { local IFS=,; printf '%s' "$*"; }

# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

# Read a file verbatim (command substitution would strip trailing newlines).
# Sets global CONTENT (no subshell, so nothing gets stripped).
read_file() {
    CONTENT=$(cat -- "$1"; printf x)
    CONTENT=${CONTENT%x}
}

# Trim trailing / leading CR+LF from $1 into global TRIMMED.
rtrim_nl() { TRIMMED=$1; while [[ $TRIMMED == *$'\n' || $TRIMMED == *$'\r' ]]; do TRIMMED=${TRIMMED%?}; done; }
ltrim_nl() { TRIMMED=$1; while [[ $TRIMMED == $'\n'* || $TRIMMED == $'\r'* ]]; do TRIMMED=${TRIMMED#?}; done; }

# ---------------------------------------------------------------------------
# settings.json
# ---------------------------------------------------------------------------

apply_settings() {
    mkdir -p -- "$CLAUDE_DIR"
    local result status added removed parts
    result=$(py_json apply "$SETTINGS_PATH" "$(join_csv "${DENY_ENTRIES[@]}")" "$(join_csv "${MANAGED_DENY_ENTRIES[@]}")")
    IFS='|' read -r status added removed <<<"$result"
    case $status in
        created)  say "$C_GREEN"  "[+] Created .claude/settings.json" ;;
        uptodate) say "$C_GRAY"   "[=] .claude/settings.json deny already up to date" ;;
        updated)
            parts=''
            [[ -z ${added:-} ]]   || parts="added: $added"
            [[ -z ${removed:-} ]] || parts="${parts:+$parts; }removed: $removed"
            say "$C_YELLOW" "[~] Updated .claude/settings.json ($parts)"
            ;;
    esac
}

remove_settings() {
    local status
    status=$(py_json remove "$SETTINGS_PATH" "$(join_csv "${DENY_ENTRIES[@]}")")
    case $status in
        nofile)    say "$C_GRAY"   "[=] .claude/settings.json does not exist, nothing to remove" ;;
        noperms)   say "$C_GRAY"   "[=] .claude/settings.json has no permissions key, nothing to remove" ;;
        nodeny)    say "$C_GRAY"   "[=] .claude/settings.json has no permissions.deny, nothing to remove" ;;
        nomanaged) say "$C_GRAY"   "[=] .claude/settings.json deny contained none of the managed entries" ;;
        deleted)   say "$C_YELLOW" "[-] Removed empty .claude/settings.json" ;;
        updated)   say "$C_YELLOW" "[~] Updated .claude/settings.json (removed managed deny entries)" ;;
    esac
}

# ---------------------------------------------------------------------------
# CLAUDE.md
# ---------------------------------------------------------------------------

apply_claude_md() {
    if [[ ! -e $CLAUDE_MD_PATH ]]; then
        printf '%s\n' "$CLAUDE_MD_BLOCK" > "$CLAUDE_MD_PATH"
        say "$C_GREEN" "[+] Created CLAUDE.md"
        return
    fi

    local content before rest existing after sep
    read_file "$CLAUDE_MD_PATH"; content=$CONTENT

    if [[ $content == *"$BEGIN_MARKER"* ]]; then
        before=${content%%"$BEGIN_MARKER"*}
        rest=${content:${#before}}                 # starts at BEGIN marker
        if [[ $rest == *"$END_MARKER"* ]]; then
            existing=${rest%%"$END_MARKER"*}$END_MARKER
            after=${rest:${#existing}}
            if [[ $existing == "$CLAUDE_MD_BLOCK" ]]; then
                say "$C_GRAY" "[=] CLAUDE.md local-mcp block already up to date"
                return
            fi
            printf '%s%s%s' "$before" "$CLAUDE_MD_BLOCK" "$after" > "$CLAUDE_MD_PATH"
            say "$C_YELLOW" "[~] Updated CLAUDE.md (replaced existing local-mcp block)"
            return
        fi
    fi

    sep=''
    if [[ -n $content ]]; then
        if [[ $content == *$'\n' ]]; then sep=$'\n'; else sep=$'\n\n'; fi
    fi
    printf '%s%s%s\n' "$content" "$sep" "$CLAUDE_MD_BLOCK" > "$CLAUDE_MD_PATH"
    say "$C_YELLOW" "[~] Updated CLAUDE.md (appended local-mcp block)"
}

remove_claude_md() {
    if [[ ! -e $CLAUDE_MD_PATH ]]; then
        say "$C_GRAY" "[=] CLAUDE.md does not exist, nothing to remove"
        return
    fi

    local content before rest after new
    read_file "$CLAUDE_MD_PATH"; content=$CONTENT

    if [[ $content != *"$BEGIN_MARKER"* ]]; then
        say "$C_GRAY" "[=] CLAUDE.md has no local-mcp block, nothing to remove"
        return
    fi
    before=${content%%"$BEGIN_MARKER"*}
    rest=${content:${#before}}
    if [[ $rest != *"$END_MARKER"* ]]; then
        say "$C_GRAY" "[=] CLAUDE.md has no local-mcp block, nothing to remove"
        return
    fi
    after=${rest#*"$END_MARKER"}

    rtrim_nl "$before"; before=$TRIMMED
    ltrim_nl "$after";  after=$TRIMMED

    if [[ -n $before && -n $after ]]; then
        new=$before$'\n\n'$after
    else
        new=$before$after
    fi

    if [[ -z ${new//[[:space:]]/} ]]; then
        rm -f -- "$CLAUDE_MD_PATH"
        say "$C_YELLOW" "[-] Removed empty CLAUDE.md"
    else
        [[ $new == *$'\n' ]] || new+=$'\n'
        printf '%s' "$new" > "$CLAUDE_MD_PATH"
        say "$C_YELLOW" "[~] Updated CLAUDE.md (removed local-mcp block)"
    fi
}

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

PROJECT_PATH=$PWD
REMOVE=0

while (($#)); do
    case $1 in
        -p|--path)
            [[ $# -ge 2 ]] || { echo "ERROR: $1 requires a value" >&2; exit 2; }
            PROJECT_PATH=$2; shift 2 ;;
        --path=*)   PROJECT_PATH=${1#*=}; shift ;;
        -r|--remove) REMOVE=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required (used for JSON editing)" >&2; exit 2; }

if [[ ! -d $PROJECT_PATH ]]; then
    echo "Project path not found: $PROJECT_PATH" >&2
    exit 1
fi

PROJECT_ROOT=$(cd -- "$PROJECT_PATH" && pwd -P)
CLAUDE_DIR=$PROJECT_ROOT/.claude
SETTINGS_PATH=$CLAUDE_DIR/settings.json
CLAUDE_MD_PATH=$PROJECT_ROOT/CLAUDE.md

say "$C_CYAN" "Target project: $PROJECT_ROOT"

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if ((REMOVE)); then
    remove_settings
    remove_claude_md
    say "$C_CYAN" "Done -- local-mcp configuration removed from project."
else
    apply_settings
    apply_claude_md
    say "$C_CYAN" "Done -- restart Claude Code in this project for settings to take effect."
fi
