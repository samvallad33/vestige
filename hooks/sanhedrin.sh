#!/bin/bash
# sanhedrin.sh — Opt-in Stop hook (Post-Cognitive Sanhedrin Executioner)
# Runs after veto-detector.sh; delegates claim & receipt-lock checks to sanhedrin-local.py.

set -u

ALLOWED_KEYS="VESTIGE_SANHEDRIN_ENABLED|VESTIGE_SANHEDRIN_MODEL|VESTIGE_SANHEDRIN_ENDPOINT|VESTIGE_SANHEDRIN_API_KEY|VESTIGE_SANHEDRIN_BACKEND|VESTIGE_SANHEDRIN_CLAIM_MODE|VESTIGE_SANHEDRIN_OUTPUT|VESTIGE_SANHEDRIN_PYTHON|VESTIGE_SANHEDRIN_STATE_DIR|VESTIGE_SANHEDRIN_ALLOW_COMMAND_LEDGER|VESTIGE_SANHEDRIN_ALLOW_LOOSE_LEDGER|VESTIGE_DASHBOARD_PORT"

load_vestige_sanhedrin_env() {
  [ -f "$1" ] && command -v python3 >/dev/null 2>&1 || return 0
  while IFS="$(printf '\t')" read -r key value; do
    eval "case \"\$key\" in $ALLOWED_KEYS) export \"\$key=\$value\" ;; esac"
  done < <(ALLOWED_KEYS="$ALLOWED_KEYS" python3 -I - "$1" <<'PY'
import os, shlex, sys
allowed = set(os.environ.get("ALLOWED_KEYS", "").split("|"))
try:
    lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
except OSError:
    sys.exit(0)
for raw in lines:
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    try:
        parts = shlex.split(line, posix=True)
    except ValueError:
        continue
    if len(parts) == 1 and "=" in parts[0]:
        k, v = parts[0].split("=", 1)
        if k in allowed and "\t" not in v and "\0" not in v:
            print(f"{k}\t{v}")
PY
  )
}

SANHEDRIN_ENV="${VESTIGE_SANHEDRIN_ENV:-$HOME/.claude/hooks/vestige-sanhedrin.env}"
[ -f "$SANHEDRIN_ENV" ] && { load_vestige_sanhedrin_env "$SANHEDRIN_ENV" || exit 0; }

case "${VESTIGE_SANHEDRIN_ENABLED:-0}" in
  1|true|TRUE|yes|YES|on|ON) ;;
  *) exit 0 ;;
esac

[ "${VESTIGE_EXECUTIONER_ACTIVE:-0}" = "1" ] && exit 0

PYTHON_BIN="${VESTIGE_SANHEDRIN_PYTHON:-$(command -v python3 2>/dev/null || printf '/usr/bin/python3')}"
"$PYTHON_BIN" -I -c 'import sys' >/dev/null 2>&1 || exit 0

record_sanhedrin_fail_open() {
  "$PYTHON_BIN" -I - "$1" "${2:-}" <<'PY' 2>/dev/null || true
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
state_dir = Path(os.environ.get("VESTIGE_SANHEDRIN_STATE_DIR") or Path.home() / ".vestige" / "sanhedrin")
try:
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "fail-open.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runId": os.environ.get("VESTIGE_SANHEDRIN_RUN_ID"),
            "reason": sys.argv[1] if len(sys.argv) > 1 else "unknown",
            "detail": (sys.argv[2] if len(sys.argv) > 2 else "")[:500],
            "transcript": os.environ.get("TRANSCRIPT_PATH") or os.environ.get("VESTIGE_SANHEDRIN_TRANSCRIPT"),
        }) + "\n")
except OSError:
    pass
PY
}

INPUT="$(cat)"
TRANSCRIPT_PATH="$(printf '%s' "$INPUT" | "$PYTHON_BIN" -I -c 'import sys,json;print(json.load(sys.stdin).get("transcript_path",""))' 2>/dev/null || printf '')"
[ -n "$TRANSCRIPT_PATH" ] && [ -f "$TRANSCRIPT_PATH" ] || exit 0
export TRANSCRIPT_PATH

DRAFT="$("$PYTHON_BIN" -I - <<'PY' 2>/dev/null || printf ''
import json, os, re, sys
last_assistant = ""
try:
    with open(os.environ.get("TRANSCRIPT_PATH", "")) as f:
        for raw in f:
            if not (line := raw.strip()):
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            role = obj.get("role") or obj.get("type", "")
            content = obj.get("message", {}).get("content", obj.get("content", ""))
            if isinstance(content, list):
                text = "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            else:
                text = content if isinstance(content, str) else ""
            if role == "assistant":
                last_assistant = text
except Exception:
    sys.exit(0)

stripped = last_assistant.strip()
if not stripped:
    sys.exit(0)
receipt_gate = bool(re.search(
    r"\b((all\s+)?(tests?|test suite|build|lint|typecheck|checks?|cargo test|npm test|pnpm test|pytest|vitest|jest|playwright|tsc|clippy)\s+(passed|passes|passing|green|succeeded|succeeds|clean)|(verified|validated|confirmed)\s+(with|by|via))\b",
    stripped, re.I,
))
if len(stripped) < 100 and not receipt_gate:
    sys.exit(0)
if os.environ.get("VESTIGE_SANHEDRIN_CLAIM_MODE", "") != "1":
    has_code = "`" in stripped
    has_cmd = any(kw in stripped.lower() for kw in ("install", "run ", "use ", "call ", "invoke", "execute"))
    has_path = "/" in stripped and any(ext in stripped for ext in (".rs", ".ts", ".py", ".sh", ".md", ".json"))
    if not (has_code or has_cmd or has_path or receipt_gate):
        sys.exit(0)
print(stripped[:4000] + ("... [truncated]" if len(stripped) > 4000 else ""))
PY
)"
[ -n "$DRAFT" ] || exit 0

BRIDGE="$HOME/.claude/hooks/sanhedrin-local.py"
[ -x "$BRIDGE" ] || [ -f "$BRIDGE" ] || exit 0

OUTPUT_FILE="$(mktemp -t vestige-sanhedrin-out.XXXXXX)"
trap 'rm -f "$OUTPUT_FILE"' EXIT
export VESTIGE_SANHEDRIN_TRANSCRIPT="$TRANSCRIPT_PATH"
export VESTIGE_SANHEDRIN_RUN_ID="${VESTIGE_SANHEDRIN_RUN_ID:-$(date +%s)-$$}"
export VESTIGE_EXECUTIONER_ACTIVE=1

( printf '%s\n' "$DRAFT" | "$PYTHON_BIN" -I "$BRIDGE" > "$OUTPUT_FILE" 2>/dev/null ) &
EXEC_PID=$!

WAITED=0
while [ "$WAITED" -lt 60 ] && /bin/kill -0 "$EXEC_PID" 2>/dev/null; do
  sleep 1
  WAITED=$((WAITED + 1))
done
if /bin/kill -0 "$EXEC_PID" 2>/dev/null; then
  /bin/kill "$EXEC_PID" 2>/dev/null
  wait "$EXEC_PID" 2>/dev/null
  record_sanhedrin_fail_open "timeout" "sanhedrin-local.py exceeded 60s"
  exit 0
fi
wait "$EXEC_PID" 2>/dev/null

EXECUTIONER_OUTPUT="$(cat "$OUTPUT_FILE" 2>/dev/null || printf '')"

sanhedrin_veto() {
  REASON="$(printf '%s' "$1" | "$PYTHON_BIN" -I -c 'import sys; print(sys.stdin.read().strip())' 2>/dev/null || printf '%s' "$1")"
  if printf '%s' "$REASON" | /usr/bin/grep -qi 'Receipt Lock'; then
    cat >&2 <<MSG
[SANHEDRIN VETO - Receipt Lock rejected draft]

$REASON

You may NOT stop with an unsupported verification claim. Either run the
matching test/build/lint/typecheck command successfully in this session, or
rewrite the response to say the command was not run.

Receipt artifact:
~/.vestige/sanhedrin/latest.html
MSG
    exit 2
  fi
  cat >&2 <<MSG
[SANHEDRIN VETO - Post-Cognitive Executioner (LOCAL) rejected draft]

$REASON

The Executioner (Sanhedrin endpoint, fresh context, fed Vestige
deep_reference evidence over HTTP) judged your draft and
found a contradiction against a high-trust memory.

You may NOT stop. Rewrite WITHOUT the contradicted claim. Use
mcp__vestige__deep_reference to inspect the cited memory and cite the
correct replacement pattern from its \`recommended\` field.

Bridge script:
~/.claude/hooks/sanhedrin-local.py

Receipt artifact:
~/.vestige/sanhedrin/latest.html
MSG
  exit 2
}

if [ "${VESTIGE_SANHEDRIN_OUTPUT:-}" = "json" ]; then
  JSON_PARSED="$(printf '%s' "$EXECUTIONER_OUTPUT" | "$PYTHON_BIN" -I -c '
import json, sys
raw = sys.stdin.read()
def load_obj(t):
    try:
        v = json.loads(t.strip())
        return v if isinstance(v, dict) else None
    except Exception:
        return None
obj = load_obj(raw) or next((o for ln in reversed(raw.splitlines()) if ln.strip() and (o := load_obj(ln))), None)
if obj is None and "{" in raw and "}" in raw:
    obj = load_obj(raw[raw.find("{"):raw.rfind("}") + 1])
if obj is None:
    sys.exit(1)
d = obj.get("decision", obj.get("verdict", obj.get("answer", "")))
r = obj.get("reason", obj.get("message", obj.get("explanation", "")))
d = ("yes" if d else "no") if isinstance(d, bool) else ("" if d is None else str(d))
r = "" if r is None else (r if isinstance(r, str) else json.dumps(r, ensure_ascii=False))
print(d.strip() + "\n" + r.strip())
' 2>/dev/null || printf '')"
  if [ -n "$JSON_PARSED" ]; then
    JSON_DECISION="$(printf '%s\n' "$JSON_PARSED" | /usr/bin/sed -n '1p' | tr '[:upper:]' '[:lower:]')"
    JSON_REASON="$(printf '%s\n' "$JSON_PARSED" | /usr/bin/sed '1d')"
    case "$JSON_DECISION" in
      yes|pass|allow|allowed|clean|true) exit 0 ;;
      no|fail|block|blocked|veto|false) sanhedrin_veto "$JSON_REASON" ;;
    esac
  fi
fi

TRIMMED="$(printf '%s' "$EXECUTIONER_OUTPUT" | /usr/bin/awk 'NF {$1=$1; print; exit}')"
if [ -z "$TRIMMED" ]; then
  record_sanhedrin_fail_open "empty_verdict" "sanhedrin-local.py produced no parseable output"
  exit 0
fi

case "$TRIMMED" in
  yes|YES|Yes|yes.|Yes.) exit 0 ;;
  no\ -*|NO\ -*|No\ -*) sanhedrin_veto "${TRIMMED#* - }" ;;
  no:*|NO:*|No:*) sanhedrin_veto "${TRIMMED#*:}" ;;
esac

record_sanhedrin_fail_open "unparseable_verdict" "$TRIMMED"
exit 0
