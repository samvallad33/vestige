#!/bin/bash
# vestige-pulse-daemon.sh — UserPromptSubmit hook polling /api/changelog (20m rate limit; fails open)
set -u

PY_BIN=""
for _cand in python3 python; do
  command -v "$_cand" >/dev/null 2>&1 && "$_cand" -I -c "import sys" >/dev/null 2>&1 && { PY_BIN="$_cand"; break; }
done
CURL_BIN="$(command -v curl 2>/dev/null || true)"
[ -n "$PY_BIN" ] && [ -n "$CURL_BIN" ] || exit 0

STATE_DIR="${VESTIGE_PULSE_STATE_DIR:-${TMPDIR:-/tmp}/vestige-pulse-daemon}"
mkdir -p "$STATE_DIR"
LAST_FIRE_FILE="$STATE_DIR/last_fire"
SESSION_ID_FILE="$STATE_DIR/session_id"

INPUT="$(cat)"
SESSION_ID="$(VESTIGE_PULSE_IN="$INPUT" "$PY_BIN" -I -c 'import json,os;print((json.loads(os.environ.get("VESTIGE_PULSE_IN","") or "{}") if os.environ.get("VESTIGE_PULSE_IN","").strip().startswith("{") else {}).get("session_id") or "")' 2>/dev/null || printf '')"
NOW=$(date +%s 2>/dev/null || echo 0)
if [ -f "$LAST_FIRE_FILE" ]; then
  LAST_FIRE=$(cat "$LAST_FIRE_FILE" 2>/dev/null || echo 0)
  LAST_SESSION=$(cat "$SESSION_ID_FILE" 2>/dev/null || echo "")
  [ "$LAST_SESSION" = "$SESSION_ID" ] && [ $((NOW - LAST_FIRE)) -lt 1200 ] && exit 0
fi

PORT="${VESTIGE_DASHBOARD_PORT:-3927}"
"$CURL_BIN" -fsS -m 0.5 "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1 || exit 0
SINCE_UTC="$("$PY_BIN" -I -c 'from datetime import datetime,timedelta,timezone;print((datetime.now(timezone.utc)-timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ"))' 2>/dev/null || true)"
[ -n "$SINCE_UTC" ] || exit 0
RESULT="$("$CURL_BIN" -fsS -m 2 "http://127.0.0.1:${PORT}/api/changelog?start=${SINCE_UTC}&limit=50" 2>/dev/null || printf '')"
[ -n "$RESULT" ] || exit 0

JSON_OUT="$(VESTIGE_CHANGELOG_JSON="$RESULT" "$PY_BIN" -I -c '
import json, os, sys
def as_int(v):
    try: return int(v)
    except (TypeError, ValueError): return 0
try: data = json.loads(os.environ.get("VESTIGE_CHANGELOG_JSON", ""))
except Exception: sys.exit(0)
if not isinstance(data, dict): sys.exit(0)
insight = ""
for ev in (data.get("events") or []):
    if not isinstance(ev, dict): continue
    et, p = ev.get("type", ""), (ev.get("data") if isinstance(ev.get("data"), dict) else ev)
    if et in ("DreamCompleted", "dream", "consolidation") and (ins := as_int(p.get("insights_generated") or p.get("insightsGenerated"))) > 0:
        conn = as_int(p.get("connections_persisted") or p.get("connectionsPersisted") or p.get("connections_found") or p.get("connectionsFound") or (p.get("stats") or {}).get("connections"))
        insight = f"DREAM: {ins} insights, {conn} new connections surfaced. Inspect via curate(action=\"dream\") or causal_walk."; break
    if et in ("ConnectionDiscovered", "connection"):
        src = str(p.get("source_id") or p.get("sourceId") or p.get("source") or "")
        tgt = str(p.get("target_id") or p.get("targetId") or p.get("target") or "")
        if src and tgt:
            insight = f"CONNECTION: New causal edge [{src}] <-> [{tgt}] discovered. Inspect via recall(handle=\"{src}\") or causal_walk(from_handle=\"{tgt}\")."; break
    if et in ("BackfillCompleted", "backfill") and (mid := str(p.get("memory_id") or p.get("memoryId") or "")):
        rid = str(p.get("receipt_id") or p.get("receiptId") or "")
        insight = f"RSB: Retroactive salience raised {mid} (receipt {rid}). Inspect via recall(handle=\"{mid}\")."; break
if not insight: sys.exit(0)
msg = f"[VESTIGE PULSE — autonomous insight from the cognitive engine]\n\n{insight}\n\nSurface this naturally if relevant to the current task."
print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": msg}}))
' 2>/dev/null || printf '')"

[ -n "$JSON_OUT" ] || exit 0
echo "$NOW" > "$LAST_FIRE_FILE"
echo "$SESSION_ID" > "$SESSION_ID_FILE"
printf '%s\n' "$JSON_OUT"
exit 0
