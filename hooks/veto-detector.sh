#!/bin/bash
# veto-detector.sh — Stop hook checking veto-pattern & deprecated-pattern triggers (honors stop_hook_active; fails open)
set -u

PY_BIN=""
for _cand in python3 python; do
  command -v "$_cand" >/dev/null 2>&1 && "$_cand" -I -c "import sys" >/dev/null 2>&1 && { PY_BIN="$_cand"; break; }
done
CURL_BIN="$(command -v curl 2>/dev/null || true)"
[ -n "$PY_BIN" ] && [ -n "$CURL_BIN" ] || exit 0

INPUT="$(cat)"
TRANSCRIPT_PATH="$(VESTIGE_VETO_IN="$INPUT" "$PY_BIN" -I -c '
import json, os
try: d = json.loads(os.environ.get("VESTIGE_VETO_IN", "") or "{}")
except Exception: d = {}
print("" if d.get("stop_hook_active") is True else str(d.get("transcript_path") or ""))
' 2>/dev/null || printf '')"
[ -n "$TRANSCRIPT_PATH" ] && [ -f "$TRANSCRIPT_PATH" ] || exit 0

PORT="${VESTIGE_DASHBOARD_PORT:-3927}"
"$CURL_BIN" -fsS -m 0.5 "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1 || exit 0
VETO_V1="$("$CURL_BIN" -fsS -m 1.5 "http://127.0.0.1:${PORT}/api/memories?tag=veto-pattern&limit=50" 2>/dev/null || printf '{}')"
VETO_V2="$("$CURL_BIN" -fsS -m 1.5 "http://127.0.0.1:${PORT}/api/memories?tag=deprecated-pattern&limit=50" 2>/dev/null || printf '{}')"

RESULT="$(TRANSCRIPT_PATH="$TRANSCRIPT_PATH" VETO_V1="$VETO_V1" VETO_V2="$VETO_V2" "$PY_BIN" -I -c '
import json, os, re, sys
seen, vetoes = set(), []
for var in ("VETO_V1", "VETO_V2"):
    try: vdata = json.loads(os.environ.get(var, "") or "{}")
    except Exception: continue
    for m in (vdata.get("memories") or []):
        mid = str(m.get("id") or "")
        if not mid or mid in seen or not (set(m.get("tags") or []) & {"veto-pattern", "deprecated-pattern", "suppressed"}):
            continue
        for raw_t in re.findall(r"(?:VETO_TRIGGER|TRIGGER PHRASE|TRIGGER|FORBIDDEN|DEPRECATED|NEVER):\s*(.+?)(?:\n|$)", m.get("content") or ""):
            if len(t := raw_t.strip().strip("`\"\x27 ")) >= 3:
                seen.add(mid)
                vetoes.append((float(m.get("retentionStrength") or 0), mid, t))
                break
if not vetoes: sys.exit(0)
last_assistant = ""
try:
    with open(os.environ.get("TRANSCRIPT_PATH", ""), encoding="utf-8", errors="replace") as f:
        for raw in f:
            if not (line := raw.strip()): continue
            try: obj = json.loads(line)
            except Exception: continue
            role = obj.get("role") or obj.get("type", "")
            content = (obj.get("message") or {}).get("content", obj.get("content", ""))
            text = "\n".join(str(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") == "text") if isinstance(content, list) else (content if isinstance(content, str) else "")
            if role == "assistant" and text.strip(): last_assistant = text
except Exception:
    sys.exit(0)
hits = sorted([v for v in vetoes if v[0] >= 0.5 and re.search(r"(?i)" + re.escape(v[2]), last_assistant)], reverse=True)
if hits:
    ret, mid, trig = hits[0]
    print(f"VETO_HIT\t{mid}\t{trig}\t{int(ret * 100)}")
' 2>/dev/null || printf '')"

[ -n "$RESULT" ] || exit 0
NODE_ID="$(printf '%s' "$RESULT" | cut -f2)"
TRIGGER="$(printf '%s' "$RESULT" | cut -f3)"
RETENTION="$(printf '%s' "$RESULT" | cut -f4)"
cat >&2 <<VETO_MSG
[VESTIGE VETO — deprecated or vetoed pattern detected in draft]

Contradicts suppressed/vetoed memory node ${NODE_ID} (trust ${RETENTION}%).
Trigger phrase detected: "${TRIGGER}"

Rewrite WITHOUT the flagged pattern and verify the replacement via:
  recall(handle="${NODE_ID}")
VETO_MSG
exit 2
