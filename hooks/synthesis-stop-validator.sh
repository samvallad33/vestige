#!/bin/bash
# synthesis-stop-validator.sh — optional Stop hook blocking uncomposed multi-memory lists (honors stop_hook_active)
set -euo pipefail

PY_BIN=""
for _cand in python3 python; do
  command -v "$_cand" >/dev/null 2>&1 && "$_cand" -I -c "import sys" >/dev/null 2>&1 && { PY_BIN="$_cand"; break; }
done
[ -n "$PY_BIN" ] || exit 0

INPUT="$(cat)"
RESULT="$(VESTIGE_STOP_IN="$INPUT" "$PY_BIN" -I -c '
import json, os, re, sys
try: d = json.loads(os.environ.get("VESTIGE_STOP_IN", "") or "{}")
except Exception: d = {}
transcript = str(d.get("transcript_path") or "")
if d.get("stop_hook_active") is True or not transcript or not os.path.isfile(transcript):
    sys.exit(0)
last_user = last_assistant = ""
try:
    with open(transcript, encoding="utf-8", errors="replace") as f:
        for raw in f:
            if not (line := raw.strip()): continue
            try: obj = json.loads(line)
            except Exception: continue
            role = obj.get("role") or obj.get("type", "")
            content = (obj.get("message") or {}).get("content", obj.get("content", ""))
            text = "\n".join(str(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") == "text") if isinstance(content, list) else (content if isinstance(content, str) else "")
            if role == "user" and text.strip(): last_user = text
            elif role == "assistant" and text.strip(): last_assistant = text
except Exception:
    sys.exit(0)

if not re.search(r"(submit|submission|final|ship|launch|deploy|commit|decide|decision|recommend|should i|should we|what should|purchase|buy|invest|architect|architecture|strategy|prep|prioriti|compose|tradeoff|trade-off|config|which (should|model|approach|one)|pick|choose|benchmark|competition|perform)", last_user, re.I):
    sys.exit(0)
if not re.search(r"(mem-[0-9a-f]{16}|memory|vestige|recall|causal_walk|curate|retriev|saved memor|stored memor|prior memor|fsrs|trust score)", last_assistant, re.I):
    sys.exit(0)

summary_pats = (r"mem-[a-f0-9]{16}", r"memory\s+[a-f0-9]{4,}", r"saved memory", r"according to memory", r"the memory (says|states|notes|indicates)", r"per memory", r"memories? (say|says|state|note|indicate)")
summary_hits = sum(len(re.findall(p, last_assistant, re.I)) for p in summary_pats)
comp_hits = len(re.findall(r"(compos|combin|together|concrete action|recommend(ation)?\s*[:\-]|never[- ]composed|the synthesis is|therefore|so the action is)", last_assistant, re.I))
print("BLOCK_SUMMARY" if summary_hits >= 3 and comp_hits == 0 else "PASS")
' 2>/dev/null || printf 'PASS')"

if [ "$RESULT" = "BLOCK_SUMMARY" ]; then
  cat >&2 <<'BLOCKMSG'
[STOP BLOCKED — VESTIGE SYNTHESIS VALIDATOR]

The response cites multiple memories but does not compose them into a decision.
Rewrite it so the retrieved evidence becomes:

1. Evidence: the memory facts (with full handle IDs) that matter.
2. Implication: what those facts change.
3. Action: the concrete recommendation.

Do not stop at "Memory A says X, Memory B says Y." Compose the evidence.
BLOCKMSG
  exit 2
fi
exit 0
