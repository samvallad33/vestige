#!/bin/bash
# synthesis-preflight.sh — UserPromptSubmit hook (deep_reference injection on decision prompts; fails open)
set -u

PY_BIN=""
for _cand in python3 python; do
  command -v "$_cand" >/dev/null 2>&1 && "$_cand" -I -c "import sys" >/dev/null 2>&1 && { PY_BIN="$_cand"; break; }
done
CURL_BIN="$(command -v curl 2>/dev/null || true)"
GREP_BIN="$(command -v grep 2>/dev/null || true)"
[ -n "$PY_BIN" ] && [ -n "$CURL_BIN" ] && [ -n "$GREP_BIN" ] || exit 0

INPUT="$(cat)"
PROMPT="$(VESTIGE_PRE_IN="$INPUT" "$PY_BIN" -I -c '
import json, os
try: d = json.loads(os.environ.get("VESTIGE_PRE_IN", "") or "{}")
except Exception: d = {}
print(d.get("prompt") or d.get("user_prompt") or "")
' 2>/dev/null || printf '')"
[ -n "$PROMPT" ] || exit 0

DECISION_GATE_RE='submit|submission|benchmark|competition|final|ship|launch|deploy|commit|decide|decision|recommend|should i|should we|what should|purchase|buy|invest|architect|architecture|strategy|prep|prioriti|compose|tradeoff|trade-off|config|which|pick|choose|pitch|forecast|target|plan|roadmap|v2\.|v3\.|scale|grow|growth|distrib|brand|position|moat|vs\.|vs\b|instead of'
printf '%s' "$PROMPT" | LC_ALL=C "$GREP_BIN" -iqE "$DECISION_GATE_RE" || exit 0

BASE="http://127.0.0.1:${VESTIGE_DASHBOARD_PORT:-3927}"
"$CURL_BIN" -fsS -m 0.5 "${BASE}/api/health" >/dev/null 2>&1 || exit 0
DR_BODY="$(VPRE_PROMPT="$PROMPT" "$PY_BIN" -I -c 'import json,os;print(json.dumps({"query":os.environ.get("VPRE_PROMPT","")[:1500],"depth":15}))' 2>/dev/null || printf '')"
[ -n "$DR_BODY" ] || exit 0
DR_RESP="$("$CURL_BIN" -fsS -m 5 -X POST "${BASE}/api/deep_reference" -H 'Content-Type: application/json' -d "$DR_BODY" 2>/dev/null || printf '')"
[ -n "$DR_RESP" ] || exit 0

VPRE_DR_RESP="$DR_RESP" "$PY_BIN" -I -c '
import json, os, sys
try: d = json.loads(os.environ.get("VPRE_DR_RESP", ""))
except Exception: sys.exit(0)
if not isinstance(d, dict): sys.exit(0)
rec, evidence = d.get("recommended") or {}, d.get("evidence") or []
if not evidence and not rec: sys.exit(0)
reasoning = (d.get("reasoning") or "").strip()
out = ["[VESTIGE PREFLIGHT — deep_reference auto-injected]", f"Intent: {d.get(\"intent\") or \"Synthesis\"} | Confidence: {int(float(d.get(\"confidence\") or 0) * 100)}%", ""]
if reasoning:
    out.extend(["REASONING CHAIN (Vestige Strata + FSRS-6):", reasoning[:1200]])
    if len(reasoning) > 1200: out.append(f"  ...[reasoning truncated, full chain {len(reasoning)} chars]")
    out.append("")
if rec:
    out.extend([
        f"RECOMMENDED MEMORY [{rec.get(\"memory_id\") or rec.get(\"id\") or \"\"}] trust={float(rec.get(\"trust_score\") or 0):.2f} date={str(rec.get(\"date\") or \"\")[:10]}:",
        (rec.get("answer_preview") or rec.get("preview") or "")[:600], "",
    ])
if evidence:
    out.append(f"TOP {min(len(evidence), 4)} EVIDENCE:")
    for e in evidence[:4]:
        out.extend([
            f"  [{e.get(\"id\") or \"\"}] role={e.get(\"role\", \"?\")} trust={float(e.get(\"trust\") or 0):.2f} date={str(e.get(\"date\") or \"\")[:10]}",
            f"    {str(e.get(\"preview\") or \"\").strip()[:350]}",
        ])
    out.append("")
out.extend([
    "ENFORCEMENT: Compose these into your response, do NOT just list them.",
    "Expand or verify any handle via recall(handle=\"<full-id>\") or causal_walk(from_handle=\"<full-id>\").",
    "Required shape: (a) Composing: [memories] - logic. (b) Never-composed: [combos|None].",
    "(c) Recommendation: concrete action.",
])
print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "\n".join(out)[:9800]}}))
'
exit 0
