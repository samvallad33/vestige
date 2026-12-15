#!/usr/bin/env python3
"""Shared Sanhedrin claim-ledger, receipt, and appeal helpers (dependency-free)."""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import os
import re
from pathlib import Path
from typing import Any

STATE_DIR = Path(os.environ.get("VESTIGE_SANHEDRIN_STATE_DIR") or Path.home() / ".vestige" / "sanhedrin")
RECEIPTS_DIR = STATE_DIR / "receipts"
LATEST_JSON = STATE_DIR / "latest.json"
LATEST_HTML = STATE_DIR / "latest.html"
APPEALS_JSONL = STATE_DIR / "appeals.jsonl"
COMMAND_RECEIPTS_JSONL = STATE_DIR / "command-receipts.jsonl"
FAIL_OPEN_JSONL = STATE_DIR / "fail-open.jsonl"
SUPPORTED_RECEIPT_SCHEMA = "vestige.sanhedrin.receipt.v1"

VERIFICATION_RE = re.compile(
    r"\b((all\s+)?(tests?|test suite|build|lint|typecheck|checks?|cargo test|npm test|pnpm test|"
    r"pytest|vitest|jest|playwright|tsc|clippy)\s+(passed|passes|passing|green|succeeded|succeeds|clean)|"
    r"(verified|validated|confirmed)\s+(with|by|via)\s+[`']?([^`'\n]+)[`']?)\b",
    re.IGNORECASE,
)
VERIFICATION_HEDGE_LEFT_RE = re.compile(
    r"\b(i\s+(think|believe|guess|suspect)|maybe|might|may\s+have|possibly|probably|apparently|"
    r"let\s+me\s+verify|need\s+to\s+verify|will\s+verify|should\s+verify|"
    r"not\s+sure|unverified|without\s+running)\b[^.;:!?]{0,80}$",
    re.IGNORECASE,
)
COMMAND_FAMILY_PATTERNS = {
    "syntax": re.compile(r"\b(py_compile|compileall|bash\s+-n|node\s+--check|ast\.parse\s*\()", re.I),
    "test": re.compile(r"\b(pytest|cargo\s+test|npm\s+(run\s+)?test|pnpm\s+(run\s+)?test|vitest|jest|playwright\s+test)\b", re.I),
    "build": re.compile(r"\b(cargo\s+build|npm\s+(run\s+)?build|pnpm\s+(run\s+)?build|next\s+build|vite\s+build)\b", re.I),
    "lint": re.compile(r"\b(cargo\s+clippy|npm\s+(run\s+)?lint|pnpm\s+(run\s+)?lint|eslint|ruff|flake8)\b", re.I),
    "typecheck": re.compile(r"\b(tsc|svelte-check|mypy|pyright|cargo\s+check)\b", re.I),
}
COMMAND_EXIT_RE = re.compile(
    r"(exit[_ -]?code|status|returncode|rc)[\"':=\s]+(-?\d+)|"
    r"Error:\s*Exit code\s*(-?\d+)|Process exited with code\s*(-?\d+)",
    re.I,
)
CLAUDE_TOOL_NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
_HARD_USER_PATTERNS = (
    r"\b(attended|graduated|studied|enrolled|accepted|worked|works|employed|hired)\b",
    r"\b(was\s+born|born\s+in|born\s+on|birthdate|birthday)\b",
    r"\b(won|placed|ranked|scored|earned|raised|sold|founded|launched)\b",
    r"\b(prize|award|payout|grant|scholarship|degree|gpa|employer|school|university|college|birth\s+date)\b",
    r"\$[0-9]",
)
_SHELL_TOOLS = {"bash", "shell", "exec_command"}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)


def stable_id(text: str, prefix: str = "sr") -> str:
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"


def claim_fingerprint(text: str) -> str:
    normalized = re.sub(r"[`'\"$]", "", re.sub(r"\s+", " ", text.lower()).strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def strip_non_assertive_regions(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text[:16_384], flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", " ", text)
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"“[^”\n]*”|‘[^’\n]*’", " ", text)
    text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(">"))
    return re.sub(r'(^|[\s([{])"[^"\n]+"(?=([\s.,;:!?)}\]]|$))', r"\1 ", text)


def is_asserted_verification_claim(text: str) -> bool:
    match = VERIFICATION_RE.search(text)
    return bool(match and VERIFICATION_HEDGE_LEFT_RE.search(text[max(0, match.start() - 100) : match.start()]) is None)


def is_hard_user_claim(text: str) -> bool:
    return bool(
        re.search(r"\b(Sam|you|your|I|my)\b", text, re.I)
        and any(re.search(p, text, re.I) for p in _HARD_USER_PATTERNS)
    )


def split_claims(draft: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", strip_non_assertive_regions(draft))
    return [
        t for c in chunks if (t := c.strip(" -\t"))
        and (len(t) >= 18 or is_asserted_verification_claim(t) or is_hard_user_claim(t))
    ][:24]


def detect_claim_type(text: str) -> str:
    low = text.lower()
    if is_asserted_verification_claim(text):
        return "receipt_lock"
    if is_hard_user_claim(text) or any(w in low for w in ("won", "prize", "ranked", "placed", "score", "graduated", "worked at")):
        return "hard_user_claim"
    if any(w in low for w in ("should", "could", "recommend", "plan", "target", "estimate")):
        return "advice"
    if "`" in text or "/" in text or re.search(r"\bv?\d+\.\d+", text):
        return "technical"
    return "general"


def infer_subject(text: str) -> str:
    if re.search(r"\b(Sam|you|your)\b", text, re.I):
        return "Sam"
    if re.search(r"\b(test|pytest|cargo test|npm test|pnpm test|vitest|jest)\b", text, re.I):
        return "test receipt"
    if re.search(r"\b(build|lint|typecheck|clippy|tsc)\b", text, re.I):
        return "command receipt"
    return "draft"


def new_manifest(draft: str) -> dict[str, Any]:
    draft_id = stable_id(draft, "draft")
    claims = [
        {
            "id": f"c{i:03d}",
            "text": text,
            "fingerprint": claim_fingerprint(text),
            "class": (ctype := detect_claim_type(text)),
            "subject": infer_subject(text),
            "risk": "hard" if ctype == "receipt_lock" else "normal",
            "evidence_state": "unchecked",
            "decision": "pending",
            "precedent": [],
            "fix": "",
            "appeal": {"status": "open", "actions": ["stale", "wrong", "too_strict"]},
        }
        for i, text in enumerate(split_claims(draft), start=1)
    ]
    ts = now_iso()
    return {
        "schema": SUPPORTED_RECEIPT_SCHEMA,
        "id": stable_id(f"{draft_id}:{ts}", "receipt"),
        "draftId": draft_id,
        "createdAt": ts,
        "overall": "pass",
        "verdictBar": "PASS",
        "summary": "No blocking claim issues found.",
        "draftPreview": draft[:1000],
        "claims": claims,
        "receipts": [],
        "source": {"stateDir": str(STATE_DIR), "transcript": os.environ.get("VESTIGE_SANHEDRIN_TRANSCRIPT")},
    }


def command_families_for_claim(text: str) -> list[str]:
    low = text.lower()
    checks = (
        ("syntax", bool(re.search(r"\bsyntax\b", low))),
        ("test", any(w in low for w in ("test", "pytest", "vitest", "jest", "playwright"))),
        ("build", any(w in low for w in ("build", "compiled", "compile"))),
        ("lint", any(w in low for w in ("lint", "clippy", "eslint", "ruff"))),
        ("typecheck", any(w in low for w in ("typecheck", "tsc", "mypy", "pyright", "cargo check"))),
    )
    return [name for name, matched in checks if matched] or ["check"]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            if (line := raw.strip()) and isinstance(obj := json.loads(line), dict):
                items.append(obj)
    except (OSError, json.JSONDecodeError):
        pass
    return items


def load_command_receipts() -> list[dict[str, Any]]:
    if transcript := os.environ.get("VESTIGE_SANHEDRIN_TRANSCRIPT"):
        return extract_transcript_receipts(Path(transcript))
    return load_jsonl(COMMAND_RECEIPTS_JSONL) if os.environ.get("VESTIGE_SANHEDRIN_ALLOW_COMMAND_LEDGER") == "1" else []


def extract_transcript_receipts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    receipts: list[dict[str, Any]] = []
    pending: dict[str, dict[str, Any]] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return receipts
    loose = os.environ.get("VESTIGE_SANHEDRIN_ALLOW_LOOSE_LEDGER") == "1"
    for line in lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        receipts.extend(extract_structured_receipts(obj, pending))
        if loose and (command := extract_command(blob := json.dumps(obj, ensure_ascii=False))):
            ec = extract_exit_code(blob)
            receipts.append({
                "source": "transcript",
                "command": command,
                "exitCode": ec,
                "success": ec == 0 if ec is not None else None,
                "timestamp": obj.get("timestamp") or obj.get("created_at") or now_iso(),
            })
    return receipts


def _parse_args_dict(args: Any) -> dict[str, Any]:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args if isinstance(args, dict) else {}


def extract_structured_receipts(
    obj: dict[str, Any],
    pending_commands: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    ts = obj.get("timestamp") or obj.get("created_at") or now_iso()
    receipts = extract_codex_receipts(obj, pending_commands, ts)
    content = obj.get("message", {}).get("content", obj.get("content", ""))
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "tool_use" and str(block.get("name", "")).lower() in _SHELL_TOOLS:
            tid = str(block.get("id") or "")
            inp = block.get("input") if isinstance(block.get("input"), dict) else {}
            cmd = str(inp.get("command") or inp.get("cmd") or "")
            if tid and cmd:
                pending_commands[tid] = {"source": "transcript", "toolUseId": tid, "command": cmd, "timestamp": ts}
        elif btype == "tool_result" and (tid := str(block.get("tool_use_id") or "")) in pending_commands:
            rec = dict(pending_commands[tid])
            ec = extract_exit_code(stringify_tool_result(block))
            is_err = bool(block.get("is_error"))
            rec["exitCode"] = ec if ec is not None else (1 if is_err else 0)
            rec["success"] = rec["exitCode"] == 0 and not is_err
            rec["timestamp"] = ts
            receipts.append(rec)

    if isinstance(tr := obj.get("toolUseResult"), dict) and (cmd := str(obj.get("command") or tr.get("command") or "")):
        raw_ec = tr.get("exitCode") if tr.get("exitCode") is not None else tr.get("exit_code")
        try:
            ec = int(raw_ec) if raw_ec is not None else None
        except (TypeError, ValueError):
            ec = extract_exit_code(json.dumps(tr, ensure_ascii=False))
        is_err = bool(tr.get("is_error") or tr.get("interrupted"))
        receipts.append({
            "source": "transcript",
            "command": cmd,
            "exitCode": ec if ec is not None else (1 if is_err else 0),
            "success": ec == 0 if ec is not None else not is_err,
            "timestamp": ts,
        })
    return receipts


def extract_codex_receipts(
    obj: dict[str, Any],
    pending_commands: dict[str, dict[str, Any]],
    timestamp: str,
) -> list[dict[str, Any]]:
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return []
    ptype = payload.get("type")
    name = str(payload.get("name") or "").lower()
    cid = str(payload.get("call_id") or "")
    if ptype == "function_call" and cid:
        args = _parse_args_dict(payload.get("arguments"))
        if name in _SHELL_TOOLS and (cmd := str(args.get("cmd") or args.get("command") or "")):
            pending_commands[cid] = {"source": "codex-transcript", "toolUseId": cid, "command": cmd, "timestamp": timestamp}
        elif name == "write_stdin" and (sr := pending_commands.get(f"session:{args.get('session_id')}")):
            pending_commands[cid] = dict(sr)
    if ptype == "function_call_output" and cid in pending_commands:
        rec = dict(pending_commands[cid])
        output = str(payload.get("output") or "")
        if running := re.search(r"Process running with session ID\s+(\d+)", output):
            pending_commands[f"session:{running.group(1)}"] = rec
            return []
        ec = extract_exit_code(output)
        rec.update(exitCode=ec, success=(ec == 0 if ec is not None else None), timestamp=timestamp)
        return [rec]
    return []


def stringify_tool_result(block: dict[str, Any]) -> str:
    content = block.get("content", "")
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def extract_command(blob: str) -> str | None:
    for key in ("cmd", "command"):
        if match := re.search(rf'"{key}"\s*:\s*"([^"]+)"', blob):
            return bytes(match.group(1), "utf-8").decode("unicode_escape")
    match = CLAUDE_TOOL_NAME_RE.search(blob)
    return match.group(1) if match and match.group(1).lower() in _SHELL_TOOLS else None


def extract_exit_code(blob: str) -> int | None:
    if not (match := COMMAND_EXIT_RE.search(blob)):
        return None
    try:
        return int(match.group(2) or match.group(3) or match.group(4))
    except ValueError:
        return None


def receipt_matches_family(receipt: dict[str, Any], family: str) -> bool:
    pat = COMMAND_FAMILY_PATTERNS.get(family)
    return bool(pat and pat.search(str(receipt.get("command") or "")))


def apply_receipt_lock(manifest: dict[str, Any]) -> str | None:
    receipts = load_command_receipts()
    manifest["receipts"] = receipts[-20:]
    appeals = load_appeals()

    for claim in manifest["claims"]:
        if claim["class"] != "receipt_lock":
            continue
        missing: list[str] = []
        failed: tuple[str, dict[str, Any]] | None = None
        supported: list[tuple[str, dict[str, Any]]] = []
        families = command_families_for_claim(claim["text"])
        if families == ["check"]:
            families = [f for f in COMMAND_FAMILY_PATTERNS if any(receipt_matches_family(r, f) for r in receipts)] or ["check"]
        for family in families:
            matching = [r for r in receipts if receipt_matches_family(r, family)]
            latest = matching[-1] if matching else None
            if latest is None:
                missing.append(family)
            elif latest.get("success") is not True:
                failed = (family, latest)
                break
            else:
                supported.append((family, latest))

        if failed is not None:
            family, latest = failed
            claim.update(
                evidence_state="failed_receipt" if latest.get("success") is False else "unknown_receipt",
                decision="veto",
                fix=f"Replace the claim with: I do not have a successful {family} receipt for this session.",
            )
            claim["precedent"].append({
                "type": "command",
                "summary": f"Latest {family} command did not produce a successful receipt.",
                "command": latest.get("command"),
                "exitCode": latest.get("exitCode"),
            })
            manifest.update(overall="veto", verdictBar="VETO", summary="Receipt Lock blocked a contradicted verification claim.")
            return f"Receipt Lock: Draft claims {family} passed, but latest {family} receipt is not successful."

        if missing and is_appealed(claim, appeals):
            claim.update(evidence_state="appealed", decision="appealed")
            claim["precedent"].append({"type": "appeal", "summary": "Prior appeal suppresses this missing-receipt veto."})
            manifest.update(overall="pass_with_warnings", verdictBar="APPEALED", summary="Prior appeal suppressed a Receipt Lock veto.")
            continue

        if missing:
            flist = ", ".join(missing)
            claim.update(
                evidence_state="missing_receipt",
                decision="veto",
                fix=f"Replace the claim with: I do not have recorded {flist} receipt(s) for this session.",
            )
            claim["precedent"].append({
                "type": "receipt_lock",
                "summary": f"No {flist} command receipt found in this session.",
                "source": "transcript/command ledger",
            })
            manifest.update(overall="veto", verdictBar="VETO", summary="Receipt Lock blocked an unsupported verification claim.")
            return f"Receipt Lock: Draft claims {flist} passed, but no {flist} command receipt exists."

        claim.update(evidence_state="supported", decision="pass")
        for family, latest in supported:
            claim["precedent"].append({
                "type": "command",
                "summary": f"{family} receipt found.",
                "command": latest.get("command"),
                "exitCode": latest.get("exitCode"),
            })
    return None


def first_relevant_claim(manifest: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (c for c in manifest["claims"] if c["decision"] in {"pending", "pass_unverified"}),
        manifest["claims"][0] if manifest["claims"] else None,
    )


def apply_model_verdict(manifest: dict[str, Any], verdict: str, evidence: str = "") -> str:
    low = verdict.strip().lower()
    if low == "yes" or low.startswith("yes "):
        if manifest["overall"] != "veto":
            has_appealed = any(c["decision"] == "appealed" for c in manifest["claims"])
            has_unchecked = any(c["decision"] == "pending" for c in manifest["claims"])
            manifest["overall"] = "pass_with_warnings" if has_unchecked or has_appealed else "pass"
            manifest["verdictBar"] = "APPEALED" if has_appealed else ("NOTE" if has_unchecked else "PASS")
            manifest["summary"] = "Prior appeal suppressed a Sanhedrin veto." if has_appealed else "Sanhedrin found no blocking contradiction."
        for claim in manifest["claims"]:
            if claim["decision"] == "pending":
                claim.update(decision="pass_unverified", evidence_state="out_of_scope")
        return "yes"

    reason = verdict.split(" - ", 1)[1] if " - " in verdict else verdict
    candidate = first_relevant_claim(manifest)
    if candidate and is_appealed(candidate, load_appeals()):
        candidate.update(decision="appealed", evidence_state="appealed")
        candidate["precedent"].append({"type": "appeal", "summary": "Prior appeal suppresses this model veto."})
        manifest.update(overall="pass_with_warnings", verdictBar="APPEALED", summary="Prior appeal suppressed the Sanhedrin veto.")
        return "yes"

    if candidate:
        candidate.update(
            decision="veto",
            evidence_state="contradicted",
            fix="Remove or qualify the contradicted claim using the cited Vestige precedent.",
        )
        candidate["precedent"].append({"type": "vestige", "summary": reason[:500], "evidence": evidence[:1000]})
    manifest.update(overall="veto", verdictBar="VETO", summary=reason[:500])
    return verdict


def load_appeals() -> list[dict[str, Any]]:
    return load_jsonl(APPEALS_JSONL)


def is_appealed(claim: dict[str, Any], appeals: list[dict[str, Any]]) -> bool:
    fp = claim.get("fingerprint")
    return bool(fp and any(
        a.get("claimFingerprint") == fp
        and a.get("reason") in {"stale", "wrong", "too_strict"}
        and a.get("status", "active") == "active"
        for a in appeals
    ))


def write_text_atomic(path: Path, content: str) -> None:
    ensure_dirs()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def save_manifest(manifest: dict[str, Any]) -> None:
    ensure_dirs()
    json_blob = json.dumps(manifest, indent=2)
    rendered = render_receipt_html(manifest)
    write_text_atomic(RECEIPTS_DIR / f"{manifest['id']}.json", json_blob)
    write_text_atomic(LATEST_JSON, json_blob)
    write_text_atomic(RECEIPTS_DIR / f"{manifest['id']}.html", rendered)
    write_text_atomic(LATEST_HTML, rendered)


def record_fail_open(reason: str, detail: str = "", transcript: str | None = None) -> None:
    ensure_dirs()
    event = {
        "timestamp": now_iso(),
        "runId": os.environ.get("VESTIGE_SANHEDRIN_RUN_ID") or stable_id(f"{now_iso()}:{os.getpid()}", "run"),
        "reason": reason,
        "detail": detail[:500],
        "transcript": transcript or os.environ.get("VESTIGE_SANHEDRIN_TRANSCRIPT"),
    }
    try:
        with FAIL_OPEN_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def render_receipt_html(manifest: dict[str, Any]) -> str:
    esc = html.escape
    claims = "".join(
        "<section class='claim'>"
        f"<div class='meta'>{esc(str(c.get('decision')))} / {esc(str(c.get('evidence_state')))}</div>"
        f"<h2>{esc(str(c.get('text')))}</h2>"
        f"<p><strong>Fix:</strong> {esc(str(c.get('fix') or 'No change required.'))}</p>"
        "<p><strong>Appeal:</strong> stale | wrong | too_strict</p>"
        "<ul>" + "".join(f"<li>{esc(str(p.get('summary', p)))}</li>" for p in c.get("precedent", [])) + "</ul>"
        "</section>"
        for c in manifest.get("claims", [])
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>Vestige Veto Receipt</title>"
        "<style>body{margin:0;background:#050509;color:#e7e7f4;font-family:Inter,ui-sans-serif,system-ui;padding:32px}"
        ".bar{display:inline-flex;gap:10px;align-items:center;border:1px solid #6d5dfc66;border-radius:8px;padding:10px 14px;background:#171528}"
        ".status{font-weight:800;color:#fff;letter-spacing:.08em}"
        ".claim{margin-top:18px;border:1px solid #ffffff1a;border-radius:8px;padding:16px;background:#0e0f18}"
        ".meta{font-size:12px;color:#a8a8c8;text-transform:uppercase;letter-spacing:.08em}"
        "h1{font-size:24px;margin:18px 0 4px}h2{font-size:16px;line-height:1.4}p,li{color:#c7c7dd}</style></head><body>"
        f"<div class='bar'><span>Verdict</span><span class='status'>{esc(str(manifest.get('verdictBar', 'PASS')))}</span></div>"
        f"<h1>Veto Receipt</h1><p>{esc(str(manifest.get('summary', '')))}</p>{claims}</body></html>"
    )


def appeal_latest(reason: str, note: str = "", claim_id: str | None = None) -> dict[str, Any]:
    if not LATEST_JSON.exists():
        raise FileNotFoundError(str(LATEST_JSON))
    manifest = json.loads(LATEST_JSON.read_text(encoding="utf-8"))
    claims = manifest.get("claims", [])
    claim = (next((c for c in claims if c.get("id") == claim_id), None) if claim_id else None) or next(
        (c for c in claims if c.get("decision") == "veto"), claims[0] if claims else None
    )
    if claim is None:
        raise ValueError("latest receipt has no claims")
    appeal = {
        "timestamp": now_iso(),
        "receiptId": manifest.get("id"),
        "claimId": claim.get("id"),
        "claimFingerprint": claim.get("fingerprint"),
        "claim": claim.get("text"),
        "reason": reason,
        "note": note,
        "status": "active",
    }
    ensure_dirs()
    with APPEALS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(appeal) + "\n")
    claim["appeal"].update(status="appealed", lastReason=reason)
    manifest.update(overall="appealed", verdictBar="APPEALED", summary=f"Appealed as {reason}.")
    save_manifest(manifest)
    return appeal
