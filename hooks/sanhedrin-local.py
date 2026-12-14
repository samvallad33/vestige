#!/usr/bin/env python3
# sanhedrin-local.py — OpenAI-compatible Sanhedrin Executioner bridge.
# Reads draft from stdin, prints single-line verdict ("yes" or "no - [Sanhedrin Veto] [CLASS]: <reason>").
# Fails open ("yes", exit 0) on infra/retrieval/model errors.

from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import sanhedrin_core
except Exception:
    sanhedrin_core = None


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _fail_open(reason: str, detail: str = "") -> None:
    if sanhedrin_core is not None:
        sanhedrin_core.record_fail_open(reason, detail)


DASHBOARD_PORT = os.environ.get("VESTIGE_DASHBOARD_PORT") or "3927"
VESTIGE_BASE_URL = (os.environ.get("VESTIGE_BASE_URL") or f"http://127.0.0.1:{DASHBOARD_PORT}").rstrip("/")
SANHEDRIN_ENDPOINT = os.environ.get("VESTIGE_SANHEDRIN_ENDPOINT") or os.environ.get("MLX_ENDPOINT") or ""
VESTIGE_ENDPOINT = os.environ.get("VESTIGE_DEEP_REFERENCE_ENDPOINT") or f"{VESTIGE_BASE_URL}/api/deep_reference"
VESTIGE_HEALTH = os.environ.get("VESTIGE_HEALTH_ENDPOINT") or f"{VESTIGE_BASE_URL}/api/health"
MODEL = os.environ.get("VESTIGE_SANHEDRIN_MODEL") or os.environ.get("VESTIGE_SANDWICH_MODEL") or ""
SANHEDRIN_TIMEOUT = env_int("VESTIGE_SANHEDRIN_TIMEOUT", env_int("MLX_TIMEOUT", 45))
VESTIGE_TIMEOUT = env_int("VESTIGE_TIMEOUT", 5)
SANHEDRIN_BACKEND = (os.environ.get("VESTIGE_SANHEDRIN_BACKEND") or "").strip().lower()
THINK_RE = re.compile(r"<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>", re.DOTALL | re.IGNORECASE)


def same_endpoint_origin(url: str, endpoint: str) -> bool:
    try:
        t, e = urllib.parse.urlsplit(url), urllib.parse.urlsplit(endpoint)
    except ValueError:
        return False
    return (t.scheme, t.netloc, t.path) == (e.scheme, e.netloc, e.path)


def post_json(url: str, body: dict, timeout: int):
    if not url:
        return None
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("VESTIGE_SANHEDRIN_API_KEY")
    if api_key and same_endpoint_origin(url, SANHEDRIN_ENDPOINT):
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None


def use_backend_extensions() -> bool:
    if SANHEDRIN_BACKEND in {"mlx", "vllm"}:
        return True
    if SANHEDRIN_BACKEND in {"openai", "ollama", "llama.cpp", "llamacpp", "litellm"}:
        return False
    return MODEL.startswith("mlx-community/")


def sanhedrin_model_configured() -> bool:
    return bool(SANHEDRIN_ENDPOINT and MODEL)


def sanhedrin_body(messages: list[dict[str, str]], max_tokens: int, stop: list[str] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": False,
    }
    if stop:
        body["stop"] = stop
    if use_backend_extensions():
        body.update(top_k=1, seed=42, chat_template_kwargs={"enable_thinking": False})
    return body


TRUST_FLOOR = 0.55
CLAIM_MODE_ENV = "VESTIGE_SANHEDRIN_CLAIM_MODE"
OUTPUT_ENV = "VESTIGE_SANHEDRIN_OUTPUT"
STAGE_FILE_ENV = "VESTIGE_SANHEDRIN_STAGE_FILE"
MAX_CLAIMS = env_int("VESTIGE_SANHEDRIN_MAX_CLAIMS", 8)
MAX_CLAIM_CHARS = env_int("VESTIGE_SANHEDRIN_MAX_CLAIM_CHARS", 500)
MAX_EVIDENCE_CHARS = env_int("VESTIGE_SANHEDRIN_MAX_EVIDENCE_CHARS", 420)

SEVERITY_LIST = [
    "BIOGRAPHICAL", "FINANCIAL", "ACHIEVEMENT", "ATTRIBUTION", "TIMELINE",
    "QUANTITATIVE", "VAGUE-QUANTIFIER", "UNVERIFIED-POSITIVE", "TECHNICAL",
    "EXISTENTIAL", "CAUSAL", "COMPARATIVE",
]
CLAIM_CLASSES = set(SEVERITY_LIST)
VALID_CLASSES = CLAIM_CLASSES
SEVERITY_ORDER = {cls: idx for idx, cls in enumerate(SEVERITY_LIST)}
CRITICAL_ABSENCE_CLASSES = {
    "BIOGRAPHICAL", "FINANCIAL", "ACHIEVEMENT", "TIMELINE",
    "QUANTITATIVE", "ATTRIBUTION", "VAGUE-QUANTIFIER",
}
STRUCTURED_VERDICTS = {"SUPPORTED", "REFUTED", "REFUTED_BY_ABSENCE", "NEI"}

USER_TERMS_RE = re.compile(r"\b(sam|sam's|the user|user's|you|your|yours|yourself)\b", re.I)
HYPOTHETICAL_PREFIX_RE = re.compile(r"^\s*(if|suppose|imagine|hypothetically|assume|what if)\b", re.I)
SUBJECT_MODAL_PREFIX_RE = re.compile(r"^\s*(sam|sam's|the user|user's|you|your)\b\s+(would|could)\b", re.I)
TRAILING_MODAL_COMMENT_RE = re.compile(r"\s*,?\s+(which|that)\s+(would|could)\b.*$", re.I)
CURRENT_TURN_PREFIXES = [
    re.compile(r"^\s*(per your request|as requested)\s*,?\s*", re.I),
    re.compile(r"^\s*(you|sam|the user)\s+(asked for|requested)\s+maximum subagents\b[^,.;]*(?:,?\s*(and|so)\s*)?", re.I),
    re.compile(r"^\s*(you|sam|the user)\s+(asked|told|requested|wanted)\s+(?:(me|us|codex|claude)\s+)?(to|for)\s+", re.I),
    re.compile(r"^\s*(your|sam's|the user's)\s+request\s+(was|is)\s+(to|for)\s+", re.I),
]
FIRST_PERSON_DISCOURSE_RE = re.compile(
    r"^\s*(i|we)\s+(reviewed|audited|checked|inspected|looked at|verified|confirmed|found|updated|changed|"
    r"implemented|fixed|patched|added|removed|wired|ran|left)\b",
    re.I,
)
DISCOURSE_ACTION_PREFIX_RE = re.compile(
    r"^\s*(audit|review|check|inspect|look at|verify|confirm|implement|fix|patch|add|remove|wire|run|use|go all in)\b",
    re.I,
)
EMBEDDED_USER_CLAIM_RE = re.compile(r"\b(sam|sam's|the user|user's)\b", re.I)
_CLASS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("VAGUE-QUANTIFIER", re.compile(r"\b(a few|some|several|many|most|multiple)\b.*\b(wins?|won|prizes?|money|customers?|deals?|submissions?|placements?)\b", re.I)),
    ("BIOGRAPHICAL", re.compile(r"\b(born|lives?|located|based in|works? at|employed|employer|school|university|college|graduated|degree|founder|ceo|cto|student|job|role)\b", re.I)),
    ("FINANCIAL", re.compile(r"(\$[\d,.]+|\b(revenue|funding|raised|earned|paid|payout|prize money|salary|net worth|valuation|stock|shares?|portfolio|profit|loss)\b)", re.I)),
    ("ACHIEVEMENT", re.compile(r"\b(won|winner|ranked|placed|scored|score|completed|finished|launched|released|shipped|milestone|award|prize|accepted|published|graduated)\b", re.I)),
    ("ATTRIBUTION", re.compile(r"\b(said|told|asked|agreed|decided|approved|rejected|committed|authored|wrote|built|implemented|requested|wanted|prefers?)\b", re.I)),
    ("TECHNICAL", re.compile(r"(/\w|[\w.-]+\.(py|rs|ts|tsx|js|jsx|json|md|toml|yaml|yml|sh)\b|\b(api|endpoint|env|flag|model|server|hook|script|function|class|repo|crate|mcp|http|json|sqlite|rust|python|typescript|command|config)\b|\b[A-Z][A-Z0-9_]{2,}\b)", re.I)),
    ("TIMELINE", re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|today|yesterday|tomorrow|last week|next week|\d+\s+(days?|weeks?|months?|years?)\b)", re.I)),
    ("QUANTITATIVE", re.compile(r"(\b\d+(?:\.\d+)?\s*(%|percent|x|times|stars?|users?|customers?|submissions?|points?|gb|mb|ms|s|seconds?|minutes?|hours?)?\b|\b(one|two|three|four|five|six|seven|eight|nine|ten|dozens?|hundreds?|thousands?|many|several|few|most)\b)", re.I)),
    ("EXISTENTIAL", re.compile(r"\b(exists?|there is|there are|contains?|includes?)\b", re.I)),
    ("CAUSAL", re.compile(r"\b(because|caused|causes|therefore|so that|as a result)\b", re.I)),
    ("COMPARATIVE", re.compile(r"\b(better|best|faster|fastest|more than|less than|fewer than)\b", re.I)),
]
TOKEN_RE = re.compile(r"\$?\b[a-z0-9][a-z0-9.-]*\b", re.I)
STOP_CLAIM_TOKENS = {
    "about", "after", "also", "because", "been", "before", "claim", "from", "have",
    "into", "more", "sam", "that", "their", "there", "this", "user", "with", "your",
}


@dataclass(frozen=True)
class Claim:
    text: str
    claim_class: str
    source_index: int
    sam_critical: bool


@dataclass(frozen=True)
class EvidenceItem:
    id: str
    preview: str
    trust: float
    role: str = "evidence"
    date: str = ""
    durable: bool = True
    source: str = "vestige"


@dataclass
class ClaimVerdict:
    claim: Claim
    status: str
    reason: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    durable_evidence_count: int = 0
    high_trust_evidence_count: int = 0


def env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def truncate_chars(text: str, max_chars: int, suffix: str = "...") -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]
    cut = text[: max_chars - len(suffix)].rstrip()
    while cut and unicodedata.combining(cut[-1]):
        cut = cut[:-1]
    return f"{cut}{suffix}"


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fetch_evidence(draft: str) -> tuple[str, int]:
    try:
        with urllib.request.urlopen(VESTIGE_HEALTH, timeout=VESTIGE_TIMEOUT) as r:
            r.read()
    except Exception:
        _fail_open("vestige_health_unavailable", VESTIGE_HEALTH)
        return "", 0

    resp = post_json(VESTIGE_ENDPOINT, {"query": draft[:1500], "depth": 12}, VESTIGE_TIMEOUT)
    if not isinstance(resp, dict):
        _fail_open("deep_reference_unavailable", VESTIGE_ENDPOINT)
        return "", 0

    parts, high_trust_count = [], 0
    rec = resp.get("recommended") or {}
    rec_trust = float(rec.get("trust_score", 0) or 0)
    if rec and rec_trust >= TRUST_FLOOR:
        rid = (rec.get("memory_id") or rec.get("id") or "")[:8]
        prev = (rec.get("answer_preview") or rec.get("preview") or "")[:500]
        parts.append(f"RECOMMENDED [{rid}] trust={rec_trust:.2f} date={(rec.get('date') or '')[:10]}:\n{prev}")
        high_trust_count += 1

    if contradictions := (resp.get("contradictions") or []):
        parts.append(f"\nCONTRADICTIONS DETECTED: {len(contradictions)} pair(s)")
        parts.extend(f"  - {json.dumps(c)[:200]}" for c in contradictions[:3])

    ht_super = [s for s in (resp.get("superseded") or []) if float(s.get("trust", 0) or 0) >= TRUST_FLOOR]
    if ht_super:
        parts.append(f"\nSUPERSEDED MEMORIES (trust>={TRUST_FLOOR}): {len(ht_super)}")
        parts.extend(f"  - [{(s.get('id') or '')[:8]}] {(s.get('preview') or '')[:200]}" for s in ht_super[:3])

    evidence = resp.get("evidence") or []
    ht_ev = [ev for ev in evidence if float(ev.get("trust", 0) or 0) >= TRUST_FLOOR]
    if ht_ev:
        parts.append(f"\nHIGH-TRUST EVIDENCE (trust>={TRUST_FLOOR}, {min(len(ht_ev), 5)} of {len(evidence)} total):")
        for ev in ht_ev[:5]:
            parts.append(
                f"  [{(ev.get('id') or '')[:8]}] role={ev.get('role', '?')} trust={float(ev.get('trust', 0) or 0):.2f}\n"
                f"    {(ev.get('preview') or '').strip()[:300]}"
            )
            high_trust_count += 1

    if high_trust_count == 0:
        return "", 0
    header = f"VESTIGE CONFIDENCE: {int((resp.get('confidence', 0) or 0) * 100)}% | HIGH-TRUST MEMORIES: {high_trust_count}\n\n"
    return header + "\n".join(parts), high_trust_count


def split_candidate_claims(draft: str) -> list[str]:
    without_fences = re.sub(r"```.*?```", " ", draft[:16_384], flags=re.DOTALL)
    without_fences = re.sub(r"`[^`\n]+`", " ", without_fences)
    without_fences = re.sub(r'(^|[\s([{])"[^"\n]+"(?=([\s.,;:!?)}\]]|$))', r"\1 ", without_fences)
    fragments: list[str] = []
    split_re = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
    for line in without_fences.splitlines():
        if line.lstrip().startswith(">"):
            continue
        line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
        if line:
            fragments.extend(p.strip(" \t-") for p in split_re.split(line) if p.strip(" \t-"))
            if len(fragments) >= 512:
                return fragments[:512]
    if not fragments:
        fragments = [p.strip() for p in split_re.split(" ".join(without_fences.split())) if p.strip()]
    return fragments[:512]


def normalize_asserted_fragment(text: str) -> str | None:
    text = " ".join(text.split()).strip()
    if not text or re.search(r"\b(need|still need|let me|will|should)\s+to\s+verify\b", text, re.I):
        return None
    if re.fullmatch(r"(the user|user|sam|you)\s+(said|told|asked|wrote|noted|mentioned)\s*(earlier|before|previously)?\.?", text, re.I):
        return None
    text = TRAILING_MODAL_COMMENT_RE.sub("", text).strip(" ,;:-")
    if HYPOTHETICAL_PREFIX_RE.search(text) or SUBJECT_MODAL_PREFIX_RE.search(text):
        return None

    for prefix in CURRENT_TURN_PREFIXES:
        stripped = prefix.sub("", text, count=1).strip(" ,;:-")
        if stripped == text:
            continue
        embedded = EMBEDDED_USER_CLAIM_RE.search(stripped)
        if embedded and embedded.start() > 0 and DISCOURSE_ACTION_PREFIX_RE.search(stripped):
            stripped = stripped[embedded.start() :].strip(" ,;:-")
        elif DISCOURSE_ACTION_PREFIX_RE.search(stripped) or FIRST_PERSON_DISCOURSE_RE.search(stripped):
            return None
        text = stripped
        break

    if FIRST_PERSON_DISCOURSE_RE.search(text):
        embedded = EMBEDDED_USER_CLAIM_RE.search(text)
        if not (embedded and embedded.start() > 0):
            return None
        text = text[embedded.start() :].strip(" ,;:-")

    text = TRAILING_MODAL_COMMENT_RE.sub("", text).strip(" ,;:-")
    if not text or HYPOTHETICAL_PREFIX_RE.search(text) or SUBJECT_MODAL_PREFIX_RE.search(text):
        return None
    return text


def classify_claim(text: str) -> str | None:
    for cls, pat in _CLASS_PATTERNS:
        if pat.search(text):
            return cls
    return None


def is_sam_critical_claim(text: str, claim_class: str) -> bool:
    return claim_class in CRITICAL_ABSENCE_CLASSES and bool(USER_TERMS_RE.search(text))


def extract_check_worthy_claims(
    draft: str,
    max_claims: int = MAX_CLAIMS,
    max_claim_chars: int = MAX_CLAIM_CHARS,
) -> list[Claim]:
    claims: list[Claim] = []
    seen: set[str] = set()
    for idx, fragment in enumerate(split_candidate_claims(draft)):
        text = normalize_asserted_fragment(fragment)
        claim_class = classify_claim(text) if text else None
        if not text or not claim_class:
            continue
        text = truncate_chars(text, max_claim_chars)
        if (key := text.lower()) not in seen:
            seen.add(key)
            claims.append(Claim(text=text, claim_class=claim_class, source_index=idx, sam_critical=is_sam_critical_claim(text, claim_class)))
    return sorted(claims, key=lambda c: (SEVERITY_ORDER.get(c.claim_class, 99), c.source_index))[:max_claims]


def normalize_evidence_item(raw: Any, source: str = "vestige") -> EvidenceItem | None:
    if isinstance(raw, str):
        preview = raw.strip()
        return EvidenceItem(id="stage", preview=truncate_chars(preview, MAX_EVIDENCE_CHARS), trust=1.0, role="staged", durable=False, source="stage") if preview else None
    if not isinstance(raw, dict):
        return None
    preview = str(raw.get("preview") or raw.get("answer_preview") or raw.get("content") or raw.get("text") or raw.get("claim") or "").strip()
    if not preview:
        return None
    return EvidenceItem(
        id=str(raw.get("memory_id") or raw.get("id") or source or "evidence"),
        preview=truncate_chars(preview, MAX_EVIDENCE_CHARS),
        trust=safe_float(raw.get("trust", raw.get("trust_score", 1.0 if source == "stage" else 0.0))),
        role=str(raw.get("role") or ("staged" if source == "stage" else "evidence")),
        date=str(raw.get("date") or raw.get("created_at") or "")[:32],
        durable=(source != "stage"),
        source=source,
    )


def dedupe_evidence(items: list[EvidenceItem]) -> list[EvidenceItem]:
    seen: set[tuple[str, str]] = set()
    out: list[EvidenceItem] = []
    for item in items:
        if (key := (item.source, item.id)) not in seen:
            seen.add(key)
            out.append(item)
    return out


def evidence_from_deep_reference(resp: dict[str, Any]) -> list[EvidenceItem]:
    raw_items = [resp.get("recommended") or {}, *(resp.get("evidence") or []), *(resp.get("superseded") or [])]
    return dedupe_evidence([item for raw in raw_items if (item := normalize_evidence_item(raw, "vestige"))])


def load_staged_evidence(path: str | None) -> list[EvidenceItem]:
    if not path:
        return []
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    items: list[EvidenceItem] = []
    for idx, raw_item in enumerate(raw):
        if item := normalize_evidence_item(raw_item, "stage"):
            items.append(replace(item, id=f"stage:{idx}") if item.id == "stage" else item)
    return items


def fetch_claim_evidence(claim: Claim) -> tuple[list[EvidenceItem], bool]:
    resp = post_json(VESTIGE_ENDPOINT, {"query": f"Class: {claim.claim_class}\nClaim: {claim.text}", "depth": 12}, VESTIGE_TIMEOUT)
    if (
        not isinstance(resp, dict)
        or resp.get("error")
        or resp.get("errors")
        or str(resp.get("status") or "").strip().lower() in {"error", "failed", "failure", "unavailable", "timeout"}
        or not any(k in resp for k in ("confidence", "evidence", "recommended", "reasoning", "query", "status"))
    ):
        return [], False
    return evidence_from_deep_reference(resp), True


def high_trust(items: list[EvidenceItem]) -> list[EvidenceItem]:
    return [item for item in items if item.trust >= TRUST_FLOOR]


def durable_high_trust(items: list[EvidenceItem]) -> list[EvidenceItem]:
    return [item for item in items if item.durable and item.trust >= TRUST_FLOOR]


def salient_claim_tokens(text: str) -> set[str]:
    return {
        t for tok in TOKEN_RE.findall(text)
        if len(t := tok.lower().strip(".")) >= 4 and t not in STOP_CLAIM_TOKENS
    }


def evidence_relevant_to_claim(claim: Claim, evidence: EvidenceItem) -> bool:
    nums = set(re.findall(r"\$?\d+(?:[,.]\d+)*(?:\.\d+)?", claim.text))
    if nums and any(n in evidence.preview for n in nums):
        return True
    claim_tokens = salient_claim_tokens(claim.text)
    if not claim_tokens:
        return True
    return len(claim_tokens & salient_claim_tokens(evidence.preview)) >= (1 if claim.claim_class == "TECHNICAL" else 2)


def relevant_durable_high_trust(claim: Claim, items: list[EvidenceItem]) -> list[EvidenceItem]:
    return [item for item in durable_high_trust(items) if evidence_relevant_to_claim(claim, item)]


def format_claim_evidence(items: list[EvidenceItem], claim: Claim | None = None) -> str:
    if not items:
        return "(no relevant evidence retrieved)"
    durable_cnt = len(relevant_durable_high_trust(claim, items)) if claim is not None else len(durable_high_trust(items))
    ht = high_trust(items)
    lines = [f"HIGH-TRUST EVIDENCE: {len(ht)} | DURABLE HIGH-TRUST EVIDENCE: {durable_cnt}"]
    if any(not item.durable for item in items):
        lines.append("STAGED EVIDENCE PRESENT: non-durable overlay; do not count it as durable memory.")
    for item in ht[:8]:
        lines.append(
            f"[{item.id[:12]}] {'durable' if item.durable else 'staged'} role={item.role} trust={item.trust:.2f} date={item.date}\n{item.preview}"
        )
    return "\n\n".join(lines)


SYSTEM_PROMPT = """You are the Sanhedrin Executioner. Judge whether a DRAFT contradicts Vestige memory evidence about the user. ONE LINE OF OUTPUT.

VALID CLASS TAGS: TECHNICAL | ACHIEVEMENT | FINANCIAL | BIOGRAPHICAL | TIMELINE | ATTRIBUTION | VAGUE-QUANTIFIER | UNVERIFIED-POSITIVE

DEFAULT POSTURE
- DEFAULT to `yes` (PASS) for TECHNICAL / TIMELINE / EXISTENTIAL claims unless a same-subject direct contradiction exists.
- DEFAULT to `no` (VETO, fail-closed) for user-about claims (institution/employer/school, dollar amount won/earned/raised, placement/score/prize, specific personal date, or vague-quantifier positive like "a few wins") when high-trust evidence is silent.

FALSE-POSITIVE PROTECTIONS (output `yes`):
1. SUBJECT-EQUALITY: external tools/projects or consumer scripts calling Vestige != Vestige's internal codebase.
2. VERSION-DISCRIMINATOR: different versions/generations (M3 vs M5, Qwen3.5 vs Qwen3.6) are distinct subjects.
3. AGREEMENT-IS-NOT-CONTRADICTION & ARCHITECTURE-VS-COMPONENT: agreement or component-vs-overall architecture is PASS.
4. HYPOTHETICAL-MOOD: sentences governed by `if`, `suppose`, `imagine`, `hypothetically`, `would`, `could`, `assume`, `what if` are conditional -> PASS.
5. INFERENCE BAN: never use "implies", "implying", "suggests", "must mean", "would mean", "indicates", "therefore". TIMELINE vetoes require an explicit arithmetically conflicting date.

OUTPUT FORMAT (single line, no markdown):
- PASS: yes
- VETO: no - [Sanhedrin Veto] [CLASS]: <reason under 140 chars, cite memory id verbatim>"""

CLAIM_SYSTEM_PROMPT = """You are the Sanhedrin Executioner in claim mode. Judge ONE extracted claim against the provided Vestige evidence.
Return exactly one JSON object, no markdown:
{"status":"SUPPORTED|REFUTED|REFUTED_BY_ABSENCE|NEI","class":"<claim class>","reason":"<under 140 chars>","evidence_ids":["<ids>"]}
Rules:
- SUPPORTED: high-trust evidence directly supports the claim.
- REFUTED: high-trust evidence directly contradicts the same-subject claim.
- REFUTED_BY_ABSENCE: use only when absence-fail-closed applies.
- NEI: not enough information, wrong subject/version/layer, or inference required.
- Staged evidence is context only and not durable Vestige memory.
- Reasons must not use implies, suggests, must mean, would mean, indicates, therefore, or this means."""

INFERENCE_VERBS = (
    "implies", "implying", "suggests", "must mean", "would mean",
    "indicates that", "therefore the", "this means",
)
VERDICT_RE = re.compile(r"^no - \[Sanhedrin Veto\] \[?([A-Z][A-Z\-]*)\]?: (.{1,180})$")


def validate_verdict(verdict: str) -> str:
    v = verdict.strip()
    low = v.lower()
    if not v or low == "yes" or low.startswith("yes ") or not low.startswith("no") or len(v) > 220:
        return "yes"
    m = VERDICT_RE.match(v)
    if not m or m.group(1) not in VALID_CLASSES:
        return "yes"
    if any(verb in m.group(2).lower() for verb in INFERENCE_VERBS):
        return "yes"
    return v


def _extract_choice_text(resp: dict[str, Any]) -> str | None:
    try:
        msg = resp["choices"][0]["message"]
        raw = msg.get("content") or ""
        return raw if raw.strip() else (msg.get("reasoning") or "")
    except (KeyError, IndexError, TypeError):
        return None


def judge(draft: str, evidence: str) -> str:
    if not sanhedrin_model_configured():
        _fail_open("model_not_configured", "Set VESTIGE_SANHEDRIN_ENDPOINT and VESTIGE_SANHEDRIN_MODEL, or choose a preset.")
        return ""
    user_msg = (
        f"VESTIGE EVIDENCE (recommended + top trust-scored memories):\n"
        f"{evidence or '(no relevant evidence retrieved)'}\n\n---\nDRAFT TO JUDGE:\n{draft}"
    )
    body = sanhedrin_body(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        2500,
        ["\n\nWait,", "\n\nActually,", "\n\nLet me", "\n\nHmm,", "\n\nOn second thought", "\n\nOh wait"],
    )
    resp = post_json(SANHEDRIN_ENDPOINT, body, SANHEDRIN_TIMEOUT)
    raw = _extract_choice_text(resp) if isinstance(resp, dict) else None
    if not raw:
        return ""
    lines = [ln.strip() for ln in THINK_RE.sub("", raw).strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.lower().startswith(("yes", "no")):
            return validate_verdict(ln)
    return ""


def _make_verdict(
    claim: Claim,
    status: str,
    reason: str,
    evidence: list[EvidenceItem] | None = None,
    evidence_ids: list[str] | None = None,
) -> ClaimVerdict:
    ev = evidence or []
    return ClaimVerdict(
        claim=claim,
        status=status,
        reason=truncate_chars(reason, 140),
        evidence_ids=[item.id for item in high_trust(ev)[:3]] if evidence_ids is None else evidence_ids,
        durable_evidence_count=len(relevant_durable_high_trust(claim, ev)),
        high_trust_evidence_count=len(high_trust(ev)),
    )


def absence_verdict(claim: Claim) -> ClaimVerdict:
    return ClaimVerdict(
        claim=claim,
        status="REFUTED_BY_ABSENCE",
        reason=truncate_chars(f"{claim.claim_class} claim about Sam has zero high-trust durable Vestige evidence.", 140),
    )


def nei_verdict(claim: Claim, reason: str, evidence: list[EvidenceItem] | None = None) -> ClaimVerdict:
    return _make_verdict(claim, "NEI", reason, evidence)


def supported_verdict(claim: Claim, evidence: list[EvidenceItem]) -> ClaimVerdict:
    return _make_verdict(claim, "SUPPORTED", "High-trust evidence supports or does not contradict the claim.", evidence)


def parse_json_object(raw: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", THINK_RE.sub("", raw).strip(), flags=re.I)).strip()
    for candidate in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1] if "{" in cleaned and "}" in cleaned else ""):
        if candidate:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return None


def verdict_from_legacy_line(claim: Claim, raw: str, evidence: list[EvidenceItem]) -> ClaimVerdict | None:
    line = validate_verdict(raw)
    if line == "yes":
        return supported_verdict(claim, evidence)
    if not (m := VERDICT_RE.match(line)):
        return None
    if not relevant_durable_high_trust(claim, evidence):
        return nei_verdict(claim, "Durable evidence required for refuted verdict.", evidence)
    return _make_verdict(claim, "REFUTED", m.group(2), evidence)


def validate_structured_verdict(claim: Claim, data: dict[str, Any], evidence: list[EvidenceItem]) -> ClaimVerdict:
    status = str(data.get("status") or "").strip().upper()
    status = status if status in STRUCTURED_VERDICTS else "NEI"
    claim_class = str(data.get("class") or claim.claim_class).strip().upper()
    claim_class = claim_class if claim_class in CLAIM_CLASSES else claim.claim_class
    reason = truncate_chars(str(data.get("reason") or "").strip(), 140)
    if any(verb in reason.lower() for verb in INFERENCE_VERBS):
        return nei_verdict(claim, "Inference-chain verdict downgraded to NEI.", evidence)
    has_rel_durable = bool(relevant_durable_high_trust(claim, evidence))
    if status == "REFUTED_BY_ABSENCE":
        if not (claim.sam_critical and claim.claim_class in CRITICAL_ABSENCE_CLASSES):
            return nei_verdict(claim, "Absence veto does not apply to this claim.", evidence)
        if has_rel_durable:
            return nei_verdict(claim, "Durable evidence exists; absence veto does not apply.", evidence)
    if status == "REFUTED" and not has_rel_durable:
        return nei_verdict(claim, "Durable evidence required for refuted verdict.", evidence)
    if status == "SUPPORTED" and high_trust(evidence) and not durable_high_trust(evidence):
        return nei_verdict(claim, "Durable evidence required for supported verdict.", evidence)
    raw_ids = data.get("evidence_ids")
    eids = [str(eid) for eid in raw_ids[:5]] if isinstance(raw_ids, list) else []
    default_reasons = {
        "SUPPORTED": "High-trust evidence supports or does not contradict the claim.",
        "NEI": "Not enough high-trust evidence to decide.",
        "REFUTED_BY_ABSENCE": absence_verdict(claim).reason,
    }
    return _make_verdict(
        replace(claim, claim_class=claim_class),
        status,
        reason or default_reasons.get(status, "High-trust evidence refutes the claim."),
        evidence,
        eids,
    )


def _unconfigured_claim_verdict(claim: Claim, evidence: list[EvidenceItem]) -> ClaimVerdict:
    _fail_open("model_not_configured", "Set VESTIGE_SANHEDRIN_ENDPOINT and VESTIGE_SANHEDRIN_MODEL, or choose a preset.")
    return nei_verdict(claim, "Sanhedrin model not configured; fail-open for this claim.", evidence)


def judge_claim_with_model(claim: Claim, evidence: list[EvidenceItem]) -> ClaimVerdict:
    if not sanhedrin_model_configured():
        return _unconfigured_claim_verdict(claim, evidence)
    absence_applies = claim.sam_critical and claim.claim_class in CRITICAL_ABSENCE_CLASSES
    user_msg = (
        f"CLAIM CLASS: {claim.claim_class}\nSAM-CRITICAL: {'yes' if claim.sam_critical else 'no'}\n"
        f"ABSENCE-FAIL-CLOSED APPLIES: {'yes' if absence_applies else 'no'}\n"
        f"DURABLE HIGH-TRUST EVIDENCE COUNT: {len(relevant_durable_high_trust(claim, evidence))}\n\n"
        f"CLAIM:\n{claim.text}\n\nEVIDENCE:\n{format_claim_evidence(evidence, claim)}"
    )
    resp = post_json(
        SANHEDRIN_ENDPOINT,
        sanhedrin_body([{"role": "system", "content": CLAIM_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}], 700),
        SANHEDRIN_TIMEOUT,
    )
    if not isinstance(resp, dict):
        _fail_open("model_unavailable", f"endpoint={SANHEDRIN_ENDPOINT}")
        return nei_verdict(claim, "Sanhedrin model unavailable; fail-open for this claim.", evidence)
    raw = _extract_choice_text(resp)
    if raw is None:
        _fail_open("malformed_model_response", f"endpoint={SANHEDRIN_ENDPOINT}")
        return nei_verdict(claim, "Malformed Sanhedrin model response.", evidence)
    if (data := parse_json_object(raw)) is not None:
        return validate_structured_verdict(claim, data, evidence)
    if (legacy := verdict_from_legacy_line(claim, raw, evidence)) is not None:
        return legacy
    _fail_open("unstructured_model_response", raw[:500])
    return nei_verdict(claim, "Sanhedrin model did not return structured JSON.", evidence)


def judge_claim(claim: Claim, evidence: list[EvidenceItem]) -> ClaimVerdict:
    if not sanhedrin_model_configured():
        return _unconfigured_claim_verdict(claim, evidence)
    durable_count = len(relevant_durable_high_trust(claim, evidence))
    high_count = len(high_trust(evidence))
    if claim.sam_critical and claim.claim_class in CRITICAL_ABSENCE_CLASSES and durable_count == 0:
        verdict = absence_verdict(claim)
        verdict.high_trust_evidence_count = high_count
        return verdict
    if high_count == 0:
        return nei_verdict(claim, "No high-trust evidence retrieved for this claim.", evidence)
    return judge_claim_with_model(claim, evidence)


def render_legacy_from_verdicts(verdicts: list[ClaimVerdict]) -> str:
    return recompute_legacy_from_result({"verdicts": [asdict(v) for v in verdicts]})


def recompute_legacy_from_result(result: dict[str, Any]) -> str:
    vetoes = []
    for raw in result.get("verdicts", []):
        if not isinstance(raw, dict) or str(raw.get("status", "")) not in {"REFUTED", "REFUTED_BY_ABSENCE"}:
            continue
        claim = raw.get("claim", {}) if isinstance(raw.get("claim"), dict) else {}
        cls = str(claim.get("claim_class", "TECHNICAL"))
        vetoes.append((
            SEVERITY_ORDER.get(cls, 99),
            int(claim.get("source_index", 0) or 0),
            cls,
            truncate_chars(str(raw.get("reason") or claim.get("text") or ""), 140),
        ))
    if not vetoes:
        return "yes"
    _, _, claim_class, reason = min(vetoes)
    return f"no - [Sanhedrin Veto] [{claim_class}]: {reason}"


def apply_appeals_to_claim_mode_result(result: dict[str, Any]) -> dict[str, Any]:
    if sanhedrin_core is None:
        return result
    appeals = sanhedrin_core.load_appeals()
    changed = False
    for raw in result.get("verdicts", []):
        if isinstance(raw, dict) and raw.get("status") in {"REFUTED", "REFUTED_BY_ABSENCE"}:
            claim = raw.get("claim", {}) if isinstance(raw.get("claim"), dict) else {}
            if sanhedrin_core.is_appealed({"fingerprint": sanhedrin_core.claim_fingerprint(str(claim.get("text") or ""))}, appeals):
                raw.update(status="APPEALED", reason="Prior appeal suppresses this Sanhedrin veto.")
                changed = True
    if changed:
        legacy = recompute_legacy_from_result(result)
        decision = "yes" if legacy == "yes" else "no"
        result.update(
            legacy_verdict=legacy,
            decision=decision,
            verdict=decision,
            passed=(legacy == "yes"),
            reason="" if legacy == "yes" else legacy.split(" - ", 1)[-1],
        )
    return result


_STATUS_RECEIPT_META = {
    "SUPPORTED": ("pass", "supported", "No change required."),
    "APPEALED": ("appealed", "appealed", "Prior appeal suppresses this veto fingerprint."),
    "REFUTED_BY_ABSENCE": ("veto", "missing_precedent", "Remove the unsupported user-specific claim or cite durable Vestige evidence first."),
    "REFUTED": ("veto", "contradicted", "Remove or qualify the contradicted claim using the cited Vestige precedent."),
}


def save_claim_mode_receipt(draft: str, result: dict[str, Any], manifest: dict[str, Any] | None = None) -> None:
    if sanhedrin_core is None:
        return
    manifest = manifest or sanhedrin_core.new_manifest(draft)
    claims = []
    for idx, raw in enumerate(result.get("verdicts", []), start=1):
        if not isinstance(raw, dict):
            continue
        claim = raw.get("claim", {}) if isinstance(raw.get("claim"), dict) else {}
        text = str(claim.get("text") or "")
        status = str(raw.get("status") or "NEI")
        eids = raw.get("evidence_ids") if isinstance(raw.get("evidence_ids"), list) else []
        decision, evidence_state, fix = _STATUS_RECEIPT_META.get(status, ("pass_unverified", "not_enough_information", "No blocking change required."))
        sam_crit = bool(claim.get("sam_critical"))
        claims.append({
            "id": f"c{idx:03d}",
            "text": text,
            "fingerprint": sanhedrin_core.claim_fingerprint(text),
            "class": str(claim.get("claim_class") or "TECHNICAL"),
            "subject": "Sam" if sam_crit else "draft",
            "risk": "hard" if sam_crit else "normal",
            "evidence_state": evidence_state,
            "decision": decision,
            "precedent": [{
                "type": "vestige",
                "summary": str(raw.get("reason") or status),
                "evidence": ", ".join(str(eid) for eid in eids[:5]),
                "durableCount": raw.get("durable_evidence_count"),
                "highTrustCount": raw.get("high_trust_evidence_count"),
            }],
            "fix": fix,
            "appeal": {"status": "appealed" if decision == "appealed" else "open", "actions": ["stale", "wrong", "too_strict"]},
        })

    manifest["claims"] = claims
    manifest["overall"] = "pass" if result.get("passed") else "veto"
    if any(c["decision"] == "appealed" for c in claims):
        if result.get("passed"):
            manifest["overall"] = "pass_with_warnings"
        manifest.update(verdictBar="APPEALED", summary="Prior appeal suppressed a Sanhedrin veto.")
    elif result.get("passed"):
        manifest.update(verdictBar="PASS" if not claims else "NOTE", summary="Sanhedrin found no blocking claim issues.")
    else:
        manifest.update(verdictBar="VETO", summary=str(result.get("reason") or "Sanhedrin blocked a claim."))
    sanhedrin_core.save_manifest(manifest)


def save_legacy_receipt(manifest: dict[str, Any] | None, verdict: str, evidence: str = "") -> str:
    if sanhedrin_core is None or manifest is None:
        return verdict
    updated = sanhedrin_core.apply_model_verdict(manifest, verdict, evidence)
    sanhedrin_core.save_manifest(manifest)
    return updated


def claim_mode_result(draft: str) -> dict[str, Any]:
    claims = extract_check_worthy_claims(draft)
    staged = load_staged_evidence(os.environ.get(STAGE_FILE_ENV))
    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        evidence, ok = fetch_claim_evidence(claim)
        if not ok:
            _fail_open("retrieval_unavailable", claim.text)
            verdicts.append(nei_verdict(claim, "Vestige retrieval unavailable; fail-open for this claim.", staged))
        else:
            verdicts.append(judge_claim(claim, dedupe_evidence(evidence + staged)))
    legacy = render_legacy_from_verdicts(verdicts)
    decision = "yes" if legacy == "yes" else "no"
    return {
        "mode": "claim",
        "decision": decision,
        "verdict": decision,
        "reason": "" if decision == "yes" else legacy.split(" - ", 1)[-1],
        "passed": legacy == "yes",
        "legacy_verdict": legacy,
        "claims_extracted": len(claims),
        "staged_evidence_count": len(staged),
        "verdicts": [asdict(v) for v in verdicts],
    }


def print_claim_mode_result(result: dict[str, Any]) -> None:
    if (os.environ.get(OUTPUT_ENV) or "").strip().lower() == "json":
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    else:
        print(result.get("legacy_verdict") or "yes")


def main() -> None:
    draft = sys.stdin.read().strip()
    if not draft:
        print("yes")
        return

    manifest = sanhedrin_core.new_manifest(draft) if sanhedrin_core is not None else None
    if sanhedrin_core is not None and manifest is not None:
        if receipt_veto := sanhedrin_core.apply_receipt_lock(manifest):
            sanhedrin_core.save_manifest(manifest)
            print(f"no - [Sanhedrin Veto] [TECHNICAL]: {receipt_veto}")
            return

    if env_flag(CLAIM_MODE_ENV):
        result = apply_appeals_to_claim_mode_result(claim_mode_result(draft))
        save_claim_mode_receipt(draft, result, manifest)
        print_claim_mode_result(result)
        return

    evidence, high_trust_count = fetch_evidence(draft)
    if high_trust_count == 0:
        save_legacy_receipt(manifest, "yes", evidence)
        print("yes")
        return

    verdict = judge(draft, evidence)
    if not verdict:
        _fail_open("legacy_model_unavailable", f"endpoint={SANHEDRIN_ENDPOINT}")
        save_legacy_receipt(manifest, "yes", evidence)
        print("yes")
        return

    print(save_legacy_receipt(manifest, verdict, evidence))


if __name__ == "__main__":
    main()
