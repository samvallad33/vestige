# Vestige and the OWASP Top 10 for Agentic Applications

Vestige is a local Rust safety kernel and causal memory ledger engineered to enforce deterministic runtime controls against the OWASP Top 10 for Agentic Applications (`ASI01` through `ASI10`) without calling a cloud LLM judge.

## Why deterministic local enforcement matters

Asking another LLM to police an AI coding agent adds latency, API spend, and prompt-injection exposure. Vestige intercepts `PreInvocation`, `PreToolUse`, git `post-commit`, and `Stop` lifecycle events locally in Rust in under 10 ms and appends every decision and stop to an append-only BLAKE3 hash chain called Strata.

## OWASP Agentic Top 10 control mapping

| OWASP Risk | Threat Vector | Vestige Runtime Control |
| :--- | :--- | :--- |
| **ASI01: Agent Goal Hijack** | Prompt injection diverting agent goals or overriding user rules | Pinned owner directives compiled into constant-time `PreToolUse` and `Stop` rules via `vestige-rules`, plus Taxa zero-overlap hijack guards and `0.0% ASR` verified across 400 AgentDojo events |
| **ASI02: Tool Misuse and Exploitation** | Destructive shell, git, database, or cloud commands executed by agents | 102 deterministic `PreToolUse` Operator rules including `OP-004` git destruction, `OP-CLOUD-INFRA` terraform/kubectl/DB teardown, and `OP-TEST-INTEGRITY` exit-code masking |
| **ASI03: Agent Identity and Privilege Abuse** | Bypassing git hooks, forcing commits, or escalating tool scopes | Blocks `--no-verify`, `HUSKY=0`, `core.hooksPath` tampering, force pushes to `main`, and enforces Execution Leases |
| **ASI04: Agentic Supply Chain Compromise** | Malicious `postinstall` scripts, slopsquatting packages, or unverified PR code | `OP-SUPPLY-CHAIN` blocks untrusted package lifecycle scripts, plus offline Ed25519 `in-toto` Statement v1 DSSE Proof-Carrying PRs verified via `samvallad33/proof-carrying-pr-action@v1` |
| **ASI05: Unexpected Code Execution** | Uncontrolled overwrites, hidden Unicode smuggling, or shell injection | `OP-NO-CLOBBER` blocks blind whole-file clobbering, Unicode TAG/Bidi concealment shields inspect diffs, and `OP-TRIFECTA-EGRESS` blocks exfiltration sinks |
| **ASI06: Memory and Context Poisoning** | Silent corruption or overwriting of vector memory across sessions | Zero vector database or silent mutation: Strata is append-only, BLAKE3 hash-chained, exact-handle addressed, and enforces Chesterton Fence plus explicit `curate` supersession |
| **ASI08: Cascading Failures** | Blind retry loops breaking unrelated modules after a failing test | Anti-Spiral Stage 1 and Stage 2 gates halt repeated failing commands and require backward root-cause inspection via `causal_walk` |
| **ASI09: Human-Agent Trust Exploitation** | Fake green builds or unverified "tests passed" claims in pull requests | `OP-TEST-INTEGRITY` blocks `|| true` / `; exit 0` masking and Stop gates verify real passing runs before termination |

## Quick install

```bash
vestige init --guard
```

For CI verification of AI-authored pull requests:

```yaml
- name: Verify Proof-Carrying PR
  uses: samvallad33/proof-carrying-pr-action@v1
```
