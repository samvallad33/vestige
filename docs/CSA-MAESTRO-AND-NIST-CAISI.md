# Vestige Alignment with CSA MAESTRO and NIST CAISI 2026

Enterprise security architects evaluating autonomous coding agents rely on the **Cloud Security Alliance MAESTRO** 7-layer threat modeling framework and the **NIST Center for AI Standards and Innovation 2026 AI Agent Standards Initiative**. This document maps Vestige's local Rust safety kernel, append-only BLAKE3 ledger, and offline Ed25519 `in-toto` DSSE attestations directly to both frameworks.

## Why Vestige fits regulated engineering environments

Most AI memory and guardrail tools require sending repository context to external vector databases or cloud LLM judges. Vestige runs locally in native Rust on CPU at `$0.00` runtime API cost, keeps source code inside your workstation perimeter, and emits cryptographically verifiable evidence for SOC 2, ISO 27001, and EU AI Act Articles 12 and 14.

## 1. Cloud Security Alliance MAESTRO 7-Layer Mapping

| MAESTRO Layer | Primary Agentic Threat | Vestige Concrete Control |
| :--- | :--- | :--- |
| **Layer 1: Foundation Models** | Goal hijacking and prompt-injected instructions overriding developer rules | Pinned owner directives compiled into constant-time `PreToolUse` and `Stop` hooks via `vestige-rules`, plus Taxa zero-overlap hijack guards |
| **Layer 2: Data Operations** | Vector database poisoning, silent fact drift, and lossy summarization of identifiers | Zero vector database: Strata is an append-only BLAKE3 hash-chained store preserving exact file paths, SHAs, and env vars with explicit `curate` supersession |
| **Layer 3: Agent Frameworks** | Blind retry loops breaking unrelated modules and overwriting past bug fixes | Anti-Spiral Stage 1 and Stage 2 gates halt repeated failing commands and require `causal_walk` backward tracing plus Chesterton Fence checks before guarded edits |
| **Layer 4: Deployment and Infrastructure** | Destructive local or cloud commands executed by coding agents | 102 deterministic Rust `PreToolUse` Operator rules blocking `git reset --hard`, `terraform destroy`, `kubectl delete`, `aws s3 rm`, `supabase db reset`, and unflagged package scripts in under 10 ms |
| **Layer 5: Evaluation and Observability** | Unverified "tests passed" claims and masked CI exit codes | `OP-TEST-INTEGRITY` blocks `|| true` and `; exit 0` masking, while Stop gates enforce real passing runs and emit signed BLAKE3 receipts |
| **Layer 6: Security and Compliance** | Lack of tamper-evident audit logs and secret exfiltration through agent tools | Local BLAKE3 hash-chained ledger, `OP-TRIFECTA-EGRESS` secret and Unicode smuggling blocks, `precedent(query="scan_secrets")`, and offline Ed25519 `in-toto` Statement v1 DSSE Proof-Carrying PRs |
| **Layer 7: Agent Ecosystem** | Untrusted MCP servers, slopsquatting dependencies, and multi-agent spoofing | `OP-SUPPLY-CHAIN` blocks untrusted lifecycle scripts, Execution Leases constrain active scopes, and `.well-known/mcp/server-card.json` plus `.well-known/agent-card.json` expose explicit capability boundaries |

## 2. NIST CAISI 2026 AI Agent Standards Initiative Alignment

| NIST CAISI Pillar | Core Requirement | Vestige Implementation |
| :--- | :--- | :--- |
| **Interoperability** | Open, vendor-neutral agent and tool discovery protocols | Standard MCP `stdio` server across Claude Code, Cursor, Windsurf, Cline, Kilo Code, OpenCode, Block Goose, Zed, Codex CLI, and Antigravity, plus `.well-known/mcp/server-card.json` and A2A `.well-known/agent-card.json` |
| **Security** | Deterministic pre-execution boundaries and verifiable supply-chain integrity | 102 sub-10ms native Rust `PreToolUse` rules, `0.0% ASR` verified across 400 AgentDojo events, Unicode TAG/Bidi concealment shields, and offline `in-toto` DSSE PR verification via `samvallad33/proof-carrying-pr-action@v1` |
| **Identity and Authorization** | Least-privilege tool scoping and tamper-evident attribution of agent actions | Execution Leases, Biba control-plane guards, git `post-commit` receipts anchored to commit SHAs, and Ed25519 signed witness bundles |

## Offline CI verification

```yaml
- name: Verify Proof-Carrying PR
  uses: samvallad33/proof-carrying-pr-action@v1
```
