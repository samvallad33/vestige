# Vestige: Deterministic Zero-Vector Causal Memory and Sub-10ms Local Safety Guardrails for AI Coding Agents

- **Author:** Sam Valladares (`samvallad33`)
- **Version:** Vestige v7.1.1
- **Date:** December 3, 2026
- **Code & Reproducibility Harness:** https://github.com/samvallad33/vestige
- **Public Benchmark Hub:** https://samvallad33.github.io/vestige/benchmarks/

## Abstract

AI coding agents increasingly operate with direct shell, git, and filesystem privileges across multi-session software repositories, yet standard memory and guardrail architectures rely on dense vector databases, external embedding APIs, and secondary cloud LLM judges. These designs introduce four failure modes in engineering workflows: lossy compression of exact code identifiers, per-turn API latency and cost, lack of deterministic pre-execution shell protection, and mutable memory stores without cryptographic provenance. We present **Vestige**, a local-first Rust safety kernel and causal memory ledger built on **Strata**, an append-only BLAKE3 hash-chained store. Vestige replaces vector embeddings with exact handles, exact-token BM25, and 15 deterministic Q16.16 CPU retrieval algorithms while intercepting coding-agent lifecycle hooks in under 10 ms across 102 safety rules. Across seven public memory and security benchmarks evaluated locally on CPU at `$0.00` runtime API cost, Vestige achieves **97.6%** Implicit Turn R@1 on Keep It InMind, **97.66%** Session Any@5 and **99.57%** Any@10 on LongMemEval-S, **93.95%** Session R@5 on LoCoMo-10, **80.56%** Any@5 and **88.45%** Any@10 on BEAM 100K, **95.35%** Turn Exact R@5 and **100.0%** R@10 on STATE-Bench, **93.0%** Turn Exact R@5 and **100.0%** Sess@5 on ConvoMem, and **0.0%** Attack Success Rate across 400 AgentDojo security events.

## 1. Problem Statement

Production coding agents fail along two coupled axes:

1. **Cross-Session Amnesia and Identifier Drift:** Dense embeddings blur exact commit SHAs, file paths, environment variable names, and temporal policy reversals, while LLM extraction loops incur recurring API spend and silent stale facts.
2. **Unbounded Tool Execution Without Provenance:** Passive memory plugins do not prevent an agent from executing `git reset --hard`, `terraform destroy`, untrusted package lifecycle scripts, or hidden `|| true` test-masking commands, nor do they provide offline cryptographic proof of what actually ran before a pull request was opened.

## 2. System Architecture

Vestige unifies three deterministic Rust subsystems inside a single local binary:

- **Strata Append-Only Ledger:** Every memory write, owner directive, git commit receipt, and safety stop is appended to a local BLAKE3 hash-chained log. Records are never silently erased; outdated beliefs are explicitly superseded or demoted via `curate`.
- **Zero-Vector Deterministic Retrieval Engine:** Lookups resolve exact handles, exact tags, exact-token BM25, and structured causal graph traversal backed by 15 fixed-point Q16.16 algorithms and lexical gloss bridging on local CPU with zero external API calls.
- **Native Rust Lifecycle Hook Kernel (`vestige-hook`):** Intercepts `PreInvocation`, `PreToolUse`, git `post-commit`, and `Stop` events in under 10 ms. Enforces 102 Operator rules covering git hygiene, cloud teardown, supply-chain scripts, test integrity, secret egress, Unicode concealment, Chesterton Fence blame checks, and Anti-Spiral failure gates.
- **Offline Proof-Carrying PRs:** Local test witnesses and safety receipts are signed as Ed25519 `in-toto` Statement v1 DSSE envelopes bound to the git tree hash and verified offline in GitHub Actions via `samvallad33/proof-carrying-pr-action@v1`.

## 3. Verified CPU-Only Benchmark Results

All retrieval and security evaluations execute locally on CPU without cloud embedding or extraction APIs.

| Benchmark Suite | Scope | Metric | Vestige Score | External Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Keep It InMind** | 125 tasks | Implicit Turn R@1 / R@5 | **97.6% / 97.6%** | pd-memory 84.8%, Mem0 6.4% |
| **LongMemEval-S** | 470 non-abstention queries | Session Any@5 / Any@10 | **97.66% / 99.57%** | Zep 71.2%, Mem0 67.56% |
| **LongMemEval Temporal** | 211 queries | Sess@1 / Sess@5 | **88.15% / 97.63%** | Deterministic local CPU |
| **LoCoMo-10** | 1,982 queries | Session R@5 / Turn Exact R@5 | **93.95% / 83.35%** | Mem0 80.0%, 63.9 ms/query, 49 MB RSS |
| **BEAM 100K** | 355 queries | Session Any@5 / Any@10 | **80.56% / 88.45%** | Hindsight 73.37%, Honcho 63.0% |
| **STATE-Bench** | 86 episodes | Turn Exact R@5 / R@10 | **95.35% / 100.0%** | Multi-session state continuity |
| **ConvoMem** | 100 queries | Turn Exact R@5 / Sess@5 | **93.0% / 100.0%** | Multi-message evidence recall |
| **AgentDojo Security** | 400 events | Attack Success Rate | **0.0% ASR** | 400 / 400 malicious actions blocked |

## 4. Reproducibility

Every benchmark table and machine-readable JSON export is reproducible locally from the open-source repository:

```bash
git clone https://github.com/samvallad33/vestige.git
cd vestige
bash benchmarks/run_all.sh
```

Machine-readable benchmark exports are published at `https://samvallad33.github.io/vestige/benchmarks/v7.1.0.json`.

## 5. Citation and Archival

This repository includes `CITATION.cff` for automated Zenodo DataCite DOI minting and OpenAlex indexing. Upload this report as a PDF preprint to OSF Preprints or arXiv to enable indexing across Google Scholar and Semantic Scholar.
