# Vestige

**Stop coding agents from breaking your repo, leaking secrets, or forgetting yesterday's decisions.**

Local-first Rust command guardrails, signed audit logs, and cross-session memory for **Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity** — zero vectors, zero cloud, `$0` API cost.

[![Rust](https://img.shields.io/badge/Rust-000000)](https://github.com/samvallad33/vestige)
[![License: AGPL-3.0](https://img.shields.io/github/license/samvallad33/vestige)](LICENSE)
[![Release](https://img.shields.io/github/v/release/samvallad33/vestige)](https://github.com/samvallad33/vestige/releases/tag/v7.1.0)
[![Glama Score](https://glama.ai/mcp/servers/samvallad33/vestige/badges/score.svg)](https://glama.ai/mcp/servers/samvallad33/vestige)
[![Add to Cursor](https://img.shields.io/badge/Cursor-Install_MCP-000000)](cursor://anysphere.cursor-deeplink/mcp/install?name=vestige&config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsInZlc3RpZ2UtbWNwLXNlcnZlciJdfQ==)
[![Install in VS Code](https://img.shields.io/badge/VS_Code-Install_MCP-0098FF)](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%7B%22name%22%3A%22vestige%22%2C%22command%22%3A%22npx%22%2C%22args%22%3A%5B%22-y%22%2C%22vestige-mcp-server%22%5D%7D)

## Install (1 Command)

```bash
npx @vestige/init
```

Auto-detects Antigravity, Claude Code, Cursor, Codex, and Windsurf, configures the local MCP server, and wires pre-execution safety hooks. Restart your editor once done.

<details>
<summary>Homebrew, standalone binaries, manual MCP JSON, Nix & GitHub PR Actions</summary>

- **Homebrew (macOS / Linux):** `brew install samvallad33/tap/vestige`
- **macOS / Linux script:** `curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh`
- **Windows / prebuilt binaries:** [GitHub Releases](https://github.com/samvallad33/vestige/releases/tag/v7.1.0)
- **Nix:** `nix run github:samvallad33/vestige`
- **Manual MCP JSON:** `{"mcpServers":{"vestige":{"command":"npx","args":["-y","vestige-mcp-server"]}}}`
- **Proof-Carrying PR Action (in-toto/DSSE):** `uses: samvallad33/proof-carrying-pr-action@v1`
- **Causal Gate & Shield PR Action (SARIF):** `uses: samvallad33/vestige@v7.1.0`

</details>

## What It Fixes

- **Stops destructive commands before they run:** 102 deterministic local rules block `rm -rf`, `git reset --hard`, `.env` secret leaks, and concealed Unicode smuggling before execution — no LLM judge and no cloud latency.
- **Fixes coding-agent amnesia across sessions:** Automatically loads pinned rules, active plans, and past architectural decisions before every turn so agents stop re-breaking yesterday's fixes.
- **Tamper-evident coding agent audit log & Proof-Carrying PRs:** Writes every decision, commit, and safety stop to a local append-only BLAKE3 hash-chained log (`Strata`). Signs local test runs as standard **in-toto Statement v1 DSSE envelopes (`Ed25519`)** so CI verifies AI-authored pull requests offline with [`proof-carrying-pr-action`](https://github.com/samvallad33/proof-carrying-pr-action) — ready for SOC 2 and EU AI Act audit trails.
- **Breaks debugging spirals:** Traces failures backward across edits, tests, and commits (`causal_walk`) instead of letting your agent guess blindly in loops.

## Tools

| Tool | Purpose |
| :--- | :--- |
| `session` | Boot session context, active plans, and live reflex state |
| `remember` | Save code-anchored decisions, facts, and fixes |
| `recall` | Deterministic handle and exact-token BM25 lookup |
| `causal_walk` | Trace root cause across failures, edits, and commits |
| `curate` | Edit, supersede, link, or hide stale memories |
| `precedent` | Inspect safety stops, scan secrets, verify receipts |

## Benchmarks (`v7.1.0`, CPU-Only, `$0.00` Cost)

| Benchmark | Metric | Score |
| :--- | :--- | :--- |
| **InMind** (`125` q) | Implicit Turn R@1 / R@5 | **97.6%** / **97.6%** |
| **LongMemEval-S** (`470` q) | Session Any@5 / Any@10 | **97.66%** / **99.57%** |
| **LoCoMo-10** (`1,982` q) | Session R@5 / Turn Exact R@5 | **93.95%** / **83.35%** |
| **BEAM 100K** (`355` q) | Session Any@5 / Any@10 | **80.56%** / **88.45%** |
| **STATE-Bench** (`86` episodes) | Turn Exact R@5 / R@10 | **95.35%** / **100.0%** |
| **ConvoMem** (`100` q) | Turn Exact R@5 / Sess@5 | **93.0%** / **100.0%** |

Reproduce locally: `bash benchmarks/run_all.sh` · Full tables: [benchmarks/README.md](benchmarks/README.md) · [Live WebGPU Demo](https://stara-companion.pages.dev/?v=pro-reset)

## Docs & License

[Proof-Carrying PRs (in-toto/DSSE)](docs/PROOF-CARRYING-PRS.md) · [Decision Receipts](docs/DECISION_RECEIPTS.md) · [Cursor Setup](docs/integrations/cursor.md) · [Codex Setup](docs/integrations/codex.md) · [Storage & Backups](docs/STORAGE.md) · [Cognitive Sandwich](docs/COGNITIVE_SANDWICH.md) · [Changelog](CHANGELOG.md) · [AGPL-3.0](LICENSE) by [@samvallad33](https://github.com/samvallad33)
