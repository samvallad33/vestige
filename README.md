# Vestige

Vestige stops AI coding agents from breaking your repository, leaking secrets, or forgetting yesterday's architecture decisions. It runs locally in Rust as a command guardrail, signed audit log, and cross-session memory layer for Claude Code, Cursor, Windsurf, Codex CLI, and Antigravity without needing embeddings or paid cloud APIs.

[![Rust](https://img.shields.io/badge/Rust-000000)](https://github.com/samvallad33/vestige)
[![License: AGPL-3.0](https://img.shields.io/github/license/samvallad33/vestige)](LICENSE)
[![Release](https://img.shields.io/github/v/release/samvallad33/vestige)](https://github.com/samvallad33/vestige/releases/tag/v7.1.0)
[![Glama Score](https://glama.ai/mcp/servers/samvallad33/vestige/badges/score.svg)](https://glama.ai/mcp/servers/samvallad33/vestige)
[![Add to Cursor](https://img.shields.io/badge/Cursor-Install_MCP-000000)](cursor://anysphere.cursor-deeplink/mcp/install?name=vestige&config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsInZlc3RpZ2UtbWNwLXNlcnZlciJdfQ==)
[![Install in VS Code](https://img.shields.io/badge/VS_Code-Install_MCP-0098FF)](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%7B%22name%22%3A%22vestige%22%2C%22command%22%3A%22npx%22%2C%22args%22%3A%5B%22-y%22%2C%22vestige-mcp-server%22%5D%7D)

## Install in one command

```bash
npx @vestige/init
```

The installer detects Antigravity, Claude Code, Cursor, Codex, and Windsurf on your machine, sets up the local MCP server, and connects the pre-execution safety hooks. Restart your editor once it finishes.

<details>
<summary>Homebrew, standalone binaries, manual MCP JSON, Nix, and GitHub Actions</summary>

- Homebrew on macOS and Linux: `brew install samvallad33/tap/vestige`
- Shell installer on macOS and Linux: `curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh`
- Windows and prebuilt binaries: [GitHub Releases](https://github.com/samvallad33/vestige/releases/tag/v7.1.0)
- Nix: `nix run github:samvallad33/vestige`
- Manual MCP config: `{"mcpServers":{"vestige":{"command":"npx","args":["-y","vestige-mcp-server"]}}}`
- Proof-Carrying PR Action: `uses: samvallad33/proof-carrying-pr-action@v1`
- Causal Gate and Shield PR Action: `uses: samvallad33/vestige@v7.1.0`

</details>

## What Vestige fixes

- **Stops destructive commands before they execute:** Vestige enforces 102 deterministic local rules that block commands like `rm -rf`, `git reset --hard`, `.env` secret leaks, and concealed Unicode smuggling before the shell runs them. Every check happens locally in Rust without calling an LLM judge or waiting on a cloud service.
- **Fixes agent amnesia across sessions:** Vestige loads your pinned rules, active plans, and past architectural decisions before each turn so your coding agent stops breaking code you already fixed yesterday.
- **Creates a tamper-evident coding agent audit log and proof-carrying PRs:** Every decision, commit, and blocked command is appended to a local BLAKE3 hash-chained log called Strata. Vestige also signs local test runs as standard in-toto Statement v1 DSSE envelopes using Ed25519 keys, allowing CI to verify AI-authored pull requests offline with [`proof-carrying-pr-action`](https://github.com/samvallad33/proof-carrying-pr-action) for SOC 2 and EU AI Act audit trails.
- **Breaks blind debugging loops:** When a test fails or a build breaks, `causal_walk` traces the failure backward through recorded edits, tool calls, and commits so the agent inspects the real cause instead of guessing.

## Tools

| Tool | Purpose |
| :--- | :--- |
| `session` | Loads session context, active plans, and live reflex state |
| `remember` | Saves code-anchored decisions, facts, and verified fixes |
| `recall` | Looks up records by exact handle or exact-token BM25 |
| `causal_walk` | Traces root cause across failures, edits, and commits |
| `curate` | Edits, supersedes, links, or hides outdated memories |
| `precedent` | Inspects safety stops, scans secrets, and verifies receipts |

## Benchmarks

All results below were measured on `v7.1.0` running purely on a local CPU with no paid API calls.

| Benchmark | Metric | Score |
| :--- | :--- | :--- |
| **InMind** (125 queries) | Implicit Turn R@1 / R@5 | **97.6%** / **97.6%** |
| **LongMemEval-S** (470 queries) | Session Any@5 / Any@10 | **97.66%** / **99.57%** |
| **LoCoMo-10** (1,982 queries) | Session R@5 / Turn Exact R@5 | **93.95%** / **83.35%** |
| **BEAM 100K** (355 queries) | Session Any@5 / Any@10 | **80.56%** / **88.45%** |
| **STATE-Bench** (86 episodes) | Turn Exact R@5 / R@10 | **95.35%** / **100.0%** |
| **ConvoMem** (100 queries) | Turn Exact R@5 / Sess@5 | **93.0%** / **100.0%** |

You can reproduce every number locally with `bash benchmarks/run_all.sh`, read the full tables in [benchmarks/README.md](benchmarks/README.md), or explore the [Live WebGPU Demo](https://stara-companion.pages.dev/?v=pro-reset).

## Docs and license

[Proof-Carrying PRs](docs/PROOF-CARRYING-PRS.md) · [Decision Receipts](docs/DECISION_RECEIPTS.md) · [Cursor Setup](docs/integrations/cursor.md) · [Codex Setup](docs/integrations/codex.md) · [Storage and Backups](docs/STORAGE.md) · [Cognitive Sandwich](docs/COGNITIVE_SANDWICH.md) · [Changelog](CHANGELOG.md) · [AGPL-3.0](LICENSE) by [@samvallad33](https://github.com/samvallad33)
