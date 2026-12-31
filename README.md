# Vestige

**Stop AI coding agents from forgetting your rules, breaking old fixes, or running destructive commands.**

Vestige is a local Rust control plane for **Claude Code, Codex CLI, Cursor, Gemini CLI, Antigravity, GitHub Copilot, OpenCode, and Cline**. It runs 100% on your computer (`$0` API cost, zero cloud uploads, zero vector databases), blocks dangerous commands before they execute, remembers *why* your code was written, and proves what changed across context resets.

[![Rust](https://img.shields.io/badge/Rust-000000)](https://github.com/samvallad33/vestige)
[![License: AGPL-3.0](https://img.shields.io/github/license/samvallad33/vestige)](LICENSE)
[![Release](https://img.shields.io/github/v/release/samvallad33/vestige)](https://github.com/samvallad33/vestige/releases/tag/v7.3.0)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/samvallad33/vestige/badge)](https://securityscorecards.dev/viewer/?uri=github.com/samvallad33/vestige)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18505/badge)](https://www.bestpractices.dev/projects/18505)
[![Artifact Hub](https://img.shields.io/endpoint?url=https://artifacthub.io/badge/repository/vestige)](https://artifacthub.io/packages/search?repo=vestige)
[![Software Heritage](https://archive.softwareheritage.org/badge/origin/https://github.com/samvallad33/vestige/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/samvallad33/vestige)
[![Glama Score](https://glama.ai/mcp/servers/samvallad33/vestige/badges/score.svg)](https://glama.ai/mcp/servers/samvallad33/vestige)
[![Add to Cursor](https://img.shields.io/badge/Cursor-Install_MCP-000000)](cursor://anysphere.cursor-deeplink/mcp/install?name=vestige&config=eyJjb21tYW5kIjoidXZ4IiwiYXJncyI6WyJ2ZXN0aWdlLW1jcCJdfQ==)
[![Install in VS Code](https://img.shields.io/badge/VS_Code-Install_MCP-0098FF)](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%7B%22name%22%3A%22vestige%22%2C%22command%22%3A%22uvx%22%2C%22args%22%3A%5B%22vestige-mcp%22%5D%7D)
[![Listed on mcpservers.org](https://mcpservers.org/badge.svg)](https://mcpservers.org/servers/samvallad33/vestige)

## Install in 10 seconds

One command installs all 5 native binaries (`vestige`, `vestige-mcp`, `vestige-hook`, `vestige-restore`, `vestige-upgrade`), verifies SHA-256 checksums, wires your `PATH`, and configures every detected AI coding engine automatically:

```bash
# macOS / Linux
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh

# Windows (PowerShell — works even under corporate Restricted ExecutionPolicy)
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.ps1 | iex"

# Windows (Command Prompt / CMD)
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.cmd -o install.cmd && install.cmd && del install.cmd

# npm (global CLI + hooks, or zero-install via npx)
npm install -g vestige-mcp-server && vestige init --guard

# macOS / Linux via Homebrew
brew install samvallad33/tap/vestige

# Any OS via uvx (PyPI binary wheels)
uvx vestige-mcp
```

<details>
<summary>More install options (Scoop, Docker, Nix, manual MCP JSON, GitHub Actions, Uninstall)</summary>

- **Scoop (Windows):** `scoop install vestige`
- **Mise / Aqua:** `mise use -g aqua:samvallad33/vestige`
- **Docker OCI:** `docker run -i --rm ghcr.io/samvallad33/vestige:7.3.0`
- **Nix:** `nix run github:samvallad33/vestige`
- **Prebuilt binaries (macOS, Linux, Windows, Android):** [GitHub Releases v7.3.0](https://github.com/samvallad33/vestige/releases/tag/v7.3.0)
- **Manual MCP JSON (npm):** `{"mcpServers":{"vestige":{"command":"npx","args":["-y","vestige-mcp-server"]}}}`
- **Manual MCP JSON (uvx):** `{"mcpServers":{"vestige":{"command":"uvx","args":["vestige-mcp"]}}}`
- **Proof-Carrying PR Action:** `uses: samvallad33/proof-carrying-pr-action@v1`
- **Causal Gate and Shield PR Action:** `uses: samvallad33/vestige@v7.3.0`
- **Clean Uninstall:** `vestige uninstall` removes Vestige hook entries and MCP blocks without touching your other editor settings.

</details>

## What Vestige actually does for you

AI coding agents are great at writing code and terrible at remembering *why* your codebase is built the way it is. After a compaction or a new session, they overwrite careful bug fixes, ignore rules you already gave them, or run commands that wipe uncommitted work.

Vestige sits between your agent and your repo as a fast native Rust hook + local tamper-evident log (**Strata**):

```text
1. You tell your agent once:  "Never force-push main or skip pre-commit hooks."
   Vestige automatically:     Locks that rule into Strata so it survives every compaction.

2. Agent tries to run:        git reset --hard HEAD~1
   Vestige blocks it first:   BLOCKED (OP-004): wipes uncommitted work. Never reaches your shell.

3. Agent opens a guarded file:
   Vestige injects context:   Hands the agent the exact past fix & invariant before it edits a line.

4. Agent hits a regression:
   Agent calls retrotrace:    Traces backward from the broken file/error to the original decision
                              — or projects forward to see the blast radius before touching anything.
```

## Just 3 tools for your agent

Everything else (safety hooks, compaction recovery, commit receipts, read-path context) runs automatically in the background. Your agent only sees 3 clean tools:

| Tool | Plain-English job |
| :--- | :--- |
| **`fossilize`** | Seal a decision, bug fix, or rule into permanent local memory with the *why* attached |
| **`exhume`** | Pull exact memories back out by handle, file path, tag prefix, or recent history (no fuzzy vector guessing) |
| **`retrotrace`** | Trace backward from a file, symbol, or stack trace to the original cause — or project forward blast radius before an edit |

## Works with every major AI coding engine

One command (`vestige init --guard`) detects and wires your installed editors with native hooks and Windows-safe paths:

| Engine | MCP Server | Native Lifecycle Hooks |
| :--- | :---: | :---: |
| **Claude Code** | `~/.claude.json` | `~/.claude/settings.json` |
| **Codex CLI** | `~/.codex/config.toml` | `~/.codex/hooks.json` |
| **Cursor** | `~/.cursor/mcp.json` | `~/.cursor/hooks.json` |
| **Gemini CLI** | `~/.gemini/settings.json` | `~/.gemini/settings.json` |
| **Antigravity** | `mcp_config.json` | Antigravity plugin `hooks.json` |
| **GitHub Copilot** | `~/.copilot/mcp-config.json` | `~/.copilot/hooks/vestige.json` |
| **OpenCode** | `opencode.json` | `plugins/vestige/index.js` |
| **Cline** | Cline MCP config | `~/.cline/hooks/` |

Also supports **Windsurf**, **Zed**, **Roo Code**, **Kilo Code**, **VS Code**, **Claude Desktop**, **Kiro**, **Amazon Q**, and **Xcode**.

## Why teams trust it in production

- **102 deterministic local safety rules:** Stops `git reset --hard`, `git clean -fdx`, `terraform destroy`, unguarded `npm install`, `|| true` test masking, `.env` leaks, and hidden Unicode attacks locally in milliseconds — no LLM judge, no cloud round-trips.
- **Zero-friction fail-safe hooks:** Hot-path `PreToolUse` and `PostToolUse` hooks never lock your terminal over a stale spool or transient timeout. Want strict fail-closed CI mode? Set `VESTIGE_STRICT=1`.
- **Tamper-evident audit trail & Proof-Carrying PRs:** Every decision, commit, and blocked command is hash-chained with BLAKE3 and signed with Ed25519 in-toto DSSE envelopes so CI can verify AI-authored PRs offline via [`proof-carrying-pr-action`](https://github.com/samvallad33/proof-carrying-pr-action) for SOC 2 and EU AI Act compliance.
- **100% local, zero embeddings:** Pure Rust binary, single local data directory (`~/.vestige`), zero external model calls, zero subscription fees.

## Benchmarks

Every score below runs locally on a single CPU in pure fixed-point Rust at `$0.00` runtime cost with zero LLMs, zero vector embeddings, and zero neural networks. Top five suites reflect Wave 5 `639c761`; full `LongMemEval-S` and `ConvoMem` rows reflect the `v7.1.0` baseline.

| Benchmark | Metric | Score |
| :--- | :--- | :--- |
| **InMind** · 125 queries | Implicit Turn R@1 / R@5 / R@10 · Direct R@1 | **100.0%** / **100.0%** / **100.0%** · **99.2%** [MRR 1.000 / 0.992] |
| **STATE-Bench** · 86 episodes | Turn Exact R@1 / R@5 / R@10 | **96.51%** / **100.0%** / **100.0%** [MRR 0.9777] |
| **LongMemEval Temporal** · 211 queries | Session Any@1 / Any@5 · Knowledge-Update Any@1 / Any@5 / All@5 | **90.52%** / **98.58%** · **93.6%** / **100.0%** / **96.2%** |
| **BEAM 100K** · 355 queries | Packet Any@5 / Any@10 / Any@1 · Contradiction Any@1 / Any@10 | **79.44%** / **88.17%** / **48.73%** · **75.0%** / **100.0%** |
| **LoCoMo-10** · 1,982 queries | All / Blind Convs 6-10 Session R@1 | **78.25%** / **77.36%** [0.00% drift] |
| **LongMemEval-S** · 470 queries · v7.1.0 | Session Any@5 / Any@10 | **97.66%** / **99.57%** |
| **ConvoMem** · 100 queries · v7.1.0 | Turn Exact R@5 / Sess@5 | **93.0%** / **100.0%** |

Reproduce every number locally with `bash benchmarks/run_all.sh`, read the full tables in [benchmarks/README.md](benchmarks/README.md), browse the [Documentation Site](https://samvallad33.github.io/vestige/), or try the [Live WebGPU Demo](https://stara-companion.pages.dev/?v=pro-reset).

## Comparisons and security guides

- [All Comparisons Matrix](https://samvallad33.github.io/vestige/vs/) · [Vestige vs Mem0](https://samvallad33.github.io/vestige/vs/mem0/) · [Vestige vs Cognee MCP](https://samvallad33.github.io/vestige/vs/cognee/) · [Vestige vs claude-mem](https://samvallad33.github.io/vestige/vs/claude-mem/) · [Vestige vs Zep and Graphiti](https://samvallad33.github.io/vestige/vs/zep/) · [Vestige vs Supermemory](https://samvallad33.github.io/vestige/vs/supermemory/) · [Vestige vs Letta and MemGPT](https://samvallad33.github.io/vestige/vs/letta/) · [Vestige vs MCP Security Scanners](https://samvallad33.github.io/vestige/vs/mcp-security/)
- [Native Rust PreToolUse Hooks](https://samvallad33.github.io/vestige/hooks/) · [Offline in-toto DSSE Proof-Carrying PRs](https://samvallad33.github.io/vestige/proof-carrying-pr/) · [SOC 2 and EU AI Act Coding Agent Audit Logs](https://samvallad33.github.io/vestige/audit-log/) · [Machine-Readable llms.txt](https://samvallad33.github.io/vestige/llms.txt)

## Docs and license

[How Hooks and Strata Work](docs/HOW-HOOKS-AND-STRATA-WORK.md) · [Proof-Carrying PRs](docs/PROOF-CARRYING-PRS.md) · [Decision Receipts](docs/DECISION_RECEIPTS.md) · [Cursor Setup](docs/integrations/cursor.md) · [Codex Setup](docs/integrations/codex.md) · [Storage and Backups](docs/STORAGE.md) · [Upgrading to v7.3.0](docs/UPGRADING.md) · [Commercial Licensing](COMMERCIAL-LICENSE.md) · [Changelog](CHANGELOG.md) · [AGPL-3.0](LICENSE) by [@samvallad33](https://github.com/samvallad33)
