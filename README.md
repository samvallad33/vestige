# Vestige

**`BLOCK -> WALK -> LOCK`** for Claude Code, Cursor, Codex, and Gemini CLI in pure Rust. Native `PreToolUse` / `Stop` hooks block destructive commands and uninspected edits, **RSB backward tracing** (`retrotrace`) walks straight from a failure to the original decision, and Strata locks verified commit provenance and rules into a local BLAKE3 ledger so nothing is lost across compaction.

[![Rust](https://img.shields.io/badge/Rust-000000)](https://github.com/samvallad33/vestige)
[![License: AGPL-3.0](https://img.shields.io/github/license/samvallad33/vestige)](LICENSE)
[![Release](https://img.shields.io/github/v/release/samvallad33/vestige)](https://github.com/samvallad33/vestige/releases/tag/v7.2.4)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/samvallad33/vestige/badge)](https://securityscorecards.dev/viewer/?uri=github.com/samvallad33/vestige)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18505/badge)](https://www.bestpractices.dev/projects/18505)
[![Artifact Hub](https://img.shields.io/endpoint?url=https://artifacthub.io/badge/repository/vestige)](https://artifacthub.io/packages/search?repo=vestige)
[![Software Heritage](https://archive.softwareheritage.org/badge/origin/https://github.com/samvallad33/vestige/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/samvallad33/vestige)
[![Glama Score](https://glama.ai/mcp/servers/samvallad33/vestige/badges/score.svg)](https://glama.ai/mcp/servers/samvallad33/vestige)
[![Add to Cursor](https://img.shields.io/badge/Cursor-Install_MCP-000000)](cursor://anysphere.cursor-deeplink/mcp/install?name=vestige&config=eyJjb21tYW5kIjoidXZ4IiwiYXJncyI6WyJ2ZXN0aWdlLW1jcCJdfQ==)
[![Install in VS Code](https://img.shields.io/badge/VS_Code-Install_MCP-0098FF)](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%7B%22name%22%3A%22vestige%22%2C%22command%22%3A%22uvx%22%2C%22args%22%3A%5B%22vestige-mcp%22%5D%7D)
[![Listed on mcpservers.org](https://mcpservers.org/badge.svg)](https://mcpservers.org/servers/samvallad33/vestige)

## Install in one command

```bash
# Windows PowerShell installer (all 5 binaries + vestige init --guard)
irm https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.ps1 | iex

# macOS / Linux shell installer (all 5 binaries + vestige init --guard)
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh

# macOS / Linux via Homebrew
brew install samvallad33/tap/vestige

# Cross-platform via uvx (PyPI binary wheels)
uvx vestige-mcp
```

Each installer verifies SHA-256 checksums, installs `vestige-mcp`, `vestige`, `vestige-hook`, `vestige-restore`, and `vestige-upgrade`, and runs `vestige init --guard` (registering hooks directly in `~/.claude/settings.json`, writing a compaction-proof `.claude/rules/vestige-live.md` inside git repos, and wiring Cursor, Codex CLI, and Gemini CLI with Windows-safe paths).

<details>
<summary>Scoop, Docker OCI, standalone binaries, manual MCP JSON, Nix, and GitHub Actions</summary>

- Scoop on Windows via Main bucket: `scoop install vestige`
- Mise / Aqua: `mise use -g aqua:samvallad33/vestige`
- OCI container: `docker run -i --rm ghcr.io/samvallad33/vestige:7.2.4`
- Prebuilt binaries for macOS, Linux, Windows, and Android: [GitHub Releases v7.2.4](https://github.com/samvallad33/vestige/releases/tag/v7.2.4)
- Nix: `nix run github:samvallad33/vestige`
- Manual MCP config: `{"mcpServers":{"vestige":{"command":"uvx","args":["vestige-mcp"]}}}`
- Proof-Carrying PR Action: `uses: samvallad33/proof-carrying-pr-action@v1`
- Causal Gate and Shield PR Action: `uses: samvallad33/vestige@v7.2.4`

</details>

## What happens in a live session

Instead of waiting for an AI model to remember a rule, Vestige wires a fast native Rust hook binary directly into your editor lifecycle and writes every event into a local BLAKE3 hash-chained ledger called Strata.

```text
1. You state a rule once:   "Never bypass pre-commit hooks or force push to main."
   Vestige PreInvocation:   Auto-saved to Strata as a pinned owner directive.

2. Agent tries:             git reset --hard HEAD~1
   Vestige PreToolUse:      BLOCKED (OP-004): `git reset --hard` wipes uncommitted work.

3. Agent edits guarded code:
   Vestige PreToolUse:      BLOCKED (Chesterton's Fence): inspect why this fix exists before editing.

4. You make a git commit:
   Vestige post-commit:     Automatically writes a commit receipt to Strata anchored to the SHA and diff.
```

You can read the full breakdown in [How Hooks and Strata Work](docs/HOW-HOOKS-AND-STRATA-WORK.md).

## What Vestige fixes

- **Stops destructive commands before they execute:** Vestige enforces 102 deterministic local rules that stop commands like `git reset --hard`, `git clean -fdx`, `terraform destroy`, `npm install` without `--ignore-scripts`, hidden `|| true` test masking, `.env` secret leaks, and concealed Unicode smuggling before the shell runs them. Every check happens locally in Rust in milliseconds without calling an LLM judge or sending code to the cloud.
- **Saves rules, research, and commits automatically:** When you state a standing rule in chat, Vestige detects and saves it to Strata as a pinned directive before your agent finishes replying, requires structured causal or research provenance on every save, and records git commit receipts automatically so nothing gets forgotten after a context reset.
- **Stops agents from breaking guarded fixes and guessing in loops:** Chesterton's Fence blocks edits to code protected by a past fix until the agent inspects the original cause, while Anti-Spiral halts repeated failed commands and forces root-cause tracing with `retrotrace`.
- **Creates a tamper-evident coding agent audit log and proof-carrying PRs:** Every decision, commit, and blocked command is appended to Strata and verified before a turn ends. Vestige also signs local test runs as standard in-toto Statement v1 DSSE envelopes using Ed25519 keys, allowing CI to verify AI-authored pull requests offline with [`proof-carrying-pr-action`](https://github.com/samvallad33/proof-carrying-pr-action) for SOC 2 and EU AI Act audit trails.

## Agent Tools

Vestige exposes strictly 3 MCP tools to agents while session boot, pre-execution policy, compaction recovery, and commit receipts run automatically in the control plane:

| Tool | Purpose |
| :--- | :--- |
| `exhume` | Reads exact handle, batch handles, tag prefix, file context, or recent memories with proof receipts |
| `retrotrace` | Traces backward lineage, projects forward blast radius, checks Chesterton's Fence before edits, explains obstructions, and bundles test proofs |
| `fossilize` | Single gated write for anchored code decisions, research findings, supersessions, and stop closures |

## Benchmarks

Every result below runs locally on a single CPU in pure Q16.16 fixed-point Rust at `$0.00` runtime cost without external language models, vector embeddings, or neural networks, and passes the zero-hardcoding audit across all ten pinned CC0 and public-domain lexicons. The top five suites reflect Max-Retrieval Ratchet Wave 5 `639c761`, while the full `LongMemEval-S` and `ConvoMem` rows retain their `v7.1.0` baseline measurements.

| Benchmark | Metric | Score |
| :--- | :--- | :--- |
| **InMind** · 125 queries | Implicit Turn R@1 / R@5 / R@10 · Direct R@1 | **100.0%** / **100.0%** / **100.0%** · **99.2%** [MRR 1.000 / 0.992] |
| **STATE-Bench** · 86 episodes | Turn Exact R@1 / R@5 / R@10 | **96.51%** / **100.0%** / **100.0%** [MRR 0.9777] |
| **LongMemEval Temporal** · 211 queries | Session Any@1 / Any@5 · Knowledge-Update Any@1 / Any@5 / All@5 | **90.52%** / **98.58%** · **93.6%** / **100.0%** / **96.2%** |
| **BEAM 100K** · 355 queries | Packet Any@5 / Any@10 / Any@1 · Contradiction Any@1 / Any@10 | **79.44%** / **88.17%** / **48.73%** · **75.0%** / **100.0%** |
| **LoCoMo-10** · 1,982 queries | All / Blind Convs 6-10 Session R@1 | **78.25%** / **77.36%** [0.00% drift] |
| **LongMemEval-S** · 470 queries · v7.1.0 | Session Any@5 / Any@10 | **97.66%** / **99.57%** |
| **ConvoMem** · 100 queries · v7.1.0 | Turn Exact R@5 / Sess@5 | **93.0%** / **100.0%** |

You can reproduce every number locally with `bash benchmarks/run_all.sh`, read the full tables in [benchmarks/README.md](benchmarks/README.md), browse the [Benchmark and Documentation Site](https://samvallad33.github.io/vestige/), or explore the [Live WebGPU Demo](https://stara-companion.pages.dev/?v=pro-reset).

## Comparisons and security guides

- [All Comparisons Matrix](https://samvallad33.github.io/vestige/vs/) · [Vestige vs Mem0](https://samvallad33.github.io/vestige/vs/mem0/) · [Vestige vs Cognee MCP](https://samvallad33.github.io/vestige/vs/cognee/) · [Vestige vs claude-mem](https://samvallad33.github.io/vestige/vs/claude-mem/) · [Vestige vs Zep and Graphiti](https://samvallad33.github.io/vestige/vs/zep/) · [Vestige vs Supermemory](https://samvallad33.github.io/vestige/vs/supermemory/) · [Vestige vs Letta and MemGPT](https://samvallad33.github.io/vestige/vs/letta/) · [Vestige vs MCP Security Scanners](https://samvallad33.github.io/vestige/vs/mcp-security/)
- [Native Rust PreToolUse Hooks](https://samvallad33.github.io/vestige/hooks/) · [Offline in-toto DSSE Proof-Carrying PRs](https://samvallad33.github.io/vestige/proof-carrying-pr/) · [SOC 2 and EU AI Act Coding Agent Audit Logs](https://samvallad33.github.io/vestige/audit-log/) · [Machine-Readable llms.txt](https://samvallad33.github.io/vestige/llms.txt)

## Docs and license

[How Hooks and Strata Work](docs/HOW-HOOKS-AND-STRATA-WORK.md) · [Proof-Carrying PRs](docs/PROOF-CARRYING-PRS.md) · [Decision Receipts](docs/DECISION_RECEIPTS.md) · [Cursor Setup](docs/integrations/cursor.md) · [Codex Setup](docs/integrations/codex.md) · [Storage and Backups](docs/STORAGE.md) · [Cognitive Sandwich](docs/COGNITIVE_SANDWICH.md) · [Gendlin Focusing](docs/GENDLIN_FOCUSING.md) · [Commercial Licensing](COMMERCIAL-LICENSE.md) · [Changelog](CHANGELOG.md) · [AGPL-3.0](LICENSE) by [@samvallad33](https://github.com/samvallad33)
