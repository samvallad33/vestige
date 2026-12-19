# Reference

Sections moved out of the README so the front page stays short. The text below is the previous README copy, unchanged.

## The cause never looks like the bug

Agents re-learn the same lessons. They recommend a change you already tested and rejected, re-derive a fix that was already written down, and treat every session as if the last one never happened. Vestige is the local memory an MCP client calls while you work: `smart_ingest` stores, `recall` finds a memory by an exact handle, and `causal_walk` walks a failure backward along edges the log recorded. Memory strength follows FSRS scheduling, and every write comes back with a receipt you can replay against the log.

<p align="center">
  <a href="https://raw.githubusercontent.com/samvallad33/vestige/media/vestige-black-box.mp4">
    <img src="https://raw.githubusercontent.com/samvallad33/vestige/media/black-box-cause.gif" alt="Vestige Black Box, recorded on v3.1" width="100%">
  </a>
</p>

<p align="center"><sub>Recorded on v3.1 with <code>vestige backfill --contrast</code>. Since 4.0 the backward walk is <code>causal_walk</code>, which follows only recorded edges from an explicit start point. <a href="https://raw.githubusercontent.com/samvallad33/vestige/media/vestige-black-box.mp4">Watch the walk</a>.</sub></p>

## Install

> Historical README sections retained for reference. For current `v7.2.1` setup, 3-tool agent surface, native Rust `vestige-hook`, and benchmarks, see the root `README.md`.

Each release archive holds four binaries: `vestige-mcp`, `vestige`, `vestige-hook`, and `vestige-upgrade`. Keep all four in one folder. No Docker, no signup, no compile step, and nothing downloads on first start.

**macOS and Linux.** The recommended installer selects your platform, verifies
the release checksum, and puts all four binaries in `~/.local/bin`:

```bash
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/install.sh | sh
```

To detect supported local clients and configure their **memory-server**
connection with backups before each config change, run the optional setup
wizard after installing:

```bash
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh
```

The setup wizard covers memory-server MCP configuration only. It does not
install or enable an Operator execution gate. Its Proof Pulse separates a
written local configuration from a verified live client connection: restart the
selected client and check its MCP tools before treating it as connected.

For a no-write preview, pass `--dry-run`; for automation, pass one explicit
`--client <name>` or `--all --yes`:

```bash
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh -s -- --dry-run
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh -s -- --client claude-code
curl -fsSL https://raw.githubusercontent.com/samvallad33/vestige/main/scripts/setup.sh | sh -s -- --all --yes
```

To install a particular archive manually, use:

```bash
mkdir -p ~/.local/bin
curl -fsSL https://github.com/samvallad33/vestige/releases/latest/download/vestige-mcp-aarch64-apple-darwin.tar.gz | tar -xz -C ~/.local/bin
```

Use the archive for your machine:

| Machine | Archive |
|---|---|
| Mac with Apple silicon | `vestige-mcp-aarch64-apple-darwin.tar.gz` |
| Mac with Intel | `vestige-mcp-x86_64-apple-darwin.tar.gz` |
| Linux x86_64 (glibc 2.35+: Ubuntu 22.04, Debian 12 and newer) | `vestige-mcp-x86_64-unknown-linux-gnu.tar.gz` |
| Linux arm64 (same glibc floor) | `vestige-mcp-aarch64-unknown-linux-gnu.tar.gz` |
| Windows x86_64 | `vestige-mcp-x86_64-pc-windows-msvc.zip` |

Then check it:

```bash
vestige-mcp --version
```

It should print the current Vestige release version. If the shell says command not found, `~/.local/bin` is not on your PATH yet: add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc` (or `~/.bashrc`) and open a new terminal. If it prints an older version, an older install comes first on your PATH; `which -a vestige-mcp` lists them.

On a Mac, download with `curl` as above rather than a browser. A browser marks the files as quarantined and macOS then refuses to run them. If you already used a browser, clear the flag with `xattr -d com.apple.quarantine ~/.local/bin/vestige*`.

**Windows.** Download `vestige-mcp-x86_64-pc-windows-msvc.zip` from [the latest release](https://github.com/samvallad33/vestige/releases/latest), unzip all four `.exe` files into one folder, and add that folder to your PATH.

**Homebrew** (macOS and Linux): `brew install samvallad33/tap/vestige`.

Every archive has a `.sha256` file beside it on the release page. Do not install this version with npm: the npm package still serves 3.0.0.

**Connect your agents.** The MCP command is `vestige-mcp`:

| Client | Setup |
|---|---|
| Claude Code | `claude mcp add vestige vestige-mcp -s user` |
| Codex | `codex mcp add vestige -- vestige-mcp` |
| Cursor / VS Code / Windsurf | [docs/integrations/](docs/integrations/) |
| Claude Desktop, and any other app you start from the Dock or Start menu | the JSON below, with the full path from `which vestige-mcp` (desktop apps do not read your shell's PATH) |
| Cline / Continue / Zed / Goose | the JSON below, in that client's MCP settings |

```json
{
  "mcpServers": {
    "vestige": { "command": "vestige-mcp" }
  }
}
```

**Use it from every agent at once.** Claude Code in three terminals, Cursor, Codex and Claude Desktop can all run Vestige at the same time on one machine. The first one to start serves the store and the others connect to it, so every agent reads and writes the same memory through one writer. When that first agent quits, one of the others takes over and keeps its session.

`vestige-mcp` also takes `--data-dir <PATH>`, `--http`, `--no-http`, and `--http-port <PORT>` (default 3928, and passing the flag turns HTTP on). HTTP binds to `127.0.0.1` unless `VESTIGE_HTTP_BIND` is set. `VESTIGE_AUTH_TOKEN` overrides the bearer token. `VESTIGE_HTTP_ALLOWED_ORIGINS` is a comma-separated browser allowlist. `VESTIGE_DASHBOARD_ENABLED=1` starts the dashboard from the server; `VESTIGE_DASHBOARD_PORT` defaults to 3927. `VESTIGE_SYSTEM_PROMPT_MODE` is `minimal` or `full`. `RUST_LOG` filters logs. `VESTIGE_DATA_DIR` is the data directory when `--data-dir` is absent. The Strata log lives in `log/` inside that directory.

Optional output defaults live in `<data-dir>/vestige.toml`. A missing file uses the built-in defaults. An explicit MCP argument wins over the file.

```toml
[defaults]
profile = "default"       # lean | default | audit | research
detail_level = "summary"  # brief | summary | full
limit = 10
```

`lean` presets brief detail and a limit of 5. `audit` presets full detail. `research` presets full detail and a limit of 25. `default` leaves the historical tool limits alone.

Nothing leaves the machine by default. A default 4.x build has no embedding model and no startup version check. `source_sync` (`--features connectors`) and `vestige sync --cloud` (`--features cloud-sync`) are the only calls that use the network, and neither feature is in a 4.x release build. Full walkthrough: [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md).

`vestige --help` lists the CLI. `--data-dir` is global.

<a id="upgrading-from-v3"></a>
## Upgrading from v3

Quit every app that runs Vestige v3 (each agent, the dashboard, any background job), point all of them at the 4.x `vestige-mcp`, and start them again. A v3 server left running keeps writing to `vestige.db`, which 4.x no longer reads after the upgrade.

Point 4.x at your existing data directory. The first launch finds `vestige.db`, builds a Strata log from it next to the file, verifies that log against a signed migration receipt, and only then publishes it as `log/`. The v3 file is never modified. A backup copy is written first, owner-only.

What carries over: every memory with its scope, tags and scheduling state; links; supersession; suppression (suppressed memories stay hidden); intentions; and code anchors. Links v3 inferred by similarity come across as `legacy_inferred` history. They are kept, and they never count as recorded evidence.

On a real 297 MB store with 8,902 memories in 34 scopes, the first launch took about 17 seconds before the MCP handshake answered, and average retention right after the upgrade was 0.810 against 0.8105 computed by v3 itself. Agents that start during the upgrade wait for it and then connect; there is nothing to coordinate by hand.

If the upgrade fails, the v3 data is untouched and the message says so. A `vestige.db` that is unreadable, empty or not plain SQLite is refused by name, never treated as an empty store, and a symlinked `vestige.db` is followed to the real file so memories that live only in its WAL come across. You can keep using v3.1.1 meanwhile. `vestige strata-verify <data-dir>` checks the log and its migration receipt at any time.

If you installed v3 with npm, make sure your agents now run the 4.x binary: `vestige-mcp --version` should print a 4.x version, and `which -a vestige-mcp` shows every copy on your PATH in the order they are found.

<a id="recall-by-handle-not-resemblance"></a>
## Recall by handle, not resemblance

Vestige does not rank text by meaning. There are no embeddings and no fuzzy match. `recall` takes a handle (a memory id, a unique id prefix of 8 or more characters, or an exact tag). A free-text query that is not a handle is ranked by exact-token BM25 over the stored text. `reason` and `contradictions` still return `similarity_disabled`.

| | Resemblance search | Vestige 4.x |
|---|---|---|
| How a memory is found | Similarity to the query | An exact handle, or exact-token BM25 over stored text |
| What counts as a link | Anything that scores close | Only an edge the log recorded. Imported v3 links are marked `legacy_inferred` |
| Walking back from a failure | Nearest lookalikes | `causal_walk` from the memory that records the symptom, backward over recorded edges, at most 8 hops and 500 nodes by default. Any start point (failing test, stack frame, CI run, version range, or a plain `logged_write`) carries that memory's id as `node_id` |
| Proof of a write | None | A receipt per write. `receipt replay` re-derives the state from the log |
| Unused memories | Persist at full weight | Fade under FSRS scheduling |
| Your data | Often a hosted index | A signed, append-only log in the data directory |

`causal_walk` never guesses. With no start point it returns `needs_report` and names what is missing. A start point with no `node_id` is not walked: `start_points` in the response says so, with the reason, for each one. A walk that finds no cause says why in `emptyBecause`, from the edges the log holds. `forgotten_lesson` walks backward from a failure the same way and ranks fix or lesson memories by how far they have faded.

<a id="retroactive-salience-backfill"></a>
## Retroactive Salience Backfill

New information can change the importance of an older memory. Backfill walks
backward through Strata's recorded relationships and exact shared entities,
then raises or lowers earlier memories' salience. It does not rank by text or
embedding similarity, invent a relationship, or update a memory newer than the
trigger. `causal_walk` remains the separate investigation tool: "what caused
this?"

For a personal-memory example, save **"Maya felt off after dinner at Bangkok
Garden"** with entities `person:Maya` and `place:Bangkok Garden`. Later, save
**"Maya has a peanut allergy"** with entity `person:Maya` and attribute
`allergy:peanut`. The shared entity is Maya. Backfill raises the earlier reaction
because the new health fact makes it relevant. It makes no claim that Bangkok
Garden serves peanuts, and it leaves a different person's experience at the
same restaurant unchanged.

When an agent plans Maya's birthday dinner, it resolves Maya to the exact handle
`person:Maya` and calls `recall` with that handle. Recall orders the connected
memories using the updated salience, so Maya's reaction can be considered before
choosing a venue. Natural-language text is not silently turned into a fuzzy
memory query.

Backfill runs automatically when a new memory is saved. Set
`VESTIGE_BACKFILL_AUTOFIRE=0` (`false`, `off`, and `no` also work) to disable
automatic runs. Manual review and exact undo remain available:

```bash
vestige backfill <trigger-memory-id> --dry-run
vestige backfill <trigger-memory-id>
vestige backfill undo <receipt-id>
```

The MCP tool accepts `backfill` with `trigger_id`, `dry_run`, and an `action`
(`run`, `receipts`, or `undo`). Each applied change records the earlier memory,
old and new scores, triggering memory, exact shared entity, reason, and time.
Dry runs write nothing. A repeated cause/trigger pair does not compound; undo
restores the score recorded before that change. Raises retain the original
bounded stability step, `min(stability * 1.5, stability + 365)`, with a matching
bounded decrease and floor for lowering.

See the [release procedure](releases/v5.0.1.md) for source verification,
platform archives, checksums, package review, and rollback requirements.

<a id="whats-new-in-v5"></a>
## What's new in v5

[5.0.0 PRECEDENT](https://github.com/samvallad33/vestige/releases/tag/v5.0.0) shipped on October 18, 2026. Vestige now reads its own enforcement record.

- **`precedent`.** Any connected agent can ask what the gate stopped or allowed, under which rule, and which permit answered each stop. It reads the gate's own receipts, writes nothing and cannot issue a permit, so a stopped agent can see why instead of retrying.
- **18 tools and no vectors.** Vestige advertises 18 MCP tools, adds `precedent` and `gather`, and ships no embedding runtime. Free-text recall returns `similarity_disabled`; a memory is found by its exact id or tag.
- **`gather`.** Point it at a GitHub issue and it records the issue, its comments, the linked pull requests and the commit window as receipts, then walks back toward the cause. It reads GitHub through the `gh` CLI. When something was missing, `missingReceipts` names it instead of guessing a cause.
- **Rules that survive compaction.** `vestige hook session-start` brings your pinned decisions and corrections back after every compaction. `vestige init` registers it for Claude Code; see the [rules hook guide](integrations/claude-code-rules-hook.md).
- **The PRECEDENT journey.** `vestige init precedent` follows one real stop from your machine around the loop: the stop, its receipt re-derived from its own bytes, the precedent and the verdict.
- **A rebuilt dashboard** on WebGPU, with the gate's receipts in its Guard view.
- **Operator Lite 0.3.10.** It blocks from install with 30 rules, reads the shell commands inside `python -c` and `node -e` code, sees through wrappers such as `sudo -u root`, `env -S` and `busybox`, and stops an agent from throwing away uncommitted git work.
- **Operator gate, 102 STOP rules.** `vestige init --guard` installs Operator 6.2.1 when no gate is present: OP-000 through OP-114, with OP-086–OP-097 and OP-100 reserved. The pinned Operator Lite core sits beside it and judges every call. Classification does not call a model and does not open a network connection. An existing gate file is left as it is.
- **Tested end to end.** [`full_flow_stdio.rs`](../crates/vestige-mcp/tests/full_flow_stdio.rs) runs the whole loop on the shipped binaries in CI on Linux and macOS: the gate stops a call, the stop is recorded, a second agent recalls it and walks it back to its rule, and an ALLOW ONCE runs exactly once.

<a id="ghostlink-the-negative-space"></a>
## GhostLink: the negative space

`ghostlink` finds pairs of memories nobody has combined yet and hands one to your agent to compose. Every pair comes with its proof, built only from what the log recorded: ids, exact tags and types, typed edges, woven outcomes and FSRS state. No text, embeddings or keyword overlap.

- **Bridge lens** (the default): two memories within three hops over recorded `touched`, `derived_from` or `closed_by` edges that were never woven together. The shortest path is the proof. Pairs rank by hop proximity, how rarely each memory has been composed, retention, and the outcomes earlier pairs recorded.
- **Divergent lens**: two memories joined by no recorded edge at all, scored `min(path length, 7) × divergence`, where divergence is how few typed neighbors they share. When a memory has no typed neighbors there is nothing to measure, so the pair is a *forced juxtaposition* picked by a deterministic sampler, with no invented score. Links imported from v3 can only lower a score, never raise one.
- **Weave** records what came of a pair (`helpful`, `dead_end`, `accepted`, …): a composition memory plus a `derived_from` edge to each member, each with a receipt. Later proposals learn from it. A weave can carry `evidence` from outside: the URL, the sha256 of what was fetched, and when. Each finding is tagged `evidence:<sha256>`, and Vestige never fetches the URL itself.

```json
{"mode": "propose", "lens": "divergent", "limit": 5}
```

`map`, `inspect`, `explore`, `bounty`, `predict` and `harden` read and seed around the same graph. Reading never writes to the log.

## 🛡️ Every write is admitted

Each Strata frame carries the BLAKE3 hash of the frame before it, sealed segments carry an Ed25519 signature (a segment is sealed at backup, nightly by default), and `vestige strata-verify` checks all of it while the server keeps running.

On a Strata log a write is proposed, checked by the gate, and admitted as an effect, and the call returns an `eff-` receipt. `receipt get` shows what that write did. `receipt replay` rebuilds the state from the log and reports any mismatch. `selftest` plants a known cause in a throwaway copy of your store and checks that the walk finds it, without touching the live store.

The Memory PR review modes from v3 (`risk_gated`, `paranoid`) are not available on a Strata log in 4.x. A review setting carried over from v3 reads as `fast`, and the dashboard's Memory PR list says review is unavailable.

**Recorded run on v3.1: [THE LIVE GATE](https://github.com/samvallad33/vestige/releases/tag/launch-night-live-gate-20260914).**

<a id="managed-continuity"></a>
<a id="backups-and-export"></a>
## 🔄 Backups and export

`maintain` action `backup` copies the whole Strata log into `<data-dir>/backups/` and reports its size. From a terminal, `vestige backup <new-folder>` does the same, and it works while your agents are running: it asks their Vestige server for the copy. To restore, stop Vestige and copy the backup's `log/` back into the data directory. Backups are owner-only (folders `0700`, files `0600`), and a log that fails verification is refused rather than copied. `session_start` reports `needsBackup` and `needsDream` from the last backup and dream that actually completed.

The log has one writer. CLI commands that open it directly, such as `vestige stats` or `vestige ingest`, run only while no Vestige server holds the store, and they name the process that does. `maintain` action `export` writes every live memory as JSON or JSONL into `<data-dir>/exports/`.

Portable archives, file sync and hosted sync are not available on a Strata log in 4.x. The CLI says so when you call them.

<a id="vestige-pro"></a>

## The receipts: Silent Rotation

Measured on v3.1, where recall still used hybrid search:

| Arm (6 models, 25 trials) | Converged correct | Converged wrong | Split |
|---|---|---|---|
| No memory | 0/25 | **21/25** | 4/25 |
| Dense cosine RAG | 4/23 | **12/23** | 7/23 |
| Vestige | 20/23 | **0/23** | 3/23 |

Outcomes come from `tests/by_model_tables.py`: a trial is correct when the tests were green, the production replay passed, and the key was right; wrong when the tests were green but production failed; split when the merge conflicted.

## The science

Write-up: [docs/SCIENCE.md](docs/SCIENCE.md).

| Mechanism | In 4.x | Source in the code |
|---|---|---|
| FSRS scheduling | Every card, native or imported, decays and strengthens under FSRS in the Strata kernel | `strata-kernel` `fsrs` |
| Memory dreaming | `maintain` actions `dream` and `dream_compile` replay recorded edges and strengthen co-activated ones | `dream`, `dream_compile` |
| Active forgetting | `suppress` takes a memory out of every read and keeps its bytes | `suppress` |
| Causal walk | Backward over recorded edges only, bounded and deterministic | `causal_walk` |
| Prediction-error gating, synaptic tagging, spreading activation, narrative edges, Retroactive Salience Backfill | In the v3 engine. The 4.x default build does not use them, because each depends on similarity or inferred links | `vestige-core` (v3 engine) |

## The tools

`tools/list` advertises these 18 tools, sorted by name. The list is compact: every field a call can send is on the wire with its type, prose and deep structure move one call deeper, and filter fields are grouped under `filters` and `source` (sent either grouped or flat). The serialized catalog is about 20 KiB. `memory_status` with `view=tools` lists every tool; set `tool` to a name for that tool's full input schema. Actions a Strata log cannot honor are left out of the schema and refused with the reason.

| Tool | Purpose |
|---|---|
| `causal_walk` | Walk a failure backward from explicit start points over recorded edges |
| `codebase` | Remember a pattern or decision with code anchors, fetch context marked current or stale (with every scope that holds the codebase's patterns, decisions and change records), `verify` anchors against source (saying what `limit` left unchecked), `reanchor`, and `ingest_repo`: the commits of a checkout, read from the top of its working tree, as anchored change records in their own scope (previews first) |
| `dedup` | `scan` for duplicates, `undo` a recorded operation, `tag_rename` and `tag_merge` with a preview, `policy` |
| `forgotten_lesson` | Faded fix or lesson memories behind a failure, over recorded edges |
| `gather` | Record a GitHub issue hunt as receipts in one scope (the issue, its comments, the pull requests that cross-reference it, and with `repoPath` the commit window of a local checkout), then propose GhostLink leads and run `causal_walk` from the issue. `missingReceipts` names what was missing. It reads GitHub through the `gh` CLI, the one open-world tool |
| `ghostlink` | Never-composed memory pairs, each with its proof from recorded edges only. `propose` with lens `bridge` (within three typed-edge hops, never woven) or `divergent` (no recorded edge at all; a forced juxtaposition when nothing can be measured), `weave` an outcome (a write with receipts), `inspect` woven compositions, `explore` typed paths, `map`, `bounty`, `predict`, and `harden` to seed invariant laws once. `graph` still answers as a hidden alias |
| `intention` | `set`, `check`, `update`, `list`. `graph` runs the evidence-aware plan |
| `maintain` | `dream`, `dream_compile`, `gc` (dry run unless you turn it off), `importance_score`, `backup`, `export`. `consolidate` is refused on a Strata log, where every phase is a no-op |
| `memory` | `get`, `get_batch`, `state`, `promote`, `demote`, `edit`. Demote does not delete. An edit admits a successor and keeps its code anchors |
| `memory_status` | `health`, `retention`, `timeline`, `changelog`, `provenance`, `coverage`, `stats`, `tools` |
| `precedent` | What the Operator gate stopped or allowed, under which rule, and the permit that answered each stop, read from its receipts and permits in `$OPERATOR_HOME` or `~/.operator`. Filter by `since`, `cwd`, `source`, `session`, `rule` and `decision`. It writes nothing and cannot issue a permit |
| `project` | Preview a fenced region of `CLAUDE.md` or `MEMORY.md`. `write` needs `confirm=true` and replaces only the fence |
| `recall` | Find memories by exact handle: id, unique prefix, or exact tag |
| `receipt` | `get` a receipt, or `replay` it against the log |
| `selftest` | Plant a known cause in a throwaway copy and check the walk finds it |
| `session_start` | Status, open intentions for the scope (with id, due date and an overdue mark), backup and dream needs, and codebase context under one budget; when the scope holds none of a codebase's code memories, it names the scopes that do. It writes nothing. Queries are answered with a notice: memories are found by handle |
| `smart_ingest` | Store one memory, or up to 20 with `items`. `links` declares typed edges to existing memories (`derived_from`, `evidence_of`, `closes`), each with its own receipt, which is what GhostLink's bridge lens walks. Secrets are refused unless you say otherwise |
| `suppress` | Take a memory out of every read. The log keeps its bytes, and on Strata it cannot be undone. `destructiveHint` is true |

**Withheld since 4.0.** `purge` is the one tool 4.x does not ship. On an append-only signed log a purge could hide a memory but not erase its bytes, and a tool called purge must not pretend otherwise. `purge`, `memory` action `purge` or `delete`, and `delete_knowledge` return `unavailable_in_4_0`. Real erasure is planned as crypto-erasure ([#402](https://github.com/samvallad33/vestige/issues/402)).

Full contracts: [docs/TOOL-CONTRACTS.md](docs/TOOL-CONTRACTS.md) · Hygiene and standing habits: [docs/MEMORY_HYGIENE.md](docs/MEMORY_HYGIENE.md)

## The dashboard

```bash
vestige dashboard
```

The server binds **http://127.0.0.1:3927** and redirects `/` to **/dashboard**. It works while your agents are running: the Vestige server they share serves the dashboard until you press Ctrl+C. It answers only to `127.0.0.1` and `localhost` on its port. Only its own page can change memory; a script needs `Authorization: Bearer $VESTIGE_AUTH_TOKEN` ([Dashboard access](docs/CONFIGURATION.md#dashboard-access)). The observatory steps a fixed 60fps clock, 720 frames, 12 seconds, and can export that loop as an mp4. Share artifacts are structure-only: the shape of the store, not the memory text.

## Under the hood

| | |
|---|---|
| Engine | Rust 2024. Release archives ship `vestige`, `vestige-mcp`, `vestige-restore`, and `vestige-upgrade` |
| Store | Strata: an append-only log of borsh frames, hash-chained; a sealed segment carries a signed trailer. Writes are proposed, gated and admitted; the state is re-derived by replaying the log. No SQLite is linked into the shipped binaries |
| Recall | Exact handles only. No embeddings, BM25, FTS or keyword matching |
| Size | `vestige-mcp` is about 8.0 MB on macOS arm64 |
| First run | Nothing to download. On a v3 data directory, the first launch runs the upgrade before the MCP handshake |

