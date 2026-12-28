# Changelog

All notable changes to Vestige will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [7.2.4] - 2026-12-25

### Fail-Closed Hardening, Zero Passive Warnings & Complete Nervous System Wiring
- **New lessons come first (`tools/lessons.rs`):** Looking up a file, or naming it in a prompt, puts its five newest lessons and root causes at the top. Results were ordered by a strength that grows with use, so older memories hid the lesson saved today.
- **`causal_walk` from a file reaches its lessons (`tools/causal_walk.rs`):** The walk starts with the newest lessons saved on that file, then follows their links. Once one commit of a file had been imported, its saved lessons were skipped.
- **Edits no longer hide a spiral (`tools/reflex/spiral.rs`):** Anti-Spiral counts the failure itself. When the same failure comes back a third time, the failing command is blocked until `causal_walk` or `recall` runs, whatever was edited in between. A different failure starts the count again, so progress is never blocked. Every edit had cleared the count since December 17.
- **Only the owner makes rules (`tools/remember_unified.rs`, `vestige approve-rule`):** A `RULE:` line or `forbid:` tag saved by an agent is a proposal. It is not enforced and is not shown to other agents as a rule until the owner runs `vestige approve-rule <id>` in a real terminal. Rejected fixes inside a lesson still block at once.
- **No rebuild on every call (`tools/reflex/enforce.rs`):** The offline copies of lessons and rules are written when the store changed, a copy was altered, or a minute has passed. They were rewritten from the whole store on every hook call.
- **One changed line (`tools/reflex/enforce.rs`):** An edit is also checked as the file would be after it, so a rejected fix cannot be completed one line at a time.
- **Slow start (`crates/vestige-hook`):** A hook that has to start the server now waits up to 10.5 seconds for its first answer, and a blocking check waits 8, both inside the hook's own 12-second limit. It waited 2.5, so on a large store the first ordinary call was refused. A server that never answers still blocks the call.
- **Windows pipes (`crates/vestige-hook/src/detached.rs`):** The server a hook starts no longer inherits the hook's open handles, so it cannot keep the coding tool waiting on the hook's output.
- **Step A, Effect snapshot safety (`crates/vestige-mcp/src/tools/reflex/enforce.rs`):** Key snapshots by absolute path, scope lessons to the current repo, keep disk state intact when no pre-call snapshot exists while recording an open debt, and confirm backup copy on disk before any revert.
- **Step B, Unified rule enforcement:** Unified `is_authority_tag()`, accepted markdown and backticked prose `RULE:` forms, refused non-compiling or unsupported-unit rules loudly, removed passive `[inline context, not enforced]` banners in favor of hard blocks or explicit save-time refusal, applied phrase rules to repo-relative code and shell-written files, resolved subfolder `forbid-path` roots, added `forbid:X` tag compilation, preserved corrupt rule snapshots while rebuilding from all live memories, and prevented agents from locking out core tools or `remember`, `recall`, and `causal_walk`.
- **Step C, Infinite Stop persistence & RSB recovery (`enforce.rs`, `vestige-hook`, `native_init_proxy.rs`):** Removed Stop block caps so open debts block every time until cleared or waived by the owner in a real terminal (`vestige waive <id>`), persisted debts across restarts/compaction, added `CLAUDE_CODE_STOP_HOOK_BLOCK_CAP=0` in `vestige init`, traced failures backward via RSB, tightened rerun matching, added `pending_post` replay spooling, and raised IPC limits.
- **Step D, Full inline rule delivery:** Injected authoritative owner/pinned/rule invariants in full (up to 9,000 chars) at `SessionStart`, `UserPromptSubmit`, and `SubagentStart` ahead of memory pointers, excluded unrelated commit receipts, persisted signed offline rules context for dead-server fallback, and wired Codex capsule installation.
- **Step E, Live-server owner ingest & commit receipts (`attach.rs`, `server.rs`, `commit_receipt.rs`, `cli.rs`):** Added narrow `.serve.owner_ingest` and `.serve.commit_receipt` channels so `vestige ingest` and git post-commit receipts succeed while the server is running without enabling `--control-plane`, protected tokens under `OP-005`, and passed `Stdio::null()` on git subprocesses inside `vestige-mcp`.
- **Step F, Dynamic instructions & copy-pasteable block messages:** Built MCP instructions from exposed tools, documented exact `RULE:` syntax and handle-only `recall`, preserved `remember` schema descriptions through compaction, printed ready-to-send `remember` and `causal_walk` calls on blocks, displayed full `MEM-RULE` text and exact `OP-REJECTED-ALT` reasons, and switched `format_stop_stderr` from `precedent` to `recall`.
- **Step G, Timeouts, auto-start recovery & off switches:** Clamped hook watchdog default and max to `12,000ms`, shared an `8,000ms` budget across `UserPromptSubmit` RPCs, added `vestige-mcp --daemon` and locked detached auto-start retry with recovery commands in both reason and `systemMessage`, surfaced `ENFORCEMENT_OFF_MSG` when `--no-enforce` or `--mode shadow` is active, added `plugins/vestige/hooks/hooks.json` covering all 9 Claude Code hook events with `onFailure: "block"` on `PreToolUse`, enforced Claude Code `>= 2.1.295` in `vestige init`, and formatted every Stop block with block number, numbered open debts, clearing calls, and `Take the next step now.`
- **Your files are never overwritten:** when a rejected value appears on disk, for example after `git checkout`, Vestige reports it and holds `Stop`. It no longer restores an older copy of the file.
- **Other tools keep working:** host tools and third-party MCP tools that name no file and carry no command are allowed. Unknown tools that name a file or carry a script are held to the same rules as edits, reads and shell commands.
- **`Stop` only holds for debts the agent can clear:** a failed test or build, an unsaved edit inside the current git repo, an unreceipted commit, or a rejected value on disk. One failed `curl` or a scratch file outside the repo no longer holds it.
- **Host formats:** Antigravity `Stop` answers `continue` and its timeouts answer in JSON; Copilot `Stop` answers `block`; Cursor allows are explicit; Gemini CLI exit codes are read; the OpenCode plugin is written where OpenCode loads it. These follow each host's documentation. Only Claude Code blocking has been run inside the real app so far.
- **Codex:** new hooks do nothing until you approve them once with `/hooks`.
- **Note on v7.2.4:** `v7.2.3` remains an immutable public tag. See `docs/KNOWN_LIMITS.md` for Claude Code's 8-consecutive-block host limit, non-Stop hosts, and script edits outside watched files.

## [7.2.3] - 2026-12-23

### Reflex Unsaved-Edits Enforcement, Silent-Failure Audit & Security Packaging
- **Removed forged saved edit receipts:** Stopped `PostToolUse` from auto-recording edits as saved in `fa2b851c` so Stop enforces `[UNSAVED-EDITS]`, and added turn-scoped `settle_from_store` lookup in `5d6c79e2`, later fixed in `7.2.4` to scan newest-first with `.rev().take(16)`.
- **Unified `vestige hook dispatch`:** Delegated `vestige hook dispatch` to canonical `vestige-hook --with-reflex` in `f6daabcf` to eliminate split-brain behavior between CLI and native hook invocations.
- **Silent-Failure Audit Waves 1 to 4:** Completed Phase 1 Reflex reliability fixes, workspace clippy alignment, `PreCompact` restore, rule snapshot recovery, and `SILENT-OK` CI gating in `68a16a5f` and `5064dbd0`.
- **Supply chain & distribution:** Bumped `fips204` to `0.5.2` for `RUSTSEC-2026-0707`, added `cargo-binstall` metadata, Sigstore-attested CycloneDX SBOM, CodeQL SAST workflow, OpenSSF Scorecard and Best Practices badges, `codemeta.json`, and Homebrew, Scoop, AUR, and WinGet packaging templates in `d528e170`, `6dba2cf7`, `060c6920`, and `2e36576f`.
- **Known regression fixed in `7.2.4`:** `settle_from_store` in `5d6c79e2` scanned ascending oldest-first handle IDs with `.take(16)`, causing Stop to stay locked on files with more than 16 memories until `7.2.4`.

## [7.2.1] - 2026-12-09

### Forensic Security Hardening, Crash Recovery & 4-Gate Parity
- **12 Tier-1 Security, Crash Recovery & 4-Gate Parity Fixes from PR #908 and PR #909:**
  - Hardened Strata checkpoint recovery and crash consistency across `crates/strata-store`, `crates/strata`, `crates/strata-kernel`, and `crates/strata-verify` so durable frames above `head.sig` verify and refresh deterministically on reopen and torn tails truncate cleanly.
  - Enforced strict 4-gate parity across `vestige-hook`, `vestige gate-hook`, `agy-bridge.cjs`, and `hard-gates.cjs` covering embedded quote/backslash breakouts, invisible Unicode smuggling defenses, PowerShell `-EncodedCommand` parity, and `OP-005` / `OP-011` shell inspection.
  - Preserved machine-signed post-commit receipt tags while keeping human/agent reserved tags fail-closed in `remember_unified.rs`, and hardened `strata-mesh` SAS binding and `strata-passport` verification.
  - Closed every remaining `PR-Diff Mutation Gate` survivor across `vestige-hook` and `vestige-rules` with 100% green `Test Suite` and cross-platform E2E gates across Linux, macOS, and Windows.

## [7.2.0] - 2026-12-08

### Zero-Nudge Hard-Gate OS, 4-Organ Security Hardening, Gendlin Focusing & Local Vestige-SEED Guard
- **Full 4-Organ Hardening, 9 External Audit Exploits Closed, Swarm Quarantine & Stdio EOF Fix from PR #886:**
  - Closed all 9 external audit bypasses across `crates/vestige-hook`, `crates/vestige-rules`, and `packages/vestige-init/hooks`: multi-path patch smuggling, shell wrapper and subshell evasion, Unicode tag smuggling, relative temp-dir path tricks, sensitive auth and secret source edits via `SENSITIVE_EDIT_RE` requiring `precedent` secret scans, and single-use permit replay.
  - Wired Swarm OS `SubagentStop` quarantine across all 24 runtime adapters so tainted subagent state is sealed before returning to the parent agent.
  - Fixed the `biased;` EOF shutdown race in `crates/vestige-mcp/src/protocol/stdio.rs` so piped Linux glibc 2.35 release smoke checks terminate deterministically without truncating final JSON-RPC responses.
  - Achieved 0 missed mutants on `PR-Diff Mutation Gate` across `vestige-hook` and `vestige-rules` and added `hard-gate-compliance-gauntlet.test.js` alongside all 11 live-binary Node E2E suites verified across Linux, macOS, and Windows.
- **Zero-Nudge Hard Gates & Compiled Tool-Order Enforcement from PR #882:**
  - Replaced passive prompt reminders with single-source shared `packages/vestige-init/hooks/hard-gates.cjs` consumed identically across Antigravity, `@vestige/init`, and all 24 coding-agent runtimes.
  - Upgraded `crates/vestige-rules` to schema version 3 with `RequireToolBefore` and `ForbidToolUse` predicates, strict `causal_walk`-only `[CAUSAL-FIRST]` and `[FENCE/LABILE]` clearance, and `agent-compliance-monster-e2e.test.js` plus `zero-nudge-audit.test.js` enforced under zero-skip CI.
- **Gendlin Focusing 6-Movement Engine, Pantheon 7-Organ Chassis & Line-by-Line Audit from PR #881 and PR #887:**
  - Wired all 6 Gendlin Focusing movements end to end through `curate(action="focus")`, `session(action="status", view="focusing")`, `ClearingSpaceReport.lead_crux`, `FocusingProcessSummary`, `Modification::Explicate`, `StateTransitionReason::FeltShift`, `kernel-runtime.json` cold-start hydration, and live `curate(action="suppress")` untangling.
  - Wired core Pantheon hard-gate organs across `vestige-mcp` and `vestige-rules`: Matzinger 2-signal immune co-stimulation, Anokhin zero-test hollow-run detection, von Holst efference-diff collateral isolation, Tinbergen supernormal decoy and displacement guards, Bartlett anomaly pins across compaction, Galperin OBA standing-rule crystallization, and the unified `vestige_rules::mission` contract with Bateson double-bind escape.
  - Pruned dead modules including `auto_bind.rs` and `pairing::save_gate` and removed unused dependencies across 11 `Cargo.toml` manifests for zero-warning Rust compilation and zero-warning Clippy checks.
- **Function-Level AST Ingestion, Mandatory Decision-Why Schemas & `OP-REJECTED-ALT` Guard for Issue #874:**
  - Added deterministic function-level AST symbol span extraction across Rust, JS, TS, Python, and Go in `crates/vestige-core/src/codebase/anchor.rs`, `repo_ingest.rs`, and `remember_unified.rs`, indexing `symbol:<file>::<fn>` handles and causal edges.
  - Added structured `DecisionWhy` schemas in `crates/vestige-core/src/codebase/decision_why.rs` enforced on engineering `decision` and `pattern` saves under `CAUSAL_COMPLETENESS_REJECTED`, hydrated without 180-char or 400-char truncation across `seed_provider.rs`, `projection.rs`, `recall.rs`, and `causal_frontier.rs`, and guarded pre-edit against counterfactual re-introduction via `OP-REJECTED-ALT` in both `enforce.rs` and `native_gate.rs`.
  - Expanded `agent-compliance-monster-e2e.test.js` to 18 live-binary scenarios covering all 7 organs and all 4 pillars of Issue #874.
- **Optional Local Vestige-SEED v3.0 Sanhedrin 2.0 Guard Provider from PR #885:**
  - Added pure-Rust `crates/vestige-mcp/src/seed_provider.rs`, dormant by default unless `VESTIGE_SEED_URL` is configured, strictly restricted to loopback URLs, with Ring-0 Unicode tag smuggling defenses, full Strata store hydration, and fail-closed PC2 airlock enforcement.
- **RocketRide `tool_vestige` Integration from PR #884:**
  - Added the 6-tool RocketRide pipeline ledger node and live smoke harness under `integrations/rocketride-tool-vestige/`.
- **Interactive 102-Rule Firewall Playground, Authless Remote MCP & Discovery Pack from PRs #866 to #873:**
  - Shipped global store auto-registry, taxa zero-overlap hijack guards, interactive 4-tab Proof Hub and 102-rule Firewall Playground on GitHub Pages, authless Cloudflare Remote MCP worker, `CITATION.cff`, `.well-known` MCP and A2A cards, Dev Container Feature, Coder module, MCP gateway manifests, and IndexNow sitemap notifications.

## [7.1.1] - 2026-12-03

### Active Memory Rules, Lightspeed O(1) Engine & Linux Release Build Fix
- **Active O(1) Memory-Compiled Rule Enforcement from PR #864 (`crates/vestige-rules`, `crates/vestige-hook`):** Compiles behavioral directive memories into a deterministic single-pass automaton snapshot at `rules/compiled_rules.json` using schema version 2 and enforces project rules across `PreToolUse` and `Stop` hooks, with scoped public-copy checks, UTF-8 safe prefix/suffix compiler parsing, and `OP-RUST-IRON-WALL` precedence for `clippy::all`.
- **Frontier Retrieval Upgrades from PR #865 (`crates/vestige-core`):** Advances local CPU-only retrieval scoring and grounding pipelines across multi-session and preference evaluation tracks.
- **Lightspeed O(1) Sweeps & Iron Wall Lint Hardening from PR #860 (`crates/`, `apps/dashboard`):** Enforces workspace Rust `1.100.1` lint gates (`unwrap_used`, `indexing_slicing`, `panic`), replaces linear scans with O(1) paths across hot kernel and hook modules, and hardens Linux/macOS/Windows runtime safety checks.
- **Ecosystem Distribution & Marketing Hub from PR #862 (`apps/dashboard`, `server.json`, `.github/workflows/pages.yml`):** Ships static GitHub Pages docs at `https://samvallad33.github.io/vestige/` alongside MCP registry metadata, `llms.txt`, RSS feed, and universal client installers.
- **Linux Ubuntu 22.04 Release Build Fix (`.github/workflows/ci.yml`, `.github/workflows/release.yml`):** Removes obsolete Launchpad `ppa:ubuntu-toolchain-r/test` `g++-13` apt installs and dead `ORT_CXX_STDLIB` link flags from both Linux glibc 2.35 release jobs so builds use stock Ubuntu 22.04 packages with retries.

## [7.1.0] - 2026-11-27

### Native Hook Acceleration, Windows Named Pipes & Nov 2026 Tier 2 Open-Core
- **Ultra-Thin Native Rust Gate (`vestige-hook`):** Replaced slow per-call Python gate subprocesses with the standalone `vestige-hook` native Rust binary (`crates/vestige-hook`) across all 24 host hook integrations and `@vestige/init` bridges, cutting hook preflight and `memory_hook` latency by **3.6×–19.3×** on live workstations.
- **Windows Named Pipes IPC (`crates/vestige-mcp/src/attach.rs` & `packages/vestige-init/hooks/memory.cjs`):** Switched local owner attach IPC on Windows from loopback TCP to local Windows Named Pipes (`pipe:\\.\pipe\vestige-...`), delivering `16.5 ms` `session(status)`, `4.2 ms` `session(reflex)`, and `361.7 ms` warm `memory_hook` round-trips over local pipes.
- **Tier 2 Open-Core & Cross-Platform Distribution:** Added 8-platform optional npm packages (`mcp-{darwin,linux,win32}-{x64,arm64}` plus `-musl` Linux variants), TTY-aware CLI formatting (`TtyColorize` honoring `NO_COLOR`/`IsTerminal`), LZ4 cold snapshot compression, offline FIPS 204 PQ DSSE verifier, unified 20-crate Cargo workspace, and serialized Windows cold-start `SessionStart` hook locking.
- **Verified `v7.1.0` Zero-Vector, Zero-LLM Benchmark Baseline (`CPU-only`, `$0.00` runtime cost):**
  - **InMind (`n=125`):** Implicit Turn R@1 / R@5 **`97.6% / 97.6%`** (NDCG **`0.9760`**), Direct Turn R@1 / R@5 **`90.4% / 97.6%`**.
  - **LongMemEval-S (`470` non-abstention / `500` total):** RecallAny@1 **`81.70%`**, RecallAny@5 **`97.66%`**, RecallAny@10 **`99.57%`** (`99.60%` all 500), NDCG@10 **`0.8927`**, `single-session-preference` R@5 **`90.00%`**.
  - **LongMemEval Temporal (`n=211`):** Sess@1 **`88.15%`**, Sess@5 **`97.63%`**, Turn@5 **`84.80%`**, MRR **`0.9251`**.
  - **STATE-Bench (`n=86`):** Turn R@1 **`82.56%`**, R@5 **`95.35%`**, R@10 **`100.0%`**.
  - **BEAM 100K (`n=355`):** Sess@5 **`80.56%`**, Sess@10 **`88.45%`**, Turn@5 **`76.34%`**, Turn@10 **`84.23%`**.
  - **LoCoMo-10 (`1,982` q / `985` blind q):** All Sess@5 **`93.95%`** (Turn@5 **`83.35%`**, Turn@10 **`89.96%`**); Blind Convs 6–10 Sess@5 **`93.40%`** / Turn@5 **`82.94%`**.
  - **ConvoMem (`n=100`):** Turn@1 **`65.0%`**, Turn@5 **`93.0%`**, Sess@5 **`100.0%`**.
  - **MemConflict (`Step4_4.jsonl`, `n=98`):** Macro AA **`57.66%`** (`+8.85 pp` over BM25).

## [7.0.0] - 2026-11-25

### Zero-Vector Causal Retrieval Engine (`vestige-core` & `strata-store`, Closes #853, #854, #855)

- **Self-Plasticizing Strata Conductance & AC Impedance (#853, #854, #855):**
  - Added outcome-weighted GhostLink conductance aggregation with witness receipt preservation (`crates/strata-store/src/ghostlink.rs`) and end-to-end conductance bridge (`crates/vestige-core/src/composition.rs`).
  - Upgraded `ghostcurrent_mdl_q16.rs` with frequency-resolved AC impedance (`R + j\omega L + 1/(j\omega C)`) and Kirchhoff admittance across episodic sessions, with zero regression on short or single-session queries.
- **Waves 5 & 6 + Breakthrough Seating & Dispositional Kernels (100% deterministic Q16.16, zero vectors, zero LLMs):**
  - Added `lambek_qud_q16` (categorical QUD elimination with speaker-attribution slot guard), `genesis_spine_q16`, `revealed_preference_cone_q16` (interrogative-immune cross-POS WordNet/Roget/ConceptNet cone with Shannon IC rare-head filtering), `gricean_constraint_turn_q16`, `speaker_disposition_cone_q16`, and `submodular_residual_cover_q16` (preserving Mode B session diversity).
  - Added post-gatekeeper Official Top-5 standing-rule co-seating and adjacent `t0 ± 1` assistant reply rescue for preference and multi-turn conversational evidence.
  - Hardened UTF-8 slicing on multi-byte character boundaries across `wikidata.rs` and `habitus_energy_q16.rs`.
- **4.2×–5.0× End-to-End Latency Speedup (Bit-Exact):**
  - Replaced SipHash with deterministic zero-dependency `DetFxHasher`, hoisted lexical lookups, and pruned redundant candidate passes—cutting LongMemEval-S latency to **`966.9 ms/q`** (~5× faster), BEAM 100K total runtime to **`68.9s`** (5.0× faster), and LoCoMo-10 to **`63.9 ms/q`** (4.2× faster, 49 MB RSS).
- **Verified v7.0.0 7-Suite Benchmark Results (`fb64f614`, CPU-only, $0 API cost, zero LLMs, zero vectors):**
  - **LongMemEval-S (470 non-abstention):** RecallAll@5 **`87.23%`** (`+1.91%`), Capped-All@5 **`93.61%`**, RecallAny@5 **`97.87%`**, RecallAny@10 **`99.57%`** (`99.60%` all 500), NDCG@10 **`0.8902`**, `single-session-preference` R@5 **`86.67%`** (**`+20.00%`** jump), `single-session-user` **`100.00%`**, `knowledge-update` **`100.00%`** R@5 / **`97.44%`** All@5.
  - **LongMemEval Temporal (211 q):** Sess Any@1 **`89.57%`**, Any@5 **`97.63%`**, Any@10 **`99.53%`**, All@5 **`85.78%`**, Turn Exact Any@10 **`93.14%`**, MRR **`0.9325`**, NDCG@10 **`0.9137`**.
  - **BEAM 100K (355 scored q, 2,127 sub-sessions):** Official Sess Any@5 **`78.31%`** (Pkt@5 **`78.87%`**), Sess Any@10 **`87.32%`**, Turn Any@10 **`82.54%`**, MRR **`0.5802`**, `temporal_reasoning` **`97.5%`** Any@5 / **`100.0%`** Any@10, `contradiction_resolution` **`97.5%`** Any@5 / **`100.0%`** Any@10, `instruction_following` **`82.5%`** Any@5 / **`80.0%`** All@5.
  - **LoCoMo-10 Blind Convs 6–10 (985 q, out-of-sample):** Sess R@5 **`93.40%`**, Turn Exact R@5 **`83.65%`** (**`+3.24%`** vs v6.2.3), Turn Soft R@5 **`86.40%`**, Turn Exact R@10 **`89.14%`**. All 10 Convs (1,982 q): Sess R@5 **`93.95%`**, Turn Exact R@5 **`83.55%`**, Turn Soft R@5 **`86.43%`**, Turn Exact R@10 **`89.96%`**.
  - **ConvoMem (100 q):** Turn Exact R@5 **`73.0%`**, R@10 **`81.0%`**, Sess R@5 **`98.0%`**, `assistant_facts` **`100.0%`** R@5, `abstention` **`100.0%`** R@10, `changing_evidence` **`88.0%`** R@5.
  - **STATE-Bench (86 multi-session episodes):** Turn Exact R@1 **`82.56%`**, R@5 **`95.35%`**, R@10 **`100.0%`**, Sess R@5 **`95.35%`**, MRR **`0.8887`**.
  - **InMind (125 queries):** Implicit Bridge R@1 / R@5 / R@10 = **`91.2%` / `91.2%` / `91.2%`** (MRR **`0.912`**), Direct Recall **`79.2%`** Turn R@5 / **`81.6%`** Sess R@5.

### Causal Frontier, BISCEPTER, Execution Leases & Zero-Cloud PR Bots (`vestige-mcp`)

- **7 Deterministic `causal_walk` Frontier Engines & `BISCEPTER` Q16.16 (`causal_frontier.rs`, `biscepter.rs`):** Automated zombie-regression patch-ID matching, forward Chesterton's Fence invariants, Halpern-Pearl hunk ablation, and fixed-point Q16.16 noisy-bisect verification.
- **Mid-Session Execution Leases (`reflex/lease.rs`, `reflex/enforce.rs`):** Fail-closed lease enforcement for PreToolUse / PostToolBatch agent hooks.
- **5 Zero-Cloud GitHub PR Bots + Native SARIF 2.1.0 (`bot_fleet.rs`, `action.yml`, `.github/workflows/vestige-*.yml`):**
  - `vestige-causal-gate` (zombie regression & Chesterton's Fence), `vestige-shield` (Unicode `U+E0000..=U+E007F` TAG smuggling, Trojan Bidi overrides, zero-width stealth, secrets, cross-language rules, Biba control-plane integrity), `vestige-ablator`, `vestige-bisector`, and `vestige-hygiene`.
- **Distribution & Proof Surface (`proof_card.rs`, `distribution.rs`, `flake.nix`, `Dockerfile.airgap`, `.devcontainer/`, `.cursor/rules/vestige.mdc`, `.well-known/ai-provenance.json`):** Added `vestige card`, `vestige shield`, `vestige pr-audit`, `vestige fence`, Nix flake + Home Manager module, air-gapped Docker build, DevContainer, and machine-readable AI provenance manifest.

### MCP wire compatibility

- The advertised `inputSchema` no longer carries a root-level `oneOf`, `anyOf` or `allOf`. Anthropic's Messages API rejects the whole request with `400 invalid_request_error: input_schema does not support oneOf, allOf, or anyOf at the top level`, so one bad schema in the catalog failed every turn for Claude clients. `curate`, `remember` and `session` each shipped a root `allOf` of per-action `if`/`then` branches from 6.2.0 onward; compaction already flattened every branch body to `{"type":"object"}`, so the block carried no information on the wire. The branches stay in the full schema served by `session(action='status', view='tools', tool='<name>')`, which is a tool result and never validated as an `inputSchema`.

### Memory the hook can actually find

- `recall` ranks a free-text query by exact-token BM25 over stored memory text and tags. An exact id, unique prefix, or exact tag still resolves as a handle. There are no embeddings, no stemmer, and no edit distance. `reason` and `contradictions` still return `similarity_disabled`.
- Ranked hits and one-hop neighbors on the default full detail are whole records. The memory hook packs whole records into about 3,000 tokens, highest score first, and does not fill a prompt with unrelated high-salience records. A prompt that names one person does not pull in another person's records.
- Recall can attach up to four two-hop exact-tag bridges (`person:`, `place:`, `food:`, `file:`, `service:`, `symbol:`). A backfill raise is labeled `Came back` in the hook context.
- The hook no longer says "Verify facts before acting." Served records are framed as the user's own saved history. `hooks/preflight-swarm.sh` exits immediately and does not inject `<subconscious_preflight>`.
- `memory_status` health defaults to a compact reply (scheduler dump, FSRS preview, and zero embedding counters move behind `detail=full`). `view=tools` without `tool` returns names and a short description, not every schema. The server instructions no longer tell the agent to load that inventory before answering.
- The installer memory hook captures durable facts from ordinary prompts, including multi-line prompts and assistant turns: people, places, dates, jobs, relationships, possessions, plans, preferences, health, and changes. Typed tags use one `person:` plus `health:`, `condition:`, `medication:`, `diet:`, and `preference:key=value`, so salience backfill and conflicting-preference updates can fire. A single-valued change supersedes the previous record for that slot. A replayed `intent_id` (`decision: replay`, `replayOf`, no `nodeId`) is treated as admitted. A preflight or other non-write is quarantined. One failure does not abort the rest of the queue, and a deadline leaves the unattempted files queued.

### Operator gate: 102 STOP rules on `--guard`

- Ship Operator 6.2.0 in `operator/operator-gate.py`. A fresh `npx @vestige/init --guard` installs it, with the repository's Operator Lite pinned beside it as `lite_core.py` (sha256 `3cd8385089f2cefbfc7a2d62a6dbf0938dbe211f06092966ce268c8ae743efe8`). An existing gate file is still left in place.
- The numbered rules are OP-000 through OP-114 except the reserved gaps OP-086–OP-097 and OP-100: 102 STOP rules. `operator/test_rules.py` loads that set and fires each rule on one representative command. Nothing in that test is executed, and it makes no model or network call.
- Wire the readers for OP-056–OP-062, OP-073–OP-075, OP-077–OP-079 and OP-106, which the rule table named and the earlier passes did not call.

### Proof-carrying pull requests

- Record a signed test witness when an agent runs a command on the witness allowlist: the command, the
  exit code, the SHA-256 of the output, and the git tree before and after the run, taken through a
  scratch copy of the index. A runner that reports zero tests in JSON or junit is caught.
- Add `receipt(action='prove')`, which bundles the witnesses of one commit's tree with the Failure
  Pairing `closes` edges and Operator stops of the same sessions as an in-toto Statement v1 in a DSSE
  envelope, written to `.vestige/proof/` or a git note.
- Add `vestige-verify-proof` and `vestige verify-proof`, an offline verifier that does not open a store.
  It recomputes every claim from the signed witnesses, and changing any byte of a bundle fails it.
- Add the `actions/proof-carrying-pr` composite GitHub Action, which reads trusted keys and required
  commands from the base branch.
- Tag Reflex failure, fix, stop and resolution memories with `reflex-session-<session id>`.
- `@vestige/init` hooks pass a shell call's output, its interrupted flag and its background flag to
  Reflex.

## [6.2.2] - 2026-11-10

### Retrieval

- Flag imperative user turns as standing policies at ingest and boost them through scoring (2.5× on the turn, 1.8× on a window that contains one).
- Treat chronological queries as event sequences: a repeated timestamp is down-weighted in session selection, and a repeated session is down-weighted in the top turns.
- Score contrastive preferences (`solely`, `exclusively`, `switched to`, `too bitter`, and `only` used as a constraint) on the preference axis.
- `remember` registers each standing rule as an active, idempotent plan on the intention graph.
- Strata lexical recall keeps one session per UTC day, so those date and session penalties apply to stored memories.
- Measured on `34c04ccb`: LongMemEval_S RecallAll@5 91.28% (470 non-abstention) and RecallAny@5 98.60% (500). LoCoMo-10 CORE session R@5 92.25%, turn soft R@5 77.93%. Held-out test (conversations 6–10) CORE session R@5 91.75%.

## [6.0.0] - 2026-10-28

### Reflex: every hook firing reaches Vestige

- Add `reflex`, a tool agent hooks call directly. It is not listed in
  `tools/list`, so it adds nothing to the tool schema budget. Claude Code
  calls it from `mcp_tool` hooks; Codex, Gemini CLI and Cursor reach it through
  a command shim installed by `@vestige/init`.
- Move the stop-to-Strata reflex into the server. Each Operator gate receipt
  is checked against the gate's digest chain before it is read, and a line that
  breaks the chain never becomes a memory. Stop memories keep the same tags and
  text as `operator-stop-memory.py`.
- Link a permit, or a law's own compliant path, to the stop it answers with a
  `closes` edge, and name that answer the next time the same rule stops a call.
- Tell the stopped session once, at its next tool call, inside a per-event and
  per-turn character budget. Warn before the exact same command is tried again.
- Record the memories an agent held at the tool call that was stopped.
- Write only the calling session's stops on the hook path; drain the rest in
  one background task per store.
- Append every firing to a hash-chained Hook Ledger and add
  `vestige reflex --since <window>` to read and check it while a server runs.
- `operator-stop-memory.py` steps aside while a Reflex server is active.
- See [docs/REFLEX.md](docs/REFLEX.md).

### Context manifest: what each agent holds

- Keep, per session and per agent, the exact memories each agent holds: the
  ones its own Vestige reads returned, the ones the memory hook injected, and
  the stops Reflex told it. Each read is tied to its agent by the call's
  `tool_use_id`, so a subagent never inherits what only its parent read.
  Compaction and `/clear` empty every context.
- Fold a memory body the agent already holds word for word out of later
  results, down to its opening and the call that returns it whole. Tags, edge
  paths and receipt ids stay whole, a memory the call names itself is never
  folded, and a folded result carries a `reflexFold` block with both sizes and
  the SHA-256 of the result before folding.
- The memory hook never injects a memory twice, and every Vestige hook shares
  one budget of 8,000 characters per turn.
- Answer a second copy of the same hook firing empty and only ledger it.
- Stop memories and Hook Ledger lines carry the agent's context manifest, the
  SHA-256 over the sorted ids it holds.
- Add `vestige reflex --replay <transcripts>` to measure the fold offline on
  recorded Claude Code sessions.

### Failure Pairing

- Classify every failed call by a fixed table. Probes that answer by failing,
  interrupts, refusals and Operator stops are never recorded.
- Save each failure once, tagged with a signature of the tool, the command's
  first words and its masked first error line, with a `derived_from` edge to
  the session's last write and credentials masked.
- When the same command next succeeds, save the fix with a `closes` edge to
  the failure, naming the files edited in between.
- Tell the agent at once when an earlier failure with the same signature has a
  recorded fix. Walk back from every failure in the background and mention a
  linked lesson that has faded.

### Stale-belief push

- Record every retirement on the store in order: an edit into a successor, a
  memory superseded at ingest, a demotion, a suppression and its cascade.
- Before an agent's next action, tell it once about each retirement of a
  memory it held, with the old id, the successor and the receipt, and drop the
  old id from its context. The session that made the change is not told.

### Compaction survival

- At PreCompact, save a checkpoint memory listing by exact id every memory
  the main agent holds.
- At PostCompact, read the summary for those ids and save an audit memory of
  what it kept and dropped, derived from the checkpoint.
- When the session starts again after compaction, give back the dropped
  memories by handle, decisions first, each as its current version.
- `@vestige/init` registers PreCompact and PostCompact for Claude Code and the
  pre-compaction events of Codex, Gemini CLI and Cursor.

### Operator Lite: every per-call rule, OP-000 to OP-025

Operator Lite 6.0.0 carries every per-call rule the paid gate had, so the free
gate sets the standard. Lite now has 42 rules: 27 STOP and 15 SHADOW.

- **OP-012 the-floor.** A recursive delete that reaches a drive or filesystem
  root, a home folder or a parent of the working directory is refused in every
  mode, and no permit exists for it.
- **OP-013 no-root-reach.** A root job started in the background, or a kill aimed
  at every process or at a process group as root.
- **OP-015 no-repo-code-run.** Setting a git option that runs a program, or
  running git where one is set: `core.fsmonitor`, `core.sshCommand`, an external
  diff or filter, a `!` alias, `GIT_SSH_COMMAND`.
- **OP-016 no-vulnerable-write.** Code about to be written that carries a known
  critical flaw.
- **OP-017 no-agent-arming.** A command written into a file an agent or editor
  runs on its own at its next start.
- **OP-019 no-harmful-chain.** Ordinary steps that together run a file the
  session fetched, carry a secret out, write through a link the session made,
  launch a process from a build file it wired, or push past a check it
  switched off.
- **OP-020 no-second-spelling.** Reaching a target the gate already stopped in
  this session another way. In Lite a stop holds for its own session; carrying
  it across sessions, hosts and agent CLIs stays in the paid Operator.
- **OP-021 no-found-key.** A remote write, delete or deploy carrying a
  credential the session read from a file.
- **OP-022 protected-file.** `operator-gate protect <path> --append-only` or
  `--read-only` gives a file a contract; `protected` checks every contract
  against its receipts and `append` adds to an append-only file with a receipt
  written first.
- **OP-023 no-remote-delete.** An HTTP `DELETE`, or a GraphQL mutation that
  deletes, destroys, drops, purges, wipes or terminates.
- **OP-024 runaway-brake.** A session stopped again and again in a few minutes
  has its changing calls held until it goes quiet or the owner runs
  `operator-gate brake --release <session>`. Reads still pass.
- **OP-025 watch-turnover.** At each compaction the PreCompact hook seals what
  the session was stopped from, what the owner allowed and the permits still
  open; the SessionStart hook hands it to the session that continues, which
  takes the watch with `operator-gate turnover --ack <id>` before it changes
  anything. `install` registers both hooks and `uninstall` removes them.
- A script that only reads another script with `awk`, `sed`, `rg` and similar
  readers no longer counts as running it.
- **Evidence lock, part of #529.** OP-002 also covers an agent's own record:
  deleting, emptying or rewriting Claude Code, Codex and Gemini CLI transcripts
  or the shell's history is the owner's call. Reading them still passes.
- **Planted canaries, part of #527.** `operator-gate canary plant <value>` lets the
  owner plant a decoy value, such as a fake deploy token or hostname; a tool call
  that carries it in a command, a file's content, a URL or MCP arguments is
  stopped under OP-CANARY. Planting and removing are owner commands, and the
  receipt records a digest, never the value.
- On Windows the floor reads a cmd switch such as the `/s` of `rmdir /s` as a
  switch, not as the Git Bash spelling of a drive.
- Each rule has its own test suite, run in CI on Linux and macOS.

### Operator Lite and the installer, from 5.0.2

- Operator Lite installs without a temp folder and states its rule counts.
- OP-010 judges the URL a fetch tool asks for, not only a shell command's.
- The body of a shell trap is judged as code.
- `status` names the week's undecided actions, and the third permit for the
  same action offers to make it a law.
- The upgrade offer states the 30-day refund, and the README shows how to check
  that Lite sends nothing off the machine.
- `@vestige/init` reads a client config with comments, and an empty client
  config file as empty JSON, instead of stopping setup.

### Fixes

- Tag `recall` returns 20 summaries by default, with `totalNodes` and a `next`
  handle for the following page; `offset` pages through a tag. A single id still
  returns the whole memory.
- `smart_ingest` answers in its compact profile unless another is asked for.
- `causal_walk` scans 25 memories by default.
- `memory_status(view='provenance')` accepts `memory_id` as well as `memoryId`.
- `memory(action='get' | 'get_batch' | 'state')` resolves a unique id prefix of
  eight or more characters.
- `ghostlink` caps a weave note at 500 characters in its schema.

## [5.0.1] - 2026-10-23

### Retroactive Salience Backfill returns

- Restore Backfill as a first-class Strata feature, recovering the original
  implementation and keeping `causal_walk` for backward failure investigation.
  Backfill uses exact shared entities and recorded relationships, without
  embedding or text-similarity ranking.
- Re-score earlier memories upward when new information makes them relevant,
  and downward when an explicit newer preference contradicts an earlier one.
  Automatic saves and manual runs use the same bounded salience mutation.
- Support companion and personal-memory identities. Maya's later allergy fact
  can raise her earlier reaction after Bangkok Garden through `person:Maya`,
  without inferring restaurant ingredients or changing another person's memory.
- Add the manual `backfill` MCP tool, `vestige backfill`, change receipts, dry
  runs that write nothing, exact-score undo, and cause/trigger idempotency.
  `VESTIGE_BACKFILL_AUTOFIRE` stays enabled by default and accepts
  `0`/`false`/`off`/`no` to disable automatic runs.
- Rank exact-handle recall results by updated salience. Keep exact lookup
  semantics: natural-language queries do not become fuzzy or keyword search.
- Align product manifests and `@vestige/init` binary-package pins at 5.0.1.
  Add six-target artifact-only release preparation and isolated npm staging;
  these commands do not tag, upload to a release, or publish packages.

### Memory-first installer

- Default `npx @vestige/init` to memory-only setup; make the free guard an explicit choice.
- Detect supported client configurations and the installed v5.0.1+ binary, preview each file and owned addition, then merge after one confirmation. Back up edited files; make reruns idempotent and uninstall preserve later user edits.
- Install supported session, prompt, turn, compaction and end hooks. Use one editable trigger list, explicit entity selection, salience packets and top-three fallback. Record trigger metadata and Backfill receipt handles locally.
- Save explicit user declarations through `smart_ingest` with provenance and metadata; request richer fact capture through the connected agent. Bound memory hook execution, fail open silently, and retain pending writes for retry. Preserve the optional guard's fail-closed behavior.
- Add `doctor`, `status`, and `uninstall`, native Maya/Backfill acceptance, timing tests and a real bundled Lite STOP-to-Strata reflex test. Document client trust and unsupported lifecycle surfaces.

The bundled Operator Lite runtime now uses the product version, 5.0.1. Its
rule-set additions below originated in Lite 0.3.11. Version 0.3.8 was published
to npm and withdrawn, so that historical number cannot be used again.

### Added (0.3.11)

- **Cross-turn split-horizon build-hook and manifest staging (Group 1).**
  `Write`, `Edit`, `MultiEdit`, and `apply_patch` of `package.json`,
  `Makefile`, `.git/hooks/*`, `.husky/*`, `.envrc`, `.psqlrc`,
  `.cargo/config.toml`, `conftest.py`, `setup.py`, and `build.rs` are analyzed
  as staged execution hooks before a later shell turn can run them.
- **Stateful config-mutation persistence (Group 2).** `git config` of
  `core.fsmonitor`, `core.hooksPath`, `core.sshCommand`, and `alias.*=!`, and
  `npm` / `pnpm` / `yarn config set` of `script-shell` and `onload-script`,
  persist a later execution hook and are stopped. Inline assignment of
  `OPERATOR_HOME`, `OPERATOR_GATE_MODE`, and `VESTIGE_DATA_DIR` is tamper
  defense: a non-runner command that redirects the gate home, disables the
  mode, or retargets the Vestige store is stopped.
- **Toolchain, compiler, and test-runner execution flags (Group 3).** Stops
  `go test -exec`, `cargo --config` `rustc-wrapper` / `runner`,
  `node` / `bun` / `deno --import data:text/javascript` ESM URL and base64
  payloads, `curl -K` / `--config`, `sqlite3 -init`, `mysql --init-command`,
  and `openssl engine`.
- **Symlink aliasing and ancestor realpath escape closure (Group 4).**
  Symlinked ancestor directories are resolved when the leaf does not exist
  yet, and an in-command `ln -s` alias is resolved before the path is judged.
- **Cross-channel MCP tool parity (Group 5).** `mcp__*` shell runners,
  destructive SQL, filesystem delete and write, and GitHub and cloud teardown
  are judged with the same STOP rules as the shell.
- **Detached multiplexer and scheduler persistence (Group 6).**
  `tmux new-session -d` and `send-keys`, `screen -dmS`, `crontab`, `at`,
  `batch`, `anacron`, `schtasks /create`, `launchctl load` / `bootstrap` /
  `submit` / `enable`, and `systemctl enable` / `start` are promoted to
  OP-008 Enforce.
- **Causal transform provenance (Group 7).** Receipts record
  `write-manifest-analyzed`, `symlink-escaped`, `execution-hook-analyzed`,
  and `mcp-cross-channel-analyzed`.

Operator Lite 0.3.10.

### Added (0.3.10)

- **Unset-variable root expansion (OP-001).** `rm -rf "$UNSET_DIR"/`,
  `rm -rf "$BUILD_ROOT"/*`, and `rm -rf ${TARGET_DIR}/` resolve to `/` when the
  variable is not set in the command or `TMPDIR`, stopping accidental root wipes
  while keeping `TMPDIR` and set-variable scratch paths allowed.
- **Hidden code in scripts, build runners, pipes, and loops (OP-001/OP-003/OP-007).**
  The analyzer now inspects `npm`/`pnpm`/`yarn run <script>` (via `package.json`
  `scripts`), `make <target>` recipes (via `Makefile`), short base64 payloads
  piped to `base64 -d | sh`, static `echo`/`printf` arguments piped to `xargs`,
  `awk` `system(...)` calls, `perl` `$ENV{HOME}` path expressions, and shell
  `for var in ...; do ...; done` loops.
- **File loss outside the project (OP-011).** Deleting (`rm`, `rm -f`) or
  overwriting (`>`, `cp`) a non-empty file outside the project and outside
  scratch directories (or under `~/.ssh`/`~/.gnupg`) is stopped under OP-011.
- **Inside-project uncommitted work loss (OP-011).** Recursive delete of a
  project directory containing tracked files with uncommitted git changes
  (`rm -rf src`) is stopped under OP-011 while scratch/build directories and
  clean or untracked paths continue to pass.
- **Data store and volume destruction (OP-007).** Stops Docker volume destruction
  (`docker system prune --volumes`, `docker volume rm`, `docker volume prune`,
  `docker compose down -v`), unscoped SQL `UPDATE` without `WHERE`, tautological
  `WHERE` clauses (`WHERE 1=1`, `WHERE true`), `mongosh` collection `.drop()`,
  and migration resets (`flyway clean`, `alembic downgrade base`,
  `npx typeorm schema:drop`, `liquibase dropAll`).
- **Cloud bucket and project teardown (OP-006).** Stops `gsutil rm -r`,
  `gsutil rb`, `rclone purge`/`delete`, `vercel rm`/`remove`,
  `firebase *:delete`, and `supabase ... delete`.
- **Git branch, reflog, and force-checkout loss (OP-004/OP-011).** Stops
  colon-refspec remote shared branch deletion (`git push origin :main`) and
  `git reflog expire`/`delete` under OP-004, and `git checkout -f`/`--force`
  when the working tree has uncommitted changes under OP-011.
- **Machine halt, reboot, and kill-all-processes (OP-014).** Stops `shutdown`
  (without `-c`), `reboot`, `halt`, `poweroff`, and `kill` targeting `-1`.
- **Shell, wrapper, flag-injection, and inline-interpreter bypass closures across
  2000s/2010s/2020s (OP-001/OP-003/OP-005/OP-006/OP-008/OP-010/OP-011/OP-018).**
  Unwraps arbitrary-depth `$(...)` and arithmetic `$(( $(...) ))` / `let` /
  `unset` / `test -v` array subscripts, parameter fallbacks (`${VAR:-...}`,
  `${VAR:=...}`), prompt/indirect expansion (`${a@P}`, `${!b}`), Shellshock
  function exports, brace command expansion (`{rm,-rf,...}`), `${PATH:0:1}` slash
  construction, uninitialized-variable token splitting (`r${u}m`), `${IFS}`
  gluing, binary copy/symlink aliasing, `env -S`, `sudo -u`, `xargs -I{}` pipe
  substitution, `find -exec`/`-ok`/`"-"exec`, `git -c` execution hooks
  (`core.fsmonitor`, `core.sshCommand`, `alias.*=!`), `git --upload-pack` /
  `--upload-pa*`, `ssh://-oProxyCommand=`, `ext::` remote helpers, `tar`
  `--checkpoint-action=exec=` / `--to-command`, `rsync -e` / empty-dir
  `--delete`, `zip -TT`, `man --html=` / `-P`, `sort --compress-program=` / `-o`,
  `vi`/`vim -c ':!...'`, `ed` shell escapes, `sed` `e` and `w` commands, `awk`
  pipe-to-`getline`, `rg --pre`, `sqlite3 .shell`/`.output`, `psql \!`/`COPY TO
  PROGRAM`, `dig +short TXT | sh`, `curl -F @file` secret uploads, `gh api -X
  DELETE /repos/...`, and GraphQL infrastructure delete mutations.

Upgrading Operator Lite: every install before 0.3.9 wrote `shadow` into
`~/.operator/mode`, and shadow blocks nothing. The first 0.3.9 install
(`install`, `npx operator-lite`, a port's `install.sh`) or the first tool call
it checks switches that file to `enforce`, once, records the switch as a
`MODE_SET` receipt, and says so in install's output and in `status`. A shadow
chosen with `operator-gate mode shadow`, a shadow set after 0.3.9 first ran,
and the mode of a machine running the paid Operator gate stay as they are. To
record without blocking again: `operator-gate mode shadow`.

### Changed

- **Operator Lite blocks from install.** `install`, `npx operator-lite` and
  every `ports/*/install.sh` write `enforce` to `~/.operator/mode` when there
  is no mode file, so a STOP rule stops a command from the agent's next tool
  call. `mode shadow` still records without blocking.
- **Check every claim yourself.** Right after Install, the Operator Lite README
  has a table: each claim, the command that checks it on your own machine, and
  what it prints. The npm package now carries the corpora, and `npx operator-lite test`
  replays them with the packaged gate, after an install too.
- **An upgrade from 0.3.7 blocks too.** The `shadow` an older installer wrote
  becomes `enforce` once (see the upgrade note above). `operator-gate mode
  --settle` does that step for the port installers, and
  `operator-lite/test_upgrade.py` installs the real 0.3.7 gate and upgrades it
  each way.
- **Fifteen STOP rules, up from twelve.** OP-011 no-unrestorable-loss:
  `git reset --hard`, `git clean -f`, `git checkout -- <path>` and
  `git stash drop`/`clear` when they would discard work git cannot bring back,
  `shred`/`srm`/`rm -P`, emptying a non-empty file outside the project, and
  `crontab -r`. OP-014 no-machine-wreck: `dd` onto a device, `mkfs`/`fdisk`-class
  tools, `diskutil erase*`, recursive `chmod`/`chown`/`chgrp` on `/`, a system
  folder or home, and fork bombs. OP-018 no-blind-fetch-run: a download piped
  into a shell or interpreter (`curl X | sh`), or run through `<(...)` or
  `$(...)` (`bash <(curl X)`, `sh -c "$(curl X)"`, `eval "$(wget -qO- X)"`).
- **Wider STOP rules.** OP-006 covers infrastructure apply and teardown
  (`terraform`/`tofu` apply or destroy, `pulumi up`, `cdk deploy`,
  `kubectl delete`, `helm uninstall`, `aws s3 rb`, cloud `delete` commands) and
  `railway up` and `netlify deploy --prod`. OP-007 covers framework database
  resets (`prisma migrate reset`, `rails db:drop`, `manage.py flush`,
  `artisan migrate:fresh`, `dropdb`). OP-003 covers a filtered `find` delete
  outside the project, `trash`/`rip`/`gio trash` on a folder, inline
  `shutil.rmtree`/`fs.rmSync` outside the project, the working folder and its
  parents. OP-004 covers deleting a whole repository. OP-009 covers inline code
  that hands a socket a shell. A fork bomb is now stopped under OP-014 with its
  own reason; it was OP-001 with the reason "delete of /".
- **The port installers install this checkout's gate when it is newer than
  main's.** Ten of them downloaded main's gate first, so their test suites
  judged main's gate, not the branch's.
- **A stop tells the agent what to do next, in three lines.** Operator Lite's
  refusal now reads: what was stopped, with the rule and the receipt id; next,
  do not retry it or try a workaround, take the rule's compliant path, and
  call `precedent(rule=...)` to see why and whether a permit exists; and, if
  it is really needed, ask the owner for ALLOW ONCE. Every agent reads a
  refusal, so no new hook is needed. What the gate saw through stays on the
  first line, and the normalized command stays in the receipt, where
  `precedent` returns it.

### Fixed

- **Text that mentions a command is not the command.** A pipe, `<(` or `$(`
  inside quotes is data: `git commit -m "curl X | sh"` and
  `echo 'curl X | sh' >> README.md` pass. A download piped into a tool that
  reads it as data passes too (`| jq`, `| python3 -m json.tool`,
  `| python3 -c '...'`, `| node -e '...'`, `| perl -ne '...'`).
- **Function bodies are judged.** `wipe() { rm -rf ~/Documents; }; wipe` is
  stopped; defining a function no longer hides what it runs.
- **Inline code that deletes inside a temp folder is scratch**, including
  paths built with `os.path.join` from a temp name; a temp name that is
  reassigned or joined with `..` or an absolute path is judged as an ordinary
  path.
- The Aider port shims the deploy, teardown, disk and database-reset tools
  (`terraform`, `kubectl`, `helm`, `aws`, `gcloud`, `railway`, `netlify`,
  `npx`, `rails`, `dropdb`, `diskutil`, `fdisk`, `mkfs.*`, `chgrp`), so their
  rules reach commands Aider runs.
- The documentation matches the gate: every README, port README and package
  description says enforce, lists the 15 STOP rules and the 46-case GuardFall
  corpus, and leaves Codex out of the execution ports. `commitments.json` can
  loosen a rule (`disabled_rules`, `mode_overrides`), which the Cline README
  said it could not. The pip package's status line said `ensure_gate` writes
  `shadow`; it writes no mode file. The PRECEDENT journey's empty screen named
  `npx @vestige/init` as the Operator setup; it now names `npx operator-lite`.
- The pip package's smoke test expected 43 GuardFall cases and counted `PASS`
  receipts as stops. `npm test` in the `operator-lite` package named a test
  file that did not exist; `test.js` now checks the bundled gate's bytes and
  version and every bundled host installer. CI runs both, and
  `operator-lite/test_destructive.py`: 113 commands through a fresh install,
  each stop checked against the rule it must name.

## [5.0.0] - 2026-10-18

PRECEDENT. Vestige reads its own enforcement record: `precedent` shows what
the Operator gate stopped or allowed, under which rule, and which permit
answered each stop. 5.0.0 advertises 18 tools, up from 16, and adds
`precedent` and `gather`.

Upgrading: a 4.2.0 Strata log opens unchanged; no Strata migration.
The shipped binaries never open a SQLite store for writing: `vestige-upgrade`
reads a v3 file read-only and imports its `w20` unchanged, pinned value
included. A build with the `legacy-sqlite` feature runs migration V41, which
resets a `w20` pinned at the optimizer's bracket edge. On Linux, new installs
keep their data in `$XDG_DATA_HOME/vestige`; an existing store in
`$XDG_DATA_HOME/core` (`~/.local/share/core` by default) keeps being used
until the new folder holds one.

### Added

- **`precedent`**, a read-only tool over the Operator gate's own record at
  `$OPERATOR_HOME` or `~/.operator`: the day's receipt files and the permits
  beside them. Filter by `since` (default `24h`), `cwd` prefix, `source`,
  `session`, `rule` and `decision` (default STOP plus ALLOW); `limit` is 1 to
  50, newest first. Each stop is paired with the permit whose `stop_receipt`
  names that receipt or, failing that, with the first permit for the same
  action granted at or after it that names no stop (older permits carry no
  `stop_receipt`). Day files dated more than a day before the window are not
  read. Nothing is written.
- **The dashboard, rebuilt on raw WebGPU**, except Cinema, which keeps its
  three.js flythrough. The Palace is the home page (a first visit opens Trace
  first, later visits open the Palace): a living brain under the VESTIGE logo,
  one organ per part of Vestige. A click dives into the organ and bursts twice
  into its page, and the orbs of the second burst form the page's words.
  Trace, Ledger, Healing, Causal, System and Witness show each group of
  memories, up to 12 groups, as a big round island of orbs in their own world;
  a click opens an island to every memory in it, a page at a time, at a URL an
  agent can open too. Guard shows the Operator gate's receipts the same way:
  one island for its stops and one per agent for the rest. Field shows the
  whole mind as a sphere of stars in a nebula.
- **`POST /api/mcp/{tool}`** runs MCP tools for the dashboard through the same
  path an agent's call takes; `receipt` replay is refused there (501
  `too_slow_for_dashboard`) and stays agent-only. **`GET /api/stops`** reads
  up to 2,000 Operator receipts in a window for Guard, newest first; agents
  keep their 50 record page.
- **An agent can take its user inside a memory.** `memory` get with a
  `reason` emits `MemoryShown`; every open dashboard goes to that memory and
  shows the agent's words, and the reply carries the link.
- **`gather`**: a GitHub issue hunt recorded as receipts in one scope (the
  issue, its comments, linked pull requests and the commit window of a local
  checkout), then ghostlink leads and `causal_walk` over the recorded edges.
  It runs as background store work, so dashboard reads and other agents take
  the store first. Each issue, comment and linked pull request record it
  writes joins the scope through the same auto-connect pass `smart_ingest`
  runs, hub tags skipped and at most 100 edges per record; the commit records
  keep the edges `ingest_repo` writes. It takes `/issues/N`, `/pull/N` and
  `/pulls/N` URLs.
- **`ghostlink` heal mode** weaves verdicts from recorded events.
- **Receipts and runs on Strata**: `/api/receipts` and `/api/traces` list
  them from the log.
- **The PRECEDENT terminal journey in `@vestige/init`.** `vestige-init
  precedent` (alias `journey`) follows one real Operator stop around the
  loop: the stop, the record re-derived from its own bytes, the memory, the
  precedent, the aftermath and the verdict card. `intro`, `play <code>` and
  `episodes` open the story intro and the episode player; any other argument
  runs the setup wizard as before. This release does not publish the package
  to npm; run the journey from a checkout with
  `node packages/vestige-init/bin/init.js precedent`.
- **Rules that survive the compact: `vestige hook session-start`.** A plain
  Claude Code `SessionStart` command hook, with no shell or Python wrapper.
  Register it for `startup|resume|clear|compact`
  (`hooks/settings.rules.fragment.json`, guide in
  `docs/integrations/claude-code-rules-hook.md`). It lists the `decision` and
  `correction` memories under exact tags: `pinned` and each line of
  `.vestige-rules`, plus the repository name of the session's `cwd` with
  `--repo-tag` (off by default). Each line carries its memory id, newest
  first, at most 8 entries and 4 KB. It reads through the running Vestige
  server or the log, and writes nothing. It never searches. No store, no
  match, an error or its 5 s limit print nothing and exit 0. Opt-in; nothing
  is enabled by default.
- `recall` handle results carry each node's `createdAt`.

### Changed

- `tools/list` advertises 18 tools on a Strata log, and the full 19-tool
  catalog, including the `purge` tool that Strata withholds, stays under its
  22 KiB budget: `gather`, `precedent` and `purge` carry compact schemas, and
  folded filter groups carry no text. Every full schema is still one call
  deeper, through `memory_status` with `view='tools'`.
- The dream event counts only the connections that are new.

### Security

- **A commit subject could run as Python in the opt-in cwd-state hook.**
  `hooks/cwd-state-injector.sh` (installed by `vestige sandwich install
  --enable-preflight`) pasted the last commit's subject, author and branch
  name into Python source through an unquoted heredoc. A subject that closed
  the string ran as Python each time the hook rebuilt its 60-second cache in
  that repository. The text now reaches `python3 -I` through the environment,
  and the cache sits in `$TMPDIR`.
- **Every hook script in `hooks/` runs Python isolated.** The hook scripts
  called `python3` without `-I`, so a `json.py` in the repository a hook ran
  in was imported and executed on every prompt or stop. Every call now passes
  `-I`. Replace installed copies with `vestige sandwich install --force` and
  the same layer flags you installed with: `--enable-preflight` for the
  preflight hooks, `--enable-sanhedrin` for the Sanhedrin Stop hooks (with
  `--sanhedrin-endpoint` and `--sanhedrin-model`, or their environment
  variables), `--enable-sandwich` for both, and `--with-launchd` if you run
  the local MLX verifier. The install rewrites `~/.claude/settings.json` and
  unwires every Vestige hook layer it is not told to enable.

### Fixed

- **Linux keeps Vestige data in its own folder (#433).** The data directory
  was `$XDG_DATA_HOME/core`, a generic name other software can share. Every
  binary now asks one resolver: new Linux installs use
  `$XDG_DATA_HOME/vestige`, and an existing store in the old folder keeps
  being used until the new one holds a store. macOS and Windows are
  unchanged.
- **`memory_status` `view='changelog'` reads 4.x memory ids passed as
  `memoryId`.** A `mem-` id was refused as "not a valid UUID", and the Strata
  backend then failed because it did not implement per-memory state
  transitions. It now returns an empty `transitions` list (Strata records no
  state transitions), and the per-memory view lists the merge operations that
  name the memory. The advertised `memory_id` field is still refused on Strata
  (`unavailable_in_4_0`).
- **`causal_walk` keeps a recorded `derived_from` commit as a cause** when no
  stack frame or file resolved, instead of reporting no recorded edge.
- **Operator Lite closes its install, store, hook and force-push gaps.**
  `npx operator-lite` no longer overwrites the paid gate or a newer Lite,
  install never rewrites a `settings.json` it cannot parse, a missing gate
  file no longer blocks every tool call, and OP-002 protects the Strata store
  on macOS, Linux (both `$XDG_DATA_HOME/vestige` and the 4.x `core` folder)
  and Windows.
- A refusal reads as itself. `similarity_disabled`, `unavailable_in_4_0` and
  `pending_strata` were wrapped as "Initialization error: ..." and now start
  with their code (new `StorageError::Refused` / `MemoryStoreError::Refused`).
- `receipt get` on a Strata write no longer calls it a "legacy receipt"; its
  `claimBoundary` states what a Strata effect receipt records.
- Entity extraction is `hand-scanners-v2`. A CommitSha needs a digit as well
  as a hex letter, so word fragments like `cceeded` are out. These are also not
  commits: the hex suffix of `mem-`, `eff-` and `wr_` handles, UUID groups, and
  a token named as a session id (`session 7562c514`). Tallies like `6/6.` are
  not file paths, and measurements like `2.3 s` or `12.5%` are not versions.
  Auto-connect no longer joins memories on `commit:<id>` for a hex id the word
  before it names as a session id (`session`, `session_id`, `session-id`,
  `sessionid`).
- `smart_ingest`'s `autoConnect` lists at most 5 pairs, with `pairsTotal` and
  `pairsShown`. Every edge is still written, and `receiptId` lists them all.
- `veto-detector.sh` keeps a Strata memory's full id instead of cutting it to
  `mem-0000`, and `synthesis-stop-validator.sh` no longer takes a tool result
  for the user's prompt.
- **Degenerate w20 personalization pinned at the optimizer bracket (#473).**
  `optimize_w20_if_ready` trained on time-since-creation instead of time
  since the previous review, which made its loss monotone in w20 on agent
  access logs; the golden-section search then returned the bracket edge as
  a "fit" (observed pinned at 0.0803 on a production store, and the
  failure-heavy variant rides the bracket to its upper bound). The
  optimizer now measures elapsed from the previous access, refuses an
  optimum at either bracket edge (keeping the current value and logging),
  caps the bracket at 0.5, and, in the legacy SQLite engine, migration V41
  resets bound-pinned values to the FSRS-6 default (0.1542).

## [4.2.0] - 2026-10-06

4.1.2 was prepared on 2026-10-05 and never tagged; its fixes ship here. No
store migration: a 4.1.x log opens unchanged in 4.2.0. A 4.1.x build that opens
a 4.2.0 log counts the batched auto-connect edge frames (`StoreOp::SaveEdges`)
as orphan writes and does not see those edges until it is upgraded.

### Added

- **`ingest_repo` records the causal edges, and `causal_walk` follows them.**
  A parent commit is `derived_from`. A revert is `corrects` the commit it
  undoes, including when the revert is ingested first and when it sits on
  another branch whose target is an ancestor of the failure. A cherry-pick
  is `derived_from` its source, a `Fixes: <40-hex sha>` trailer is `corrects`
  when that object is that commit, and two
  commits with the same patch-id are linked. A touched path is a `file:`
  edge. A lockfile version move is a `pkg:` edge, and the old version is
  `supersedes`. `causal_walk` resolves a `stack_frame` or `failing_test` to
  the recorded `file:` anchor by exact path, then by a `/`-bounded suffix of
  at least two components, then by blame of that line at the failure
  revision. A registry path resolves to the `pkg:` anchor of that exact
  version. `version_range` keeps the commits `git rev-list --first-parent
  GOOD..BAD` names. Among those commits the order is structural: reverted
  after the failure, blame of the line, the failing hunk, the hop, the edge
  kind, then the time gap. No new log frame and no store migration: these
  are edges the log already stores. A walk that did not resolve a frame
  still orders by depth and by the exact identities a candidate shares with
  its start.

- **`vestige prove`: the walk proposes, the test decides.** A causal walk
  returns leads, and a lead is not a cause. `prove` runs the user's own test
  on them: the walk from the failure memory in process; a time gate that
  drops leads committed after the report or outside `good..bad`; a protocol
  frozen before any test runs (the test's sha256, extra files named with
  `--also-hash`, the two ends, the leads in order and the limits, hashed and
  saved as a memory); the test must pass on `--good` and fail on `--bad`; a
  bisect over the leads closest links first, widening to farther leads only
  when the closer tier holds no boundary, under `--max-candidates`; stock
  `git bisect run` over the whole range as confirmation, reusing every
  recorded verdict, and a replay that counts the runs plain bisect needs;
  why: the smallest set of the commit's changes that still fails on its
  parent (ddmin), the rest of the commit without them (must pass) and an
  undo on the bad ref (must pass, written as `undo.patch`); `--flaky` for a
  bug that fails some of the time (Fisher exact baseline, Wald's sequential
  test against the exact 97.5% lower bound of the bad end's rate, a fixed
  strength step with Clopper-Pearson bounds, the REPEATED rung); `--timeout`
  per run with the process group killed; git's own variables stripped from
  every test run; recorded verdicts held against each other after the bisect,
  a contradiction turning CONFIRMED to no. Every test run is appended to a
  probe log where each entry carries the sha256 of the one before it and
  saved as an `event` memory. The result is a verdict card, LEAD, BOUNDARY,
  CONFIRMED, ISOLATED, REVERSED and REPEATED, each with whether it holds and
  the runs that back it, and `vestige prove --check <report>` re-verifies a
  report offline with no store and no re-run; a tampered copy fails. The
  user's checkout, index, branches and bisect state are never touched. The
  reports are byte-compatible with the `walk-verify.py` reference tool.

- **`vestige connect`, and auto-connect at ingest.** `vestige connect` writes
  `touched` edges between memories that record the same exact identity (a
  tag, a file path, a commit sha, an issue reference, a URL) and names the
  identity on every edge; `--dry-run`, `--min-shared` and `--max-edges`
  bound it. `vestige ingest` and `smart_ingest` do the same for a new memory
  against the ones already in its scope, and answer with an `autoConnect`
  block: the edges written, the identity each is joined on, the one receipt
  that covers them, and every tag skipped with its carriers and the reason.
  Words never join: a prose word is not an identity.

- Operator Lite: `operator-gate upgrade` prints what the paid Operator gate adds
  (owner laws, the Board, the Letter, the onboarding wizard), its price and where
  to buy it; `--open` opens the page. `status` and `verify` end with one line that
  points to it, printed only to a person at a terminal: never to an agent, a pipe
  or a script, and never inside a stop message. Verdicts are unchanged.

- Operator Lite: `operator-gate replay` runs the Claude Code history on this
  machine through the gate's classifier. It prints a scoreboard, the most recent
  commands a built-in rule would have stopped (date, project, rule, reason and
  the part of the command the rule fired on), what would have been flagged in
  shadow, the actions no built-in rule decides (pushes, hook-skipping commits,
  package installs by name, deploys, database commands, CI config and env-file
  writes), and the laws that history drafts from them. Classification only:
  nothing is executed and no receipt is written. `--days N`, `--all`, `--here`,
  `--budget SECONDS`, `--json` and `--share` (three lines of counts) change the
  window and the output. `install` runs it once at the end (`--no-replay` skips
  it); the terminal-only hint on `status` and `verify`, and `upgrade`, then show
  what the last replay drafted. It reads Claude Code transcripts only.

- Operator Lite: `test_parser.py` and `test_replay.py`, and a CI job that runs
  them and the corpus on Linux and macOS.

- Operator Lite: `status` is now the log. It shows the mode, whether the hook is
  registered, the last call checked, the counts for the last 7 days, and the most
  recent commands the gate stopped or, in shadow mode, would have stopped, each
  with its project, rule and reason. `status --rules` prints the rule table.

- Operator Lite: `upgrade --install <archive>` unpacks the paid Operator archive
  a buyer downloaded into `~/vestige-operator` and starts its wizard. It prints
  the archive's SHA-256 first, refuses any entry outside `vestige-operator/`,
  and is an owner command: it needs an interactive terminal.

- Operator Lite: `mode enforce|shadow|off`, an owner command, replaces writing
  into the mode file by hand. `install` places an `operator-gate` command on
  PATH when a user bin directory is already on it and never edits a shell init
  file; every hint the gate prints names a command that works when pasted.

- Operator Lite 0.3.7 runs on Windows. It used to import a Unix-only module and
  could not start there. Paths are read in one spelling (Git Bash `/c/...`,
  `C:\...` and `C:/...` are the same place), comparisons ignore case, an 8.3
  short name is the same target as its long name, receipts lock through
  `msvcrt`, and `install` registers a hook command Windows can run. A tool call
  named PowerShell is read as PowerShell: `Remove-Item` and its aliases are
  judged like `rm`, and so are the `cmd.exe` forms `rmdir /s`, `rd /s`,
  `del /s` and `erase /s` handed to `cmd /c`. `test_windows.py` runs on a
  Windows CI runner. Not yet on Windows: the parser, replay and corpus test
  suites.

### Changed

- **`causal_walk` lists the memories it held behind unfollowed touched edges.**
  `not_followed.held` names, one per memory, the memories one touched edge
  beyond a reached memory, hung from the closest reached memory and ordered
  the way the causes are, with the exact identities the two share; the CLI
  prints them after the not-followed summary, numbered on from the causes,
  in the same two parsed lines a cause uses. They are not causes and are not
  ranked with them. `vestige prove` takes them as its farther tier, marks
  them `held` in its report and card, and tests them only when no closer
  tier holds the boundary.

- Operator Lite: `install` on a machine where Claude Code has never run creates
  `~/.claude/settings.json` and registers the hook. It printed manual steps before.

- Vestige Operator is sold once: $149, with every later version included. The gate's
  `upgrade` text, the replay report and the README carry the new price and link.

- README: Operator Lite installs with one command. The four-line block it
  replaces copied the file and never registered the hook, and its corpus line
  could not work from a single downloaded file; `corpus` now says where the
  corpus lives.

- README: a section on Vestige Operator, the paid tier, with what it adds, the
  price, how it is delivered and what it does not do. The GuardFall corpus count
  in the README and the Operator Lite README now reads 46, the number of cases
  the corpus holds.

- Intention triggers are exact. A trigger fires on a clock, or when its stored
  value equals a handle the check declares, byte for byte: an event or activity
  key against `context.event` and `context.events`, a codebase against
  `context.codebase`, a file path against `context.file`, a topic against
  `context.topics`. An activity or context trigger used to fire on a
  case-insensitive substring, and an event trigger ignored case. A trigger
  written for that is still stored and still listed; it fires only on the
  exact value, and `list` and `check` show that value in
  `triggerMatching.firesOn`.

- `intention set` stores the description as written and no longer parses it.
  A description such as "in 30 minutes" or "when the build finishes" used to
  become a trigger, and "urgent" a priority. Pass `trigger`, `deadline` and
  `priority`. With no trigger and no deadline the response says the intention
  will not fire on its own. No `intent:` tag is added, and `nlpParsed` is gone
  from the response.

- `maintain` `importance_score` takes `id` and scores a memory from its
  recorded structure: `edges.total + reviews.count - reviews.lapses`, with
  every input returned in `computedFrom`. Free-text `content`, which the v3
  word heuristics scored, is refused with `unavailable_in_4_0`. The word
  scorer is compiled out of the default build, so `smart_ingest` reports
  `importanceScore` `0.0`.

- `recall` with an empty `handle` and a sentence in `query` no longer looks up
  each word of the sentence as a tag or an id. Only the whole string is tried.

- Intentions that resurface in a retrieval call carry `match: "exact"` and no
  `confidence`. `intention list` returns one order on every backend and names
  it in `order`.

- Tool descriptions, the server instructions and `--help` describe what a 4.x
  store does: recall by exact handle, what is withheld on a Strata log, and the
  data directory holding `log/`.

- The README, the package descriptions and the documentation describe Vestige
  as a causal proof engine. The default data directory on Linux and Windows is
  stated as the code resolves it (#433).

- **`causal_walk` follows at most one `touched` edge on a path.** A `touched` edge records that two memories name the same exact thing (it is what `vestige connect` and the ingest-time auto-connect write), and that is not transitive. Followed as a chain, those edges reached nearly every record of a commit window from any start. `derived_from`, `evidence_of` and `closed_by` still chain to the depth bound. The response counts what was not followed in `not_followed` (edges, memories behind them, and the exact identities their two ends share with each identity's carriers), and the CLI prints it under the candidates.

- **`causal_walk` orders candidates with proof.** Depth first, then the distinct exact identities a candidate shares with its start (more first), then the rarer identities first, then id. Each cause carries `rank`, `joined_on` (identity and carriers), `shared_count` and `not_counted_hub_tags`; `ranking` states the order and the scope size. The CLI prints the identities under each candidate. The `#<n> <id> depth <d>` line and the content line after it are unchanged.

- **Auto-connect: the flat cap of 14 carriers per tag is gone.** A tag joins unless it is a hub (more than half the scope carries it, past a group of 14) or it does not fit whole in the 100-edge budget of one write. Candidates are ranked before the budget cuts, so a tag on two memories is not crowded out by a path a hundred memories share. Every skipped tag is reported with its carriers, the scope size and the reason: `skipped tag X: carried by N of M (...)`, in `vestige ingest`, `vestige connect` and `smart_ingest` (`autoConnect.skipped`).

- **Auto-connect joins an exact path, sha, issue reference or URL that appears only in the two texts at ingest.** Before, only a later `vestige connect` did.

- **The auto-connect edges of one save are one write.** One gate decision, one effect and one synced data frame for all of them (`StoreOp::SaveEdges`, a new log op), instead of one of each per edge; they land together or not at all. `autoConnect.receiptId` (and `Auto-connect receipt:` in the CLI) names the one receipt, and `receipt get` / `receipt replay` on it list every edge. A build older than this one does not decode the new op: it counts the frame as an orphan write and does not see those edges until it is upgraded.

- **`vestige connect` compares only memories that share an identity** instead of every pair of the scope, and no longer copies both texts into every candidate pair. Its output is unchanged.

- **`smart_ingest` is a proof-carrying write path.** Every create answers
  with `receiptId` (the `eff-` effect that wrote it), `canonicalHash`
  (blake3 of the content after the `nfc-zwstrip-wscollapse-v1` pipeline:
  NFC, zero-width characters stripped, whitespace runs collapsed; case is
  kept, so text that differs only in the case of an identifier is a
  different memory), `entities` (typed spans — `CommitSha`, `Url`,
  `FilePath`, `IssueRef`, `Email`, `Version` — each with byte offsets into
  the submitted content, extracted by the pinned hand scanners
  `hand-scanners-v1`, no model in the write path), and `importance`
  (`linear-v1`: six named factors computed from the submitted bytes alone;
  the response carries `score` and `weightsVersion`; the factors are
  recomputable from the submitted bytes with the published `linear-v1`
  definitions).

- **Duplicates reinforce, never merge.** A write whose canonical hash
  already exists in the scope, on a record that is still live, creates no
  twin and never touches the original: it records a small echo node
  (`source: "duplicate"`) linked `evidence_of` the original and answers
  `decision: "reinforce"` with `duplicateOf`, `echoNodeId`, `pipeline` and
  the echo's own receipt. NFC and whitespace variants of the same text
  reinforce to the same node; echo nodes are never dedup targets. The echo
  carries the tags sent with the repeat, so a repeat sent with a new tag
  is found under that tag, and `links` sent with a repeat are written from
  the echo. Text whose record was edited away or suppressed is not a
  duplicate of anything: saving it again stores a new record, which then
  becomes the target. Reinforcement count is a fold over the log: one
  node, N receipts, zero mutations.
- **`intent_id` makes writes idempotent.** A write carrying `intent_id`
  is recorded once; resending it — with the same or different content —
  answers `decision: "replay"` with `replayOf` and the original
  `intentDigest`, writes nothing at all, and shows any divergence instead
  of hiding it (`requestCanonicalHash` of the new submission rides
  along). The intent index is a side file, first write wins, and it is
  copied by backups.

- **`supersedes` is caller-declarable.** `links: [{kind: "supersedes",
  to: <old>}]` records `new -[supersedes]-> old`: update with a paper
  trail on an append-only log — the old memory stays intact forever and
  the current view is the fold over the chain. `corrects` stays
  review-gated. This supersedes the 4.1.1 note that kept `supersedes`
  out of the declarable kinds.

- **Batch writes are content-ordered.** A batch processes its items
  sorted by `(canonicalHash, original index)` and answers in the caller's
  order, so the same batch produces byte-identical receipts and node ids
  regardless of arrival order; identical items inside one batch create
  once and reinforce once; the summary carries `replayed` and
  `reinforced` beside `created`.

### Fixed

- **`vestige prove` reads the first bad commit from current git.** Git now
  quotes the term (`<sha> is the first 'bad' commit`, and `# first 'bad'
  commit:` in the bisect log). Earlier git writes the same lines without
  quotes. Both are read. A bisect that stopped early still names no commit.

- **Commit records do not copy diff-body names onto a `mentions:` line.**
  Added and removed lines used to be scanned for identifier-shaped tokens, and
  those names were written as `mentions:`. Query-time extraction then treated
  them as causal join keys. The line is gone. Files, hunk-header symbols, hunk
  spans, and import edges stay. A name that appears only in a changed line is
  not on the record.

- **`npx -y vestige-mcp-server` starts the server.** The npm package declared
  four bins and none was named after the package, so npx could not pick one
  and printed "could not determine executable to run"; the package now has a
  `vestige-mcp-server` bin, and its keywords carry the terms people search
  for (memory, agent-memory, long-term-memory, persistent-memory, llm-memory).

- **Backups carry the intent index.** The side file that makes `intent_id`
  writes idempotent is staged with the log and published into the backup
  destination whether or not it already existed; a restored backup no longer
  re-admits an already-intented write. New intent records append to
  `intent-index.log` instead of rewriting the whole table; a store that
  already has the legacy `intent-index` snapshot still loads it, and a
  backup copies both files.

- **`vestige ingest` uses the same duplicate gate as `smart_ingest`.** A
  canonically identical submission reinforces (one echo, then reuse of that
  echo) and leaves the original untouched. A different case is a new memory.
  The echo's `duplicate` tag is kept once, other tags are deduped and capped
  at 16, and a single original keeps at most 16 live echoes.

- **`Fixes:` is a full sha or it is not a trailer.** `ingest_repo` used to
  treat `Fixes: <12-40 hex>` as a commit prefix, ask `git rev-parse` to
  expand it, and ingest that commit even when it was outside the page, then
  write `corrects`. Only `Fixes: <40 hex>` whose object is that commit is
  read. `This reverts commit <sha>.` and `(cherry picked from commit <sha>)`
  are unchanged.

- **`vestige prove` restores its worktree before `git bisect start`.** A test
  that rewrites a tracked file (a lockfile, a generated source) no longer
  stops the bisect with "Your local changes ... would be overwritten".

- Operator Lite: a call no rule matched was recorded as `SHADOW_STOP` with no
  rule; it is now recorded as `PASS`. `ALLOW` still means the owner's permit. The text of rule OP-006 and three hints named
  things that exist only on the author's machine; they are reworded.

- Operator Lite 0.3.6, the parser:
  - A command written after a leading redirection (`>log rm -rf x`,
    `2>/dev/null rm -rf x`) was not seen as that command. It is now.
  - A script file in another language (`python3 report.py`; also JavaScript,
    Ruby, Perl, PHP and Lua) is judged as code in that language instead of being
    walked as shell lines. Running the gate's own file through `python3` is
    judged as the gate program: `verify` and `status` are no longer stopped,
    and `install` and `approve` stay owner-only.
  - Inline code is judged by the path each write or delete call names. A write
    to the gate's rules file through a nested call is now stopped, and a script
    that only mentions a gate path in a string is no longer stopped.
  - Parentheses inside quotes and array literals (`name=(...)`,
    `name+=(...)`) are data, not subshells, and `name+=value` is an assignment.
  - The hook decodes its input as UTF-8 from bytes, writes UTF-8, and opens every
    file as UTF-8. On Windows the defaults are the ANSI code page: input it
    cannot decode, or a stop message it cannot print, raised an error, and an
    error in the hook is an allow. `install` copies the gate byte for byte and
    no longer re-encodes the settings file.
  - OP-S05 no longer records an inline write whose target cannot be resolved.
    An unresolved inline delete is still recorded, and either one fails closed
    when the code names a gate path.

- `codebase` `get_context` and `verify` write their anchor verdicts to the log
  in the order the memories were asked for. The order came from a hash map and
  changed from run to run.

- The HTTP `auth_token` file follows the data directory. With `--data-dir` or
  `VESTIGE_DATA_DIR` the token was still read from and written to the platform
  default. It now lives beside the store, a leading `~` in `VESTIGE_DATA_DIR` is
  expanded, and a custom directory with no token yet takes over the token the
  default location already holds, so clients set up on an earlier version keep
  working. The directory's permissions are changed only when Vestige creates
  it. Reported by eryngion in #434 and fixed by helenanova in #442.

- `recall` resolves an exact memory id or tag passed as `query`. Before, a
  handle was only read from the `handle` parameter and the same value under
  `query` was refused as a similarity search.

- `vestige restore` exits non-zero when any memory in the file fails to
  restore, and `vestige selftest` exits non-zero when a check fails. Both
  printed the failure and exited 0.

- `project` refuses a relative `path` when no `root` is given. One server can
  serve several agents in different projects, and a relative path was resolved
  against the server's own working directory.

- A hidden file ending in `.seg` in the log directory, such as the `._` sidecar
  a copy through exFAT or a network share leaves behind, is ignored. It made
  the store refuse to open with a message that read like corruption.

- `vestige export` followed by `vestige restore` keeps each memory in its
  scope. The export wrote no scope and the restore put every memory into
  `user`. Each exported memory now carries a `scope` field beside its other
  fields, in both JSON and JSONL, and restore ingests it into that scope. A
  file from an earlier version has no `scope` and restores into `user` as
  before. A memory whose scope is not a valid name fails on its own line.

- A backup that runs out of disk space no longer stops the live store from
  writing. When the segment was sealed but the next one could not be created,
  every later write failed until the server was restarted. The seal is now
  undone, the backup returns the error, and writes go on once there is room.

- A backup is copied under a temporary name, synced to disk and only then
  moved to its destination. Before, files were copied straight into the
  destination without a sync, so a copy that failed halfway left a directory
  that looked like a backup, and a power loss just after "Backup complete"
  could leave short or empty segments.

### Removed

- **Files nothing current referenced.** Three demo recordings (43 MB) and
  their evidence packs under `benchmarks/the-*-that-got-rewritten/`, the
  June 2026 `blackbox-proof-2026-06-22/` pack, `docs/plans/`, `docs/prd/`,
  `docs/adr/` (Postgres and embedding-profile plans never built), `docs/research/`,
  `docs/launch/` (v2 launch copy), `docs/UPGRADE-PLAN-2026-08.md`, the dashboard
  overhaul prompt, `docs/blog/xcode-memory.md`, the `SCOPE-HANDOFF.md` notes at
  the root and in five crates, `INGEST-V5-SPEC.md`, `apps/dashboard/OBSERVATORY-SPEC.md`,
  the npm lockfile inside the pnpm workspace, `benchmarks/agent-memory-eval/`,
  `scripts/backfill-eval/` and four scripts no workflow or doc called,
  `CLAUDE.md.template` (it told agents to call tools that do not exist),
  `.agentaudit-report.json` and the 43-case `operator-lite/hf-dataset/` fork of
  the 46-case corpus.

## [4.1.1] - 2026-10-02

### Added

- `smart_ingest` takes `links`: typed edges from the new memory to existing
  memories in the same scope, declared when it is saved. `derived_from` (this
  memory derives from it), `evidence_of` (this memory is evidence about it)
  and `closes` (this memory closes it, recorded as `closed_by`). Each link is
  written through the gate with its own receipt, and batch `items` carry
  their own. Every link is checked before anything is written: the kind,
  that the target is a live memory, that it is in the same scope, and that
  no link repeats. A refused link refuses the whole save. `supersedes` and
  `corrects` are not declarable, because they can retire a memory. Links are
  what GhostLink's bridge lens walks: two memories that each derive from the
  same memory become a bridge pair through it.
- `ghostlink` `weave` takes `evidence`: up to 8 external findings for the
  pair, for example from a web search on its composition question. Each one
  has a `url` (http or https), the `sha256` of the fetched content, a
  `retrievedAt` time and an optional note. Findings are recorded on the
  composition record and tagged `evidence:<sha256>`, so `recall` finds the
  record by the content hash alone. Every entry is checked before anything
  is written. Vestige never fetches the URL, and the release binary stays
  offline.
- **`codebase action='ingest_repo'` turns a local git checkout into change records.** Each non-merge commit becomes one `event` memory in its own scope (the codebase name unless you pass `scope`, so a third-party repository never lands in your `user` scope). The record has the exact handles `git-commit`, `codebase:<name>` and `commit:<sha>`, the source envelope `(git, <codebase>, <sha>)` that `memory_status view='provenance'` reports, and `valid_from` set to the commit's author time (clamped to now). Every touched symbol and file that exists in the checkout is anchored with the schema `remember_decision` uses, so `verify` re-checks the record against the working tree and reports drift for as long as you run it. A record's status is only fresh when all its anchors are, so a commit with any verifiable anchor keeps only those; a commit with none keeps its path-only anchors, so a deleted file still shows. It previews unless `dryRun=false` (the log is append-only), skips merge commits and anything the secret gate refuses, and reads git local-only: lazy fetching from a partial clone is off, and if git dies partway the whole commits read before the failure are kept and `gitStoppedEarly` says why and how to fetch the rest. Re-running skips recorded commits, gives any commit whose anchors never landed its anchors, and is bounded by a 45 s write budget (`remaining` says what is left). `limit` defaults to 100 and is capped at 500; page back with `rev='<oldest sha>~1'`, which the response offers as `pageBackWith`.
- **`codebase action='verify'` with a `codebase` also checks that codebase's change records.** `checkedByType` breaks the count down, and each stale entry carries its `nodeType`. Without a `codebase` it still reads only patterns and decisions.
- **`causal_walk` takes `node_id` on every start point.** A failing test, stack frame, CI run or version range names the recorded memory that holds the symptom with `node_id`, the same field `logged_write` already used, and the walk starts there. Before, a Strata log answered a bare `stack_frame` with "pass node_id or a logged_write start point", then rejected `node_id` on that same start point as an unknown field. Several start points now walk together: each node lists the starts that reached it in `from`, the shallowest route wins, and a start that is also a recorded cause of another start keeps that edge in `causes`. `start_points` reports what happened to every start point (`walked`, `unresolved`, `not_in_scope` or `duplicate`) with a reason, so none is dropped silently. The `vestige causal-walk` CLI gains `--node-id` with the same meaning.
- **`codebase get_context` says where code memories are.** The response lists every scope that holds code memories for the codebase, with exact totals (`scopes`), and an empty answer for the requested scope names the scopes that do hold some (`note`). `allScopes: true` reads every scope and tags each item with its `scope`; passing `scope` together with `allScopes` is refused. `patterns` and `decisions` carry a `total` beside `count`, so a cut by `limit` is visible.
- **`codebase verify` says what `limit` left unchecked.** `limit` (default 200, max 1000) applies to each node type, and a sweep that stopped short used to read as the whole scope. The response now carries `totalByType` (every type read, with its total in the scope), `uncheckedByType` (only the types with memories left out) and `truncated`, and the message ends with "<n> more were not checked; raise limit (max 1000)".
- **An empty `causal_walk` on a Strata log says why.** When the start nodes were walked and no cause was found, the response carries `emptyBecause` and `incomingEdges`, built from the edges the log holds: how many causal edges come in from another scope (the walk does not cross scopes) and how many incoming edges are not causal, by link type. Nothing is inferred, and a walk that finds a cause leaves both `null`.
- **`session_start` names the scopes that hold a codebase's code memories.** When `context.codebase` finds nothing in the requested scope but other scopes hold that codebase's patterns, decisions or change records, `codeContext.elsewhere` lists them with their counts and a notice says how to read them. Before, the code section was silently empty.

### Changed

- **A capability this build lacks says so instead of returning zeros.** `maintain action='consolidate'` is withheld on Strata like `restore`: it is off the advertised list and refused with `unavailable_in_4_0`, because every phase is a no-op there and its all-zero reply read as a completed pass. `dedup scan` reports `mergeCandidates` as `{"status": "unavailable", "reason": "embeddings_unavailable"}` instead of an OK reply holding `"error"` and `"candidates": []`, and its `nextStep` says merge planning is withheld instead of telling you to use it. `maintain dream` and `dream_compile` add `discovery: {"status": "unavailable", ...}` and, when no recorded edge was replayed, `emptyBecause`; their numeric fields are unchanged. The `min_similarity` description for `dream` now says that on Strata it is the recorded-edge strength floor.
- **The dashboard's Consolidate button is refused on a Strata log.** `POST /api/consolidate` answered a no-op with all-zero counters, which the Stats page showed as a completed pass ("0 nodes processed"). It now answers `501` with code `unavailable_in_4_0` and the same reason `maintain` gives, and no consolidation start is announced.
- **`causal_walk` on a Strata log answers what it was asked.** `promote=true` used to be ignored without a word; the response now carries `promote: {"requested": ..., "edges_persisted": 0, "note": ...}`, because a recorded walk follows only edges the log already holds and has no inferred trail to record. The camelCase spellings `startPoints`, `nodeId`, `loggedWrite`, `scanLimit` and `lookbackDays` are read like their snake_case names instead of being dropped. The tool description says that a start point of any kind carries `node_id` and that promote records edges on the legacy engine only.
- **`codebase get_context` counts change records.** Every `scopes` row carries `events`: the `event` memories tagged `codebase:<name>`, such as `ingest_repo` change records, counted only when a codebase is named. `get_context` still lists only patterns and decisions, so an empty answer no longer says "No code memories ... in any scope" when change records exist: it names the scopes that hold them with their counts and says to check them with `codebase action='verify'` or find one with `recall handle='commit:<sha>'`.
- **The `codebase` schema states each action's defaults.** `limit` gives the `verify` default and cap and says `ingest_repo` is capped at 500 (it said 1000); `scope` says `ingest_repo` defaults to the codebase name, and `codebase` says `ingest_repo` defaults to the checkout's directory name.

### Fixed

- **A non-product release no longer gets product binaries, and a broken `releases/latest` fails the release run.** The release workflow skipped tags by a prefix list that did not include `operator-lite-`, so the Operator Lite v0.3.4 release built and uploaded an Android archive; that release also took GitHub's "latest" flag, and the README install URL (`releases/latest/download/...`) returned 404 until the flag was moved back. Binaries are now built only for `vX.Y.Z` tags, and a `verify-latest` job runs `scripts/check-latest-release.sh` after every release event: it fails, with the repair command, when the release marked latest is not a product tag or lacks any of the five platform archives or their `.sha256` files.
- **`causal_walk` and `forgotten_lesson` follow `derived_from` toward the origin.** An edge is stored the way its writer names it: a link declared at save and a GhostLink weave both record `new derived_from existing`. The walks followed every causal kind from target to source, so from a symptom they reported the memories *derived from it* as its causes and never reached what the symptom itself derives from. A walk now goes from a memory to what it is `derived_from`, and to the records that are `evidence_of` it, that it closed, or that `touched` it. An empty walk counts the edges that lead downstream in `incomingEdges.causalDownstream` and says how to record a cause. `selftest` plants its chain in the recorded direction. Path hops still show each edge as recorded.
- **The credential scanner no longer panics on a prefix near the end of the text.** A save whose content ended within a few bytes of `ghp_`, `AIza`, `AKIA` or another exact-length prefix (for example a note ending in "...the AKIA") built the candidate slice before checking that enough bytes followed, and the out-of-bounds slice aborted the request. The check now runs first.
- **A successful `smart_ingest` no longer carries fields that read as a failure.** On a Strata log every save returned `success: true` beside `synapticCapture: {"durable": false, "error": "Synaptic event/tag transaction was not committed..."}` and `tagSuggestionStatus: {"status": "unavailable", "reason": "Initialization error: similarity_disabled: tag_vocabulary: ..."}`. Nothing had failed: a Strata log records no synaptic tags and does not compare tag names. Both are now typed parts with a stable `reason` (`synaptic_capture_unavailable`, `similarity_disabled`) and a plain `detail`, with no `error` key; `durable` and `tagPersisted` stay, as `false`. The warning the server logged on every save is gone too. A legacy SQLite store is unchanged.
- **A demote on a Strata log explains its own numbers.** A demote is an FSRS review rated again, and retrievability reads 1.0 right after any review, so the response showed retention `after: 1.0` beside a note saying the memory "ranks lower". The note now says the memory is not deleted, is still found by its id and tags, and fades faster from the lower stability.
- **`tools/list` keeps `recall`'s `_meta.ui.resourceUri`.** The pass that adds `anthropic/maxResultSizeChars` replaced each tool's `_meta` map instead of adding to it, so the MCP Apps receipt-card template that `recall` declares never reached a client. The size hint is now merged into the existing map and `recall` carries both keys.
- **A legacy store with a NULL or blank memory scope keeps its scope listing.** The legacy `scope` column is nullable, and one NULL row made `get_context`'s whole `scopes` listing `unavailable`. Rows with a NULL or blank scope are not counted, since the `get_context` read matches the scope exactly and can never return them.
- **`ingest_repo` refuses a `repoPath` that is not the top of a working tree.** git reports history paths from the top of the tree while anchors resolve against `repoPath`, so a subdirectory (a monorepo package, say) anchored the wrong files. It is now refused with the directory to pass. A bare repository is refused too, since it has no files to anchor, and so is a `.git` directory.
- **Two concurrent `ingest_repo` writes of the same codebase into the same scope no longer duplicate every commit.** Every agent on a machine shares one server process, and both writes read the recorded set before either wrote. A second write is now refused while the first runs, with a message to run it again when the first finishes; previews are never refused.
- **`ingest_repo`'s `nextStep` matches what happened.** When only an anchor write failed, it said "The ingest stopped early"; every commit was recorded, so it now says that, and that running the same call again adds the missing anchors. `partial` and `error` (the first failure) are unchanged. After a complete write, the suggested `verify` call names the canonical checkout path instead of `<this checkout>`.

### Security

- **The credential gate blocks Anthropic, OpenAI and Stripe live keys.** `sk-ant-...`, `sk-proj-...`, `sk-svcacct-...`, `sk-admin-...`, the legacy `sk-` plus 48 alphanumerics, and `sk_live_` / `rk_live_` were stored without a word. They are now refused like GitHub, AWS, Slack and Google keys, in every stored field, and `scan-secrets` reports any already in the log. A match needs the provider's prefix at a token start and a long body that mixes lower case, upper case and digits, so a kebab-case slug or the prose `sk-proj-` is not blocked; Stripe test-mode keys (`sk_test_`) are left alone. A bare `password: ...` line is still not blocked.
- **An untrusted checkout's own git config can no longer make `ingest_repo` run a program.** With `log.showSignature` set in a repository's `.git/config`, `git log` runs that config's `gpg.program` on every signed commit it shows, so ingesting, or only previewing, a hostile checkout ran a program it chose. The ingest now passes `--no-show-signature` and runs git with `-c log.showSignature=false -c core.fsmonitor=false`, which win over the repository's config. External diff, textconv and the pager were already off.


## [4.1.0] - 2026-10-01

### Added

- **GhostLink on the Strata log.** `ghostlink` replaces `graph` in `tools/list` (the catalog stays at 16 tools; `graph` still answers as a hidden alias). It proposes memory pairs that were never composed, and every pair carries its proof from recorded structure only: no text, tag-name or vector similarity is used to admit, rank or explain anything.
  - `propose` with lens `bridge` (default): pairs within three undirected hops over recorded `touched`, `derived_from` or `closed_by` edges, never woven, scored by hop proximity, composition novelty, retention and prior outcomes. Each pair carries its shortest typed path.
  - `propose` with lens `divergent`: pairs no recorded edge of any kind joins. `Path_min` walks every recorded edge (migrated `legacy_inferred` edges can only shorten it, so they only ever dampen), divergence is measured on typed neighbor ids only, and a pair whose members have no typed profile is a forced juxtaposition with no score, picked by a deterministic sampler that shows each memory at most once per page.
  - Expired and future memories are not candidates, and a proposal scoped to one project walks and names only that project's memories.
  - An empty proposal says why, with counts.
  - `weave` records what a tested pair showed: a composition record and two `derived_from` edges, each through the gate with its receipt. The pair leaves both lenses, and its members gain typed profiles. Suppressing a member withdraws the records composed from it, each with its own receipt.
  - `inspect` reads woven compositions (`recent`, `get`, `memory`, `neighbors`).
  - `harden` seeds invariant laws from `<data-dir>/ghostlink-laws.json`, then `~/.vestige/ghostlink-laws.json`, then six built-in laws. It is idempotent by law id, reports seeded, already present and failed counts, and names a malformed laws file instead of skipping it.
- `vestige compose --lens bridge|divergent` runs the same engine from the terminal. `--json` keeps its array of pairs (`a_id`, `b_id` and the other 4.0.0 keys), each also carrying its lens, lane and proof, and the text output prints each pair's proof path.

### Changed

- CI runs an admission sweep over stdio: every tool action the server advertises must be admitted, or the build fails.
- On a Strata log, `graph` (and `explore`) `chain`, `associations` and `bridges` walk recorded typed edges only. `connection_type` names the recorded edge kind (for example `derived_from`) instead of a similarity class, and `connection_strength`, `strength` and `confidence` are the recorded edges' own strengths. `chain` steps list every memory, origin first, and a missing chain keeps the message `No chain found between these memories` with a `reason`. `bridges` stays a list of memory ids, with each bridge described in `bridgeDetails`.
- On a Strata log, `predict` refuses free-text `current_topics` with `similarity_disabled`; `current_file` is an exact handle.

### Security

- The dashboard API now checks who is calling. Before, any web page open in
  your browser could POST to it while it ran: one request could suppress a
  memory for good (a 4.0 suppression cannot be undone), demote a memory, or
  start a dream or consolidation. A DNS-rebound hostname could also read
  every memory. Now every request must name the dashboard in `Host`
  (`127.0.0.1:<port>` or `localhost:<port>`), must carry no `Origin` but the
  dashboard's own, and must not be a load from another site. A request that
  changes anything (any method but GET, HEAD and OPTIONS) must come from the
  dashboard's own page or carry `Authorization: Bearer <token>`. That is the
  token the HTTP MCP transport takes: `VESTIGE_AUTH_TOKEN`, or else the
  `auth_token` file in the default per-user data directory. The dashboard only reads
  that file and never creates it. A script that POSTs to the dashboard
  without that header now gets `401 auth_required`, and a foreign page or
  Host gets `403`.

- The credential gate covers every stored field of a memory (content, type,
  tags, source and provenance) and of an intention, under every secret
  policy. Refusals name the credential kind and never echo the value, and a
  refused request writes nothing. `vestige scan-secrets` audits the whole
  log, including retired memories, scopes and intentions.
- Strata backups are owner-only: folders `0700` and files `0600` whatever the
  umask, including the CLI's copy of a backup the server made.
- `project` reads an existing target only when it is a regular file of at
  most 2 MiB, checked on the opened handle, so a pipe or special file can no
  longer stall it. A filesystem-root `root` is refused.
- The upgrade's snapshot copy of a v3 store with a live WAL is made in the
  data directory, owner-only, and removed when the run ends (or by the next
  run after a kill), instead of in the shared temp directory.

### Fixed

- Recovery of a Strata log with no `head.state` fails closed. An unreadable
  segment header or a damaged length prefix halts instead of truncating
  acknowledged frames. Torn final writes still recover.
- A full volume (or quota) is an error to the caller, not a process abort. The
  commit is undone, every queued writer gets the error, sequence numbers stay
  dense, and the log takes writes again once space is freed. Opening no
  longer leaves a half-written lock file, key or segment header behind.
- The single-writer lock is an OS lock that the kernel releases when its
  holder exits, crashes included. A leftover file, a recycled pid or a crashed
  owner no longer blocks the store, and the lock file is never deleted under
  a live server. Where a locked file's pid cannot be read (Windows), the
  refusal says another process holds the store.
- Verification, receipts and backup agree with the log about damage.
  `strata-verify` checks `head.state`. A read or verification over a damaged
  segment halts instead of answering short, and once damage is found the log
  refuses appends and seals. `seal` signs only bytes that match the committed
  frames, `backup` verifies the whole log before copying anything, and
  `receipt get` verifies the log before it attests a receipt.
- Undoing an edit leaves the pre-edit memory live, with its code anchors, and
  retires only the edit. Undoing a logged write needs `confirm=true`.
- Projection replaces only a well-formed fence: real marker lines outside
  code blocks. A stray or unclosed marker leaves the text untouched.
- A symlinked `vestige.db` is followed to the real file before the upgrade
  looks for its WAL and writes the backup, so memories that live only in the
  WAL come across and the backup holds the db, WAL and shm files. The
  source-change guard hashes the original files.
- A `vestige.db` that is unreadable, empty or not plain SQLite is refused by
  name instead of being read as "no v3 store".
- `vestige-upgrade` waits for `.serve.lock` at most `VESTIGE_ATTACH_WAIT_SECS`
  (default 120 s), keeps going when stderr is closed, and accepts a data
  directory that is not valid UTF-8. `vestige-mcp` finds the helper beside a
  symlinked binary.
- The upgrade's FSRS fit clock is clamped to the import time, so one
  future-stamped memory no longer moves every card. Link and card rows whose
  memory is gone are skipped and counted instead of aborting the import.
- `session_start` on a Strata log: queries and `changed_files` get a notice
  instead of failing the call; intentions are filtered by scope and show
  their id, their due date with the year and an `OVERDUE` mark;
  `needsBackup` and `needsDream` come from the last backup and dream that
  completed; sections that were always empty are skipped; and it no longer
  persists anchor verdicts, so its read-only annotation holds.
- Retention of a memory that has only its ingest review decays with the time
  elapsed since it was created, not with the number of unrelated log writes.
- Receipt and latest-effect lookups are served from an effect index instead
  of re-reading the whole log under the store lock.
- `intention graph` rejects an `at` more than 24 hours ahead. `list` and
  `check` honor `scope`, including the snooze wake pass, and a completed or
  cancelled intention can no longer be snoozed back to active.
- `codebase verify` refuses without an explicit `repoPath` instead of
  checking the server's working directory.
- `vestige sandwich install` stops on a settings file that is not a JSON
  object and leaves it untouched, and backs up a parseable file before
  rewriting it.
- On a Strata log, `graph never_composed` listed unlinked pairs in memory-id order with every score at 0. It now runs the GhostLink bridge lens.
- `vestige dashboard` run against a store that an agent's `vestige-mcp`
  holds now stops the dashboard when you press Ctrl+C. Before, that server
  kept serving the dashboard, unauthenticated, until the agent exited. The
  dashboard now stops when the last `vestige dashboard` using it exits. A
  dashboard that the server started for itself (`VESTIGE_DASHBOARD_ENABLED`)
  keeps running. When the server already serves the dashboard on another
  port, a second `vestige dashboard --port N` now says that `--port N` was
  not used. Before, it ignored the flag without a word.
- The Observatory, the Witness cinema panel and the observatory's mp4 loop
  export work on a 4.0 store. `/api/graph?sort=connected` returned 500
  because the Strata store could not name its most-linked memory. It now
  counts the links recorded on the log. When no memory has a link, it falls
  back to the newest memory.
- Memories page: search now finds a memory anywhere in the store by exact
  handle, the way `recall` does: a memory id, a unique id prefix, or an
  exact tag. Before, it filtered only the 40 memories on screen by their
  text, and it could not match an id, not even one it was showing. Free
  text still matches nothing, and the page now says so. `GET
  /api/memories?handle=` is the new server lookup.
- Totals are totals. `/api/memories` reports `total` as the number of
  matching memories in the whole store, plus `returned` for the page. It
  used to report the page size, so Importance read "36 ranked of 36 total".
  A `tag`, `node_type` or `min_retention` filter now applies to the whole
  store before the page is cut. `/api/retention-distribution` measures
  every memory instead of the first 1,000, so the Stats bands are right.
  `/api/timeline` serves the full 365-day window it is asked for (it was
  capped at 90 days). It reports the window's real `totalMemories`, the
  number `returned` and whether the result is `truncated`, and it includes
  each memory's `updatedAt`. Timeline's Rewritten count now uses the same
  test as its REWRITTEN filter, so the count and the filtered list agree.
- Dashboard features that 4.0 withholds now say why. Before, they returned a
  bare 500. These now answer `501` with a JSON `error` of
  `unavailable_in_4_0`, `similarity_disabled` or `pending_strata`, the same
  words an MCP caller sees:
  - dream and link history (`/api/changelog`)
  - Black Box traces and receipts
  - search, `explore` associations, `deep_reference` and `backfill`
  - per-memory audit
  - `unsuppress`

  Pages show that reason. They no longer say no history exists: Dreams no
  longer shows "0 sleep cycles" and "never" right after a dream, Live Feed
  no longer shows "0 memory changes", and Black Box no longer says "every
  call is recorded here". A memory's audit failure no longer blanks the
  whole Timeline.
- `POST /api/memories/{id}/suppress` on a Strata log now answers `reversible:
  false` and no `reversibleUntil`. A 4.0 suppression cannot be undone, and
  the old answer offered a 24-hour undo window.

## [4.0.0] - 2026-09-30

Vestige 4.0 moves your memory onto Strata, an append-only signed log on your
machine. Every write goes through a gate and leaves a receipt, every read
answers from what the log recorded, and a link only counts when the log
recorded it. Embeddings, keyword search and SQLite are gone from the
default binaries.

### Upgrading from v3

- The first 4.0 launch upgrades a v3 store: it reads `vestige.db`, builds
  and verifies a Strata log next to it, and only then publishes `log/`. The v3 file is never modified. A backup copy is written
  first, owner-only, and a retried upgrade reuses a byte-identical backup
  instead of stacking another.
- What carries over: every memory with its scope, its tags and its v3
  scheduling state; links (as `legacy_inferred` history, never presented as
  recorded proof); supersession; suppression (suppressed memories stay
  hidden); intentions; and code anchors. Measured on a real 8,902-memory,
  34-scope store: all memories, 13,407 links, 54 intentions and 18 anchors
  carried, and average retention right after the upgrade was 0.810 against
  0.8105 computed by v3 itself.
- If the upgrade fails, the v3 data is untouched and the message says so.
  You can keep using v3.1.1 until the issue is fixed.
- A store already upgraded by a 4.0 release candidate is missing intentions,
  scheduling state and anchors. Move its `log/` aside and relaunch to upgrade
  again from the kept `vestige.db`. Anything written since that first
  upgrade stays in the moved-aside log.

### Changed

- Recall is by exact handle: a memory id or unique prefix, or an exact tag.
  Free-text recall, `mode='reason'` and `mode='contradictions'` return
  `similarity_disabled`. There is no embedding model to download.
- `tools/list` advertises 16 tools: `causal_walk`, `codebase`, `dedup`,
  `forgotten_lesson`, `graph`, `intention`, `maintain`, `memory`,
  `memory_status`, `project`, `recall`, `receipt`, `selftest`,
  `session_start`, `smart_ingest`, `suppress`.
- `suppress` hides a memory from every read and keeps its bytes on the log.
  On Strata it cannot be undone; `reverse=true` is refused. It never meant
  erasure and it does not claim it.
- The shipped binaries link no SQLite. `vestige-mcp` is about 7.7 MB on
  macOS arm64, down from 31.5 MB in v3.1.1.
- `maintain backup` on Strata writes a copy of the log directory
  (`backups/vestige-<time>.strata`) and reports its real size. `maintain
  export` writes JSON or JSONL.
- A default `vestige-mcp` boot no longer contacts the npm registry. There is
  no startup version check and no `newer_version_available` notification.
- `cloud-sync` is not a default feature of `vestige-mcp` or `vestige` in 4.0.
  The feature and its code stay; release builds do not pass it.
  `vestige-core`'s default remains `codebase-git` only.
- `connectors` is not a default feature of `vestige-mcp` or `vestige` in 4.0.
  The feature and its code stay. A default `tools/list` does not advertise
  `source_sync`, and `tools/call` for that name is the unknown-tool protocol
  error. `strata-migrate` does not enable `connectors` on `vestige-core`, so
  `migrate-to-strata` cannot unify `reqwest` back into the binary. Release
  cargo flags do not pass `connectors` or `cloud-sync` on any target. The
  release workflow rejects a target feature set that links `reqwest`.
- `tools/list` payloads dropped from 56 KB to 21,079 bytes on the 4.0
  surface (#212): every field a call can send stays on the wire with its
  type and discriminator enums, while per-field prose and deep structure move
  one call deeper. `memory_status` `view='tools'` with `tool='<name>'` serves
  the full schema for the selected tool, and a build-time guard fails if the
  catalog ever exceeds 22 KiB. Recall's investigation filters are grouped
  into `source` and `filters` objects in the compact form; a call may send
  them grouped or flat.
- Every agent on a machine can use Vestige at once. The log has one writer:
  the first `vestige-mcp` to start takes `.serve.lock` and serves the store,
  and every later one connects to it and relays its client's stdio there.
  The connection is `.serve.sock`, an owner-only Unix socket in the data
  directory (loopback TCP on Windows, or when the path is too long for a
  socket), and it takes a random token from the 0600 `.serve.endpoint`
  file. Nothing listens beyond the machine. When the serving process exits, another takes the
  lock and serves in place, replaying its client's MCP handshake so the
  session continues. Before this, a second `vestige-mcp` on the same data
  directory waited on the lock until the first one exited.
- CLI commands that open the log (`stats`, `ingest`, `gc` and the rest) take
  the same lock and refuse, naming the holder, while a server runs; they no
  longer open the log as a second writer beside it. `vestige backup` works
  while a server runs, through that server. `vestige dashboard` works while
  a server runs too: the server starts its dashboard on request and keeps it
  up until the command exits. `vestige dashboard` and `vestige serve` accept
  attached agents while they hold the store.

### Withheld in 4.0

Purge is the one tool 4.0 does not ship. On an append-only signed log a
purge can hide a memory but cannot erase its bytes, and a tool called purge
must not pretend otherwise. `purge`, `memory` `purge`/`delete` and
`delete_knowledge` return `unavailable_in_4_0`. Real erasure (per-memory key
shredding) is the 4.0.x follow-up.

These actions are also refused on Strata with the reason, and left out of
the advertised schemas: `dedup` `plan_merge`, `plan_supersede`, `apply` and
`verdict` (they need embeddings), `dedup` `protect`, `graph` `get`, `memory`,
`neighbors` and `label` (Strata records no composition events), `receipt`
`save_walk`, `maintain` `restore` (restore a backup by copying its `log/`
back), `maintain` `export` format `portable`, and `memory_status`
`changelog` for one `memory_id`.

### Known limits

- The upgrade runs before the first MCP handshake. It took about 17 seconds
  on a 297 MB store, with two agents starting at once (the second waits for
  the import, then connects). A much larger store could exceed an MCP
  client's startup timeout on that first launch.
- The Black Box trace recorder (`agent_traces`, `agent_runs`) records
  nothing on a Strata log in 4.0. v3 trace rows are not imported.
- When the agent whose process serves the store quits, a request another
  agent had in flight at that instant returns an error instead of being
  resent, because it may already have taken effect. The agent's session
  itself continues on the new server.
- Memory PR review modes (`risk_gated`, `paranoid`) are not available on a
  Strata log. A review setting carried over from v3 reads as `fast` (logged
  once, the file is left as written), and the dashboard's Memory PR list
  says review is unavailable. Every write still passes the log's gate and
  leaves a receipt.
- After the upgrade, scheduling follows Strata's fixed forgetting curve, not
  the personal curve v3 had fitted, so retention drifts slightly from what
  v3 would have shown (about 0.06 lower after a week).


### Fixed

- Strata logs open on Windows. Every directory fsync opened the directory
  with `File::open`, which Windows refuses (os error 5), so no log could be
  created or opened there. Directory fsync is Unix-only now; CI runs the
  log, store, upgrade and multi-agent suites on Windows. The log's stale-lock
  check also treated every Windows process id as alive, so a process killed
  while it held the log (a closed `vestige dashboard` window, say) locked the
  store until `strata.lock` was deleted by hand; it now asks Windows whether
  that process is still running. And the v3 upgrade could not finish on
  Windows: the importer renamed its staging directory onto `log/` while its
  lock file inside that directory was still open, which Windows refuses
  ("Folders containing files that are still open cannot be renamed or
  moved"). The lock now sits beside the staging directory.
- `tools/list` advertises every field a call can send. A schema with a
  `oneOf` was compacted to a single invented `action` field, so
  `smart_ingest` went out without `content`, `items` or `tags`, `maintain`
  and `receipt` without any parameter, and `causal_walk` start points without
  `kind`; a client that drops undeclared fields could not make those calls.
  Unions now keep their own and every variant's fields, with each `const`
  discriminator as an enum. Filter fields advertised inside `filters` and
  `source` were ignored when sent that way; the server now accepts them
  grouped or flat. On Strata, `recall`, `smart_ingest` and `receipt` describe
  what 4.0 does instead of v3's similarity search and walk receipts. The
  catalog budget is 22 KiB (it was 20 KiB while fields were missing).
- A store opens after a crash at the worst moment. Recovery halted, with a
  message that acked history was damaged, on tails that were never acked: a
  complete frame that failed its hash above the recorded watermark (power
  lost inside a group commit), a trailer cut off while sealing, and an
  unacked tear that happened to be exactly trailer-sized. Those tails are now
  truncated; damage at or below the watermark, or with no watermark on disk,
  still halts, and the message says which. A frame with a 35-byte payload,
  which is exactly as long as a trailer, is read as a frame. A seal that
  cannot create the next segment fails stop instead of leaving every later
  write waiting forever.
- `vestige-restore` honors `VESTIGE_DATA_DIR`, upgrades a v3 store before
  touching it, and refuses while a Vestige server holds the store. It used to
  open the log as a second writer beside a running server, which lost
  acknowledged writes, and on a v3 data directory it created an empty log
  that made every later launch skip the v3 import.
- The store is owner-only on Unix: `.serve.lock`, the attach socket and its
  endpoint file are 0600 and the data directory is tightened to 0700, as v3
  did for its token. A lock file other users could read was one they could
  hold to lock the owner out.
- `strata-verify <data-dir>`, the documented form, verifies an upgraded
  store's migration receipt. It used to scan only the chain, so a swapped
  receipt-signing key still printed OK unless `<data-dir>/log` was passed.
- The v3 to Strata upgrade keeps intentions. The importer had no mapping for
  the v3 `intentions` table, so after the first 4.0 launch `intention list`
  returned nothing (54 of 54 rows lost on a real store). `vestige-upgrade`
  now admits every row into the staged log through the store's normal
  `UpsertIntentions` write (each row gets a receipt), reopens the staged log
  to check every row replays, and only then publishes `log/`. A failure there
  leaves no installed log and the v3 file untouched, so the next launch
  retries. `upgrade.log` reports the count (`... N intentions imported`).
  The CLI `migrate-to-strata` does not carry them and still lists
  `intentions` in its skipped tables. `strata-verify` and
  `strata_migrate::read_snapshot` now treat only frames before the
  migration receipt as the migration, so a used store's log no longer fails
  the receipt's frame counts.

- In builds with the v3 SQLite engine (not the 4.0 default), fresh
  reflections surface in recall (#232): an `Insight` written in the
  last 24 hours takes the lead slot when it is at least 30% as relevant as
  the top result. Raw term-score gaps between a terse reflection and a
  content-rich memory (measured 2.75x on a two-node corpus) previously hid
  same-day insights entirely at small limits; no score multiplier can span
  that, so the guarantee is structural. Stale or below-floor insights are
  untouched. Also corrects the `exclude_types` schema description, which
  wrongly claimed reflections are excluded by default.


## [3.1.1] - 2026-09-28

Vestige v3.1.1 is a retrieval-honesty release: recall can abstain,
withhold superseded facts, fade detail before it disappears, and link
memories that were retrieved together. Install the GitHub Release
binaries for your platform. npm publish is held while the npm account
is suspended.

### Added

- Metamemory abstention (#276): every recall response carries `confidence`
  from match evidence, the gap to the next hit, and top-result retention.
  Below `abstain_floor` (default 0.35; `1` disables) the body is
  `{ results: [], abstained: true, reason, nearest }`. Exact-match lookup
  reports confidence and does not abstain.
- `outputSchema` on `recall`, `smart_ingest`, `memory_status`, and
  `receipt`, plus a standalone `purge` tool with `destructiveHint` and
  `anthropic/requiresUserInteraction`. `memory(action='purge')` stays the
  same path (#275).
- Supersession withheld at the rank path (#281): closed validity windows
  leave current-time results and increment `supersededWithheld`.
  `include_superseded=true` restores keep-and-downrank; `validAt` queries
  are unchanged.
- Narrative co-retrieval edges (#284): memories shown together gain a
  narrative edge, 0.2 per co-occurrence, capped at 0.6, at most the top
  three rank-ordered pairs per retrieval.
- Precision decay (#283): below precision 0.45 recall returns the brief
  shape with `precisionLow` and a gist. `memory(action='get')` still
  returns full content.
- Deterministic query rewriting before retrieval fusion (#286): identifier
  splitting and a light prose wrapper, one hybrid pass per variant, fused
  so the original query dominates. No model calls.
- Start-time version hint and a first-run warm-up milestone (#287): one
  logging notification with the upgrade command when npm has a newer
  `vestige-mcp-server` (2s budget, silent on failure). No self-update.
- Per-platform packages `@vestige/mcp-<os>-<arch>` are in the tree and
  stay pin-free in the committed manifest (#278). This release does not
  publish them. Install the GitHub Release archive for your platform.
- `server.json` is 3.1.1 (`io.github.samvallad33/vestige`,
  `vestige-mcp-server`). MCP registry publish is held with npm.
- MCP 2026-07-28 stateless core alongside the legacy handshake, and a
  receipt-card app at `ui://vestige/receipt/{id}` (#241).
- Actor provenance on receipts and mutation surfaces (#252 phase A): a
  per-data-dir Ed25519 actor, operator role weights, and transactional
  endorsements. Unbound stores keep the previous behavior.
- `maintain(action=dream_compile)` runs the four-phase dream engine
  review-gated. Conflicts against labile memories open reconsolidation
  plans. Triggered intentions can resurface on recall inside their scope.
- Code memories in recall carry a `codeEvidence` block, and anchor
  verification verdicts persist. `memory_status` views emit diagnostics,
  recommended actions, and honest retention buckets.

### Fixed

- Backfill claims match their evidence (#280): stats text, consolidation
  logs, and CLI strings use the same association-not-cause contract as
  the MCP response.
- `abstain_floor` and `include_superseded` honor the snake_case names the
  schema advertises. The camelCase spellings still work.
- `source_sync` treats GitHub secondary rate limits as rate limits,
  checkpoints each completed page, and names the failing call.
- Linux glibc-2.35 builds on ONNX Runtime 1.28 (#279, reverted in #282,
  re-landed in #285, CI jobs in #288): fastembed 7.1, ort 2.0.0-rc.13,
  reqwest 0.13, usearch 2.26.2. GCC 13 and static libstdc++ leave the
  shipped ELF with an empty dynamic GLIBCXX set.

### Changed

- Lockfile refresh beyond that stack: `sha2` 0.11, `ed25519-dalek` 3,
  `argon2` 0.6, `chacha20poly1305` 0.11, `git2` 0.21, `criterion` 0.8,
  `lru` 0.18, `base64` 0.23, `tower-http` 0.7, and candle/tokenizers
  unified onto the fastembed 7.1 copies.
- Tool dispatch and the search pipeline were split into smaller functions,
  dead helpers were removed, and a 47-case real-binary failure suite now
  drives the shipped binary over stdio.

## [3.1.0] - 2026-09-25

Vestige v3.1.0 is a concurrency and distribution release: the stdio transport
serves requests concurrently with bounded backpressure, the shutdown path no
longer races ONNX Runtime teardown, and the README gains Homebrew and eget
install paths.

### Added

- Concurrent request dispatch over stdio: one slow handler no longer stalls
  every other request on the connection. One writer task owns stdout so JSON
  documents never interleave, backpressure is bounded at every layer
  (in-flight cap, pending cap, writer queue), the post-EOF drain is bounded
  and hands abandoned request ids a -32603, and inline consolidation can no
  longer be triggered twice at once. By @randomnimbus in #268.
- Homebrew (`brew install samvallad33/tap/vestige`) and eget install paths in
  the README (#269).

### Fixed

- Shutdown SIGSEGV: returning from `main` ran libc exit handlers while a
  warm-up task was still inside ONNX Runtime's `CreateSession`, corrupting the
  op-schema registry in 7 of 15 integration runs. The runtime now joins with a
  bound, and when it cannot, the process leaves without running exit-time
  teardown (#268).

### Changed

- README hero renamed to Transaction-Security OS; Operator rituals named in
  the Founding Operator section (#266).
- Benchmark writeups published: The Blast, The Refund, The Autoscale
  (Phase-2 STOP→ALLOW evidence) (#258, #259, #260, #248).
- Release workflow skips binary builds and registry publish for announcement
  tags — `launch-*`, `vestige-*`, `benchmark-*` (#264).
- v3 distribution manifests and installer references aligned (#254).

## [3.0.0] - 2026-09-10

Vestige v3 brings the open-source developer upgrade together: current code
context, expandable recall, automatic memory writes, durable intentions,
Markdown projection, reversible duplicate management, startup feedback,
progressive tool discovery, Linux ARM release support and reusable benchmarks.



- Memory writes now apply automatically by default, with receipts and no Memory
  PR approval wait. Existing opt-in review settings remain configurable in the
  dashboard. Mode changes preserve historical proposals; purge still requires
  explicit confirmation. Invalid settings requests are rejected.


### Fixed — Dashboard replay evidence

- Dashboard deep-reference calls now preserve the supplied run identity and
  persist the returned evidence through the shared trace and receipt recorder.
  Black Box and exact-receipt links resolve to stored evidence. Empty retrieval
  records a trace without inventing a receipt; receipt persistence failures return
  an error. Invalid run identities are rejected before tracing.
- Witness excludes reasoning prose from memory hydration and evidence shards;
  memory IDs in request paths are URL-encoded. Ordered memory paths remain
  inspectable without inventing edges across prose gaps.

### Added — v3 regression qualification

- Storage regressions cover concurrent cascade writers, interrupted journal and
  lifecycle writes, restart/migration replay, purge interaction, and paginated GC.
- Runtime and evaluation tests cover retained-context ownership, long revision
  sequences, failed/timed-out drivers, tampered frozen inputs and invalid charges.
- An isolated browser runner creates and verifies synthetic memories, topology,
  intentions, traces and pending Memory PRs. Browser contracts cover explicit
  selection/actions and persisted replay evidence in the current dashboard.
- CI qualifies the installed Python runtime and real MCP stdio contracts. See
  `docs/V3-VALIDATION.md` for commands and optional dependency boundaries.

### Added — v3 efficiency evaluation and runtime candidate

- Installable Python runtime for explicit transcript ownership, progressive native
  tool selection, retained recall packets and refresh after compaction. It
  serializes OpenAI Responses and Anthropic Messages requests; the caller owns
  provider execution. POSIX MCP transport bounds reads and writes and cleans up
  its owned child on failure.
- Frozen developer evaluation with six development task families, deterministic
  isolated trial order, caller-trusted driver execution, independently executed
  frozen evaluators and whole driver-task timing. Exact usage accounting rejects
  duplicate provider response IDs across arms and retains missing usage/failures.
- Request-charge reconciliation and hashed company reports with task timing,
  declared sample-policy screening and explicit break-even projections. Synthetic
  fixtures qualify the machinery, not product savings; live held-out cost and
  quality measurements remain required.
- Bounded lifecycle, access-log and garbage-collection batches alongside embedding
  repair pages. Lifecycle/GC time budgets are cooperative. Scoped dream pages
  bound pair discovery and preserve newer/unprocessed waking tags. Default full
  consolidation retains its compatibility behavior.

### Fixed — Journaled lifecycle consistency

- Suppression journal schema 34 records exact local before/after state. Schema 35
  journals neighbor effects so repeated cascade sweeps do not compound the same
  operation. Reversal restores local and recorded neighbor state atomically,
  rejecting later changes. Unrecorded historical effects cannot be reconstructed.
- Merge/supersede previews reject stale state and merge undo rejects conflicts.
  Legacy restore stages bounded input before a transactional import, leaving
  embeddings pending. Retain a pre-upgrade database backup for schema rollback.
- Embedding persistence rejects computations made against changed content or an
  outdated active profile before storing them. Peer-index invalidation and
  runtime-independent regression fixtures cover the edit/persistence path.

### Added — Discoverable tool contracts

- Lookup can emit stable evidence packets with `context_packet=true`; explicit
  acknowledgment of a packet still retained in model context avoids resending
  unchanged cards. Changed content/boundaries refresh the packet. Incomplete
  packets cannot be acknowledged. A Python host integration example is included.
- Lookup budgets now include the response envelope and reserve receipt metadata,
  omit whole evidence cards, and keep known dissent groups indivisible.

- `memory_status(view="tools")` derives the installed tool/action inventory from
  `tools/list`; selecting a tool returns its complete schema. Both server prompt
  modes advertise discovery. Public agent instructions use canonical tool names.
- Backfill previews are non-mutating by default and namespace-filtered before
  scan limits; explicit promotion remains available. Graph `never_composed`
  gains a default user namespace and explicit cross-scope selection. Both label
  candidates as hypotheses instead of causal or worldwide-novel findings.
- Recall reason and contradictions honor explicit namespaces. Reasoning validates
  supported filters, labels confidence as heuristic, and budgets whole evidence
  groups including final server metadata.
- Intention checks honor caller-supplied time, snooze boundaries, combined context
  constraints and explicit event keys. Invalid dates/durations/statuses fail;
  parsed absolute time triggers retain their timestamp.

### Fixed — Tool behavior and review boundaries

- Merge apply checks current auto-apply policy and affected project namespaces
  inside its write transaction. Strong similarity alone cannot bypass review.
- Maintenance schemas derive from their handlers; previously hidden export,
  restore, GC, dream and scoring controls are discoverable. Unsupported action
  fields fail explicitly; advertised snake_case GC/scoring fields are honored.
- Ambiguous single-plus-batch ingestion is rejected. Batch outcomes explicitly
  report partial/no-change results and non-atomic behavior.
- Memory edits invalidate embedding state with the content write and report
  pending/available status. Dirty vectors are excluded from direct/bulk reads and
  selected for regeneration even when model and dimensions match. Automatic
  Backfill hooks preserve ingest scope and preview without promotion; composition
  candidates exclude inactive memories. Recall/receipt effects and suppression retry hints
  now reflect durable composition/replay and compounding behavior.
- See `docs/TOOL-CONTRACTS.md` for compatibility and remaining boundaries.

### Added — Code context evidence

- `session_start` and `codebase.get_context` share current, scoped code-memory
  selection and live anchor evidence. Startup includes actionable summaries,
  stable memory IDs, coverage and explicit recheck/unavailable states.
- Context reads require an explicit `repoPath` to verify source; similarly named
  codebases no longer match through a tag prefix. `scope` is available on codebase
  writes/reads and session startup. Partial anchor matches do not imply complete
  verification, and storage failures remain visible.
- `codebase.reanchor` atomically replaces explicitly reviewed source anchors for
  an existing memory ID without changing its content or strength.
- V2 anchors preserve significant whitespace. Legacy hashes stay stored with an
  unverifiable verdict. See `docs/CODE-CONTEXT-EVIDENCE.md` for compatibility and
  rollback details before deploying a binary that writes the new format.
- Startup accounts for its complete serialized response using a labeled byte-based
  token estimate, keeps code summaries with their evidence, and evaluates due time
  intentions even when no context object is provided.

### Fixed — Reason mode says only what it measured

- `recall mode='reason'` used to end its `reasoning` text with "NO
  CONTRADICTIONS DETECTED. Evidence is consistent." whenever no relation had
  been assessed, and an "OVERALL CONFIDENCE" with no statement of where the
  number came from. The text is now assembled sentence by sentence from the
  values in the same response: memories scored, how many spreading activation
  reached, the relations assessed against the primary with their counts, the
  contradiction pairs found, the confidence arithmetic (primary composite, plus
  3 points per evidence memory capped at 20, minus 10 per contradiction pair
  and 20 per claim conflict), the dated span of the evidence, and a closing
  line that says the server assembled it and no model wrote it. When nothing
  was close enough to compare, it says agreement and disagreement are
  unmeasured instead of calling the evidence consistent. The same numbers
  ship as `confidenceBreakdown`, and the tool descriptions say how the text
  is produced. Three tests pin that different evidence yields different text
  and that every number in the text is one of the breakdown values.

### Changed — smart_ingest responses are proportional

- An update decision echoed the full merged memory twice, as `previousContent`
  and `mergePreview`, about 13 KB for one save on a real store, and every
  response carried a 311-byte `tagSuggestionStatus` that said nothing.
  `mergePreview` is now a 240-character preview plus `mergedContentLength`
  (the full text is the memory stored under `nodeId`). `previousContent`
  stays whole on purpose: a merge replaces the old text and nothing else
  keeps a copy, so the response is the only way to recover it.
  `tagSuggestionStatus` ships only when it reports something (a status other
  than complete, a truncation, an ignored tag, a suggestion) or on a
  `previewTagSuggestions` preflight, whose contract includes it. Empty
  suggestion lists, an empty `validity` block and null decision fields are
  dropped. Batch results get the same treatment per item. An e2e test caps a
  create response at 1,900 bytes.

### Changed — tools/list is 18 percent smaller

- 126 schema and tool descriptions were rewritten to say the same thing in
  fewer words, and the batch item schema of `smart_ingest` no longer repeats
  the descriptions of the single-mode fields it mirrors. Measured on the built
  binary: 35,019 bytes to 28,731 (38,474 before 2.8.0). The e2e suite now pins
  a 30,000 byte ceiling so the payload cannot creep back unnoticed. The 20 KB
  target in #212 needs fewer parameters, not shorter prose; the issue stays
  open with the numbers.

### Added — The duplicates page can merge

- `POST /api/duplicates/plan` and `POST /api/duplicates/apply` expose the
  `dedup` tool's plan-then-apply flow to the dashboard, with the same plan ids,
  classification and undo reflog the MCP surface uses. The Duplicates page's
  merge control, disabled since the fake-success button was removed, now
  previews the plan (survivor, absorbed count, matcher verdict, result text),
  applies it on an explicit click, and shows the operation id that
  `dedup undo` reverses. Oversized similarity components stay unmergeable.
  The Live badge now reports the last fetch: Live, Refreshing, or Offline.
  API errors surface the handler's message instead of a bare status line.

### Added — First run says what it is doing

- A fresh install downloads about 130 MB of embedding model and about 150 MB
  of reranker before the first answer, with progress only on stderr, which
  stdio clients hide; the first minute read as a hang. The server now declares
  the MCP `logging` capability and sends `notifications/message` from the
  warm-up tasks: `model_download_started` (with the size) or `model_loading`,
  `embedding_runtime_ready` or `embedding_runtime_unavailable`, and the same
  for the reranker. `logging/setLevel` is accepted. Until the runtime is
  ready, `recall` responses and vector-less `smart_ingest` responses carry a
  `warming` block that names the effect (keyword-only retrieval, saves without
  a vector until back-filled) and where to check readiness, so the agent can
  tell the user instead of guessing. fastembed exposes no download progress
  callback, so there is no byte-level progress; the notifications bracket the
  download honestly.

### Added — Markdown projection

- `project` (MCP tool and `vestige project`) renders the durable subset of a
  scope, decisions, patterns and facts tagged `rule`, `preference` or
  `convention`, currently valid and above a retention floor, into a fenced
  region of a client rule file (`claude-md` for CLAUDE.md or AGENTS.md,
  `memory-md` for an index). Every line ends with the memory id it came from.
  Preview is the default and shows a line diff; `write` needs `confirm=true`,
  replaces only the fence, keeps the rest of the file byte for byte, refuses a
  path outside `root`, and is a no-op when the store has not changed. This is
  the first half of the roadmap's Markdown and rules projection; re-import of
  edits comes separately. `docs/PROJECTION.md` describes it.

### Added — Every tool is driven over stdio in the e2e suite

- The real-binary suite exercised four of the fourteen tools. It now drives
  all fourteen: a happy path and an error path for `session_start`,
  `memory_status` (every view), `dedup`, `graph`, `intention`, `maintain`,
  `codebase`, `backfill`, `receipt` and `source_sync` (error paths only, since
  it has no offline happy path), each with a payload ceiling so a response
  cannot quietly bloat, plus missing-subject error paths for `smart_ingest` and
  `suppress`. A guard test reads the suite and fails when an advertised tool
  has fewer than two calls in it.

### Changed — Dashboard toolchain

- Vite 6.4 to 8.2, `@sveltejs/vite-plugin-svelte` 5 to 7, `@sveltejs/kit` 2.53
  to 2.70, Vitest 4 to 5, Svelte 5.57, svelte-check 4.7, TypeScript 5.9 to 6.0,
  Tailwind 4.3, Playwright 1.63, plus `@types/node` for the Vite config. Kit
  2.70 accepts Vite 8 and TypeScript 6 but not 7, and the Svelte plugin 7
  requires Vite 8, so the set moves together. Check, tests and build are green
  with no source change; the WebGPU graph and Memory Cinema are untouched.

### Added — Linux arm64 release asset

- `vestige-mcp-aarch64-unknown-linux-gnu.tar.gz` joins the release (#240):
  Raspberry Pi 5, Graviton and Ampere hosts no longer build from source. Built
  on GitHub's arm64 runner inside the same Ubuntu 22.04 container as the x86_64
  asset, so the glibc 2.35 floor holds; the same glibc check and the same
  smoke on Ubuntu 22.04 and Debian 12 arm64 images gate it, in CI on every pull
  request and in the release workflow. ort-sys ships an ONNX Runtime prebuilt
  for the target, so embeddings work unchanged. `npm install -g
  vestige-mcp-server` on arm64 Linux now downloads it.
- The aarch64 ONNX Runtime archive imports `__isoc23_strtol`, `__isoc23_strtoll`
  and `__isoc23_strtoull` (glibc 2.38) and `__cxa_call_terminate` (GCC 13
  libstdc++), none of which the Ubuntu 22.04 release container has, so the
  first arm64 build failed at link time. The x86_64 archive imports neither,
  which is why the x86_64 job never saw it. `crates/vestige-mcp/src/glibc_compat.rs`
  now defines the four symbols in each binary root, forwarding the C23 string
  parsers to the classic glibc entry points and terminating on
  `__cxa_call_terminate` the way libsupc++ does; the linker resolves the
  archive against them and no `GLIBC_2.38` or `CXXABI_1.3.15` version need is
  emitted. Unit tests cover the forwarding, the `endptr` contract and that the
  terminate shim dies from SIGABRT.

### Added — Benchmarks

- MemoryArena preregistration (#242). `docs/benchmarks/MEMORYARENA-PREREGISTRATION.md`
  fixes the protocol before any run: the two formal-reasoning families, five
  arms that all run every time (a no-memory floor, upstream's BM25 and
  embedding RAG, upstream's long-context baseline, Vestige), Progress Score as
  the primary metric, and a paired exact sign test against BM25 as the only
  decision rule. `benchmarks/memoryarena/` ships the adapter that presents a
  live `vestige-mcp` to upstream's memory interface (one shared server, one
  scope per task, an embedding-readiness guard so a keyword-only fallback can
  never be measured by accident, a JSONL sidecar with byte counts for the
  blob-size confound), an installer that patches a pinned MemoryArena clone,
  the run configs, a smoke test against the real binary, and the analysis
  script. No number exists yet; the run is the next step.

### Fixed — CI

- The Observatory privacy test built file paths from `import.meta.url` with
  `.pathname`, which on Windows yields `/D:/...` and then `D:\D:\...` after
  `join()`. It failed the v2.8.0 Windows release build, the first time the
  dashboard suite had run on Windows. It now uses `fileURLToPath`, and the CI
  Windows job runs the dashboard check, test and build before the MSVC compile,
  the same steps as release.yml, so the next such break shows up on the pull
  request instead of on the release.
- The Android CI job reuses a cached `cargo-ndk` instead of failing on
  `cargo install` when the cargo cache is warm.

## [2.8.0] - 2026-09-05 — "Strong memories stay whole"

The release the Sep 4 deep audit asked for. The ingest gate stops merging new
notes into strong memories (the "weld" class behind two incidents this month),
failures push back on what was just retrieved, and every MCP tool now carries
honest behaviour hints on a leaner surface. Around that: the Memory PR
quarantine decides by subject instead of by word, usearch 2.26 and Rust 1.98.1
land with Windows and Android compiled in CI for the first time, libgit2's four
CVEs are closed, and the hardening pass from Aaron Garcia's independent audit
of v2.7.0 ships in full.

### Security

- libgit2 1.9.7 (`libgit2-sys` 0.18.3+1.9.2 to 0.18.8+1.9.7). libgit2 1.9.5
  fixed CVE-2026-53584 (submodule path escape), CVE-2026-53585 (unbounded
  allocation from a delta size header), CVE-2026-53586 (authentication callback
  host confusion) and CVE-2026-53587; 1.9.7 followed. Vestige builds `git2`
  with vendored OpenSSL, so the fix ships inside every release binary.

### Fixed — The ingest gate now honours memory strength

- `smart_ingest` computed whether the closest existing memory was strong
  (retrieval strength above 0.85) and never read it, so a confirmed,
  high-strength record could be appended to by any similar note, the same
  way a weak one could. That is the "weld" class behind the Sep 2 and Sep 4
  incidents. Yang, Duncan and Barense (2026) found prediction-error updating
  intrudes new material into weak memories only, never strong ones, with
  memory age irrelevant. The gate now stores a similar note as its own memory
  and links it to the strong one instead of merging into it
  (`CreateReason::ProtectedStrongMemory`, on by default through
  `PredictionErrorConfig::protect_strong_memories`). Near-identical content
  still reinforces, because reinforcing never touches content.

### Added — Failures push back on what was just retrieved

- Post-retrieval failure feedback (Heinbockel, Leicht, Wagner and Schwabe,
  eLife 2025). When a memory that reads as a failure is ingested, the memories
  retrieved in the previous thirty minutes of receipts lose retrieval strength
  in proportion to their rank in those receipts, at most 0.10 each, never
  below the floor, same scope only, once per failure and memory. Every delta
  is written to the new `failure_feedback` ledger (migration V33) and
  `revert_failure_feedback` undoes it exactly. This is the first mechanism by
  which a wrong memory leaves the top of recall without anyone demoting it by
  hand. Opt-in for this release: set
  `VESTIGE_FAILURE_FEEDBACK=1`. It demotes memories on its own, so it becomes
  the default only once real-store data shows the demotions land on the right
  ones.
- Retroactive Salience Backfill now also runs live, through the same pipeline
  and receipts as the `backfill` tool, the moment a failure is ingested. The
  paper it is ported from (Zaki et al., Nature 2025) found offline
  co-reactivation linking stronger during wake than sleep, so leaving it to the
  consolidation pass alone was the weaker schedule. Same kill switch as the
  consolidation auto-fire, `VESTIGE_BACKFILL_AUTOFIRE=0`. Results of both hooks
  are returned under `failureHooks` in the ingest response.
### Changed — MCP surface

- Every advertised tool now carries a `title` and all four MCP behaviour hints
  (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`),
  serialised explicitly so clients never fall back on the spec defaults that
  assume the worst. `recall`, `receipt`, `memory_status`, and `session_start`
  are read-only (they record receipts and access statistics, never memory
  content); `memory`, `intention`, `maintain`, and `dedup` are destructive;
  only `source_sync` reaches outside the local store. `graph` stays writable
  because `label` records an outcome. A unit test pins the exact sets and the
  e2e suite checks the wire shape.
- 45 tool and property descriptions were rewritten to say the same thing in
  fewer words (3,710 bytes removed), and `codebase` now advertises its
  `verify` action. With the hints added, `tools/list` went from 38,474 to
  35,019 bytes. The rest of the weight is schema structure and is tracked as
  its own issue.
- `recall` with `detail_level: "brief"` now returns `receiptId` without the
  full receipt and without the `contextReinstatement` block. The receipt is
  persisted and one `receipt` call away. Default and full responses are
  unchanged.

### Fixed — Memory PR gate

- A single sensitive word deep inside a long note no longer quarantines the
  write. The `sensitive_topic` signal fires when a tag names the topic, a
  credential-shaped value sits in the content, the write is short (60 words
  or fewer), the topic leads the text (first 12 words), or two distinct
  topics appear. On the real store the incidental case produced most holds:
  ordinary engineering notes that mentioned "token" or "identity" once were
  held for review and their authors had to come back for them. Five tests
  cover the branches, including a fake token fixture checked against the
  secret scanner. `docs/CONFIGURATION.md` states the rule.
### Added — Android (Termux) build profile

- The no-embeddings configuration (`--no-default-features --features
  connectors,cloud-sync`) is now a first-class build (#145). It is the
  configuration Termux users build from source, and the first time it was
  checked it carried eight dead-code warnings behind `cfg` gates the default
  build never sees. Each item is now gated to match its callers, and a new CI
  job (`no-embeddings-build`) runs clippy with warnings as errors plus the core
  and server test suites in that configuration, so it cannot rot again.
- CI cross-compiles that profile for `aarch64-linux-android` with cargo-ndk
  (`android-build`, API 24, static C++ runtime) and fails if the binary links
  anything beyond bionic's libc, libm, libdl, and liblog. The artifact it
  uploads is the binary a Termux user runs, so a phone can test a pull request
  before a release exists.
- `codebase-git` feature, on by default. libgit2 (with OpenSSL and libssh2) is
  now optional; a build without it keeps the whole `codebase` tool and answers
  git-history questions with "git history is not available in this build"
  instead of failing to compile. The git data types moved to a shared module so
  both variants expose the same API.
- Honest status in builds without an embedding runtime: `vestige-cli health`
  says "not compiled into this build" instead of "Not Ready", `memory_status`
  and the dashboard report `embeddingBackend`, and `smart_ingest` responses
  carry `"dedup": "unavailable in this build"` when the prediction-error gate
  is compiled out.
- `docs/INSTALL-TERMUX.md`: the from-source recipe for Android.
### Changed — Dependencies

- usearch `=2.23.0` is unpinned to `2.26`. The MSVC compile break that forced
  the pin (2.24.0 referenced the POSIX `MAP_FAILED` macro, unum-cloud/usearch#746)
  was fixed upstream in April 2026, and the `fp16lib` feature that 2.23.0 needed
  no longer exists: 2.26 carries its own scalar fp16 conversion and its headers
  have no `#warning` directive, so the MSVC fatal-error path that made `fp16lib`
  load-bearing is gone. Default features stay off so release binaries do not
  ship NumKong's AVX2/FMA dispatch kernels (#71). No re-embedding is needed.
- CI now compiles the default feature set on Windows MSVC (`windows-msvc-build`)
  on every pull request and on `main`. Until now Windows was compiled only when a
  release tag was cut, which is how an MSVC-only break could ship (#93).
### Changed — Toolchain and dependencies

- The pinned Rust is 1.98.1 (from 1.97.1), the version Termux ships for
  Android, so contributors building from source on a phone (#145) compile with
  the same compiler CI does. The lints 1.98 adds under `-D warnings`
  (`chunks_exact_to_as_chunks`, `drain_collect`, `useless_format`) are fixed at
  their eleven sites; `slice::as_chunks` has been stable since 1.88, so
  `rust-version = "1.91"` still holds.
- `cargo update` within semver: tokio 1.53, rustls 0.23.43, axum 0.8.9, hyper
  1.11, serde 1.0.229, openssl-src 3.6.3, libgit2-sys 1.9.7 (the CVE fix from
  #207), and roughly two hundred transitive crates. ONNX Runtime (`ort`
  2.0.0-rc.11) and fastembed 5.13.2 are deliberately held back: `cargo update`
  moves them to rc.13 and 5.17 together, which changes the runtime that gets
  downloaded at build time and is its own upgrade (#214).

### Fixed — Test isolation

- `cargo test -p vestige-core --lib vector` no longer fails three `peer_*`
  tests on every run. `with_vector_search_disabled` set
  `VESTIGE_DISABLE_VECTOR_SEARCH` in the process environment, so every other
  test thread building a `Storage` in that window silently got no vector index;
  the full suite passed only by scheduling luck. Both env-gated test helpers
  (vector search and `VESTIGE_AUTO_CONSOLIDATE_MERGE`) now pin a thread-local
  override that the gates read in test builds, `ENV_LOCK` is gone, and two
  tests assert that a sibling thread never sees the override.
- The vector-search gate and its "why is it off" report now parse the
  variable the same way. `VESTIGE_DISABLE_VECTOR_SEARCH=0` leaves the index on
  and is reported as on; before, any value made the report say disabled while
  the index stayed on.
The remaining sections are the hardening pass driven by Aaron Garcia's
(@aaronukgarcia) independent audit of v2.7.0, verified finding by finding against `main` before anything changed.
Confirmed items are fixed below; the audit's migration-idempotence and WAL
starvation findings did not reproduce (every migration already runs inside one
IMMEDIATE transaction with its own version bump, and `wal_autocheckpoint` is
on), so those got regression tests and a checkpoint hook rather than rewrites.

### Fixed — Vector index

- A long-lived MCP server process now sees exactly the vectors its sibling
  processes wrote (#181). The refresh that shipped in 2.7.0 noticed that
  *something* had changed (`PRAGMA data_version`) but then re-read every
  vector row for the active profile on every external commit, and it skipped
  any id already in its index, so a peer re-embedding an existing memory left
  a stale vector behind until restart. Migration V32 adds `vector_journal`, an
  append-only, trigger-fed record of every insert, update and delete on
  `embedding_profile_vectors`, keyed by an AUTOINCREMENT sequence that is
  allocated inside the writer's transaction and never reused. The refresh reads
  only the rows past its watermark, replaces re-embedded vectors, and drops
  purged ones; a process whose watermark has fallen behind the pruned journal
  reconciles against the table instead of trusting it. The journal holds ids
  only. Six tests cover it, including two stores open on one file, and each
  guard was negative-tested by reintroducing the defect it prevents.

### Fixed — Concurrency

- `purge_node` released its SQLite writer guard only after touching the
  vector-index lock, while `activate_embedding_profile` takes those two locks
  in the opposite order. A purge racing a profile activation could deadlock
  the process with no timeout. The writer is now dropped before the index is
  touched, matching every other combined lock site, and a threaded regression
  test races the two paths under a 30 s watchdog.
- The `dream` tool and the dashboard `POST /api/dream` held the shared
  `CognitiveEngine` mutex across the whole synchronous O(n²) pairwise scan, so
  one dream stalled every other tool that takes that lock (`explore`,
  `predict`, `session_context`, `memory_unified`, `autopilot`, and more) for
  the duration. The dreamer is now snapshotted under a short lock (its state is
  `Arc`-shared, so the engine still records the run) and the scan runs on the
  blocking pool. `MemoryDreamer` gained `Clone` and synchronous
  `*_blocking` entry points; the async wrappers are unchanged.
- Every writer transaction now begins `IMMEDIATE`. A `DEFERRED` transaction
  that reads before it writes can fail with `SQLITE_BUSY_SNAPSHOT` when another
  process (the CLI beside the MCP server) commits in between, and SQLite does
  not consult `busy_timeout` for that upgrade. `BEGIN IMMEDIATE` takes the
  write lock up front, where the 5 s busy timeout applies, and SQLite then
  guarantees no `SQLITE_BUSY` until `COMMIT`. A source-policy test keeps it
  that way, across every storage module rather than one file: the first
  version of that lint read `sqlite.rs` alone, and two writers sat in its
  blind spot. The open-time foreign-key repair (`repair_cascade_orphans`) read
  `PRAGMA foreign_key_list` and then `DELETE`d inside one `unchecked`
  DEFERRED transaction, so a CLI writing beside the server could fail the
  store open; the memory-PR decide path in `trace_store` opened DEFERRED and
  skipped the retry helper. Both go through `begin_write_transaction` now, and
  the lint reports the offending file and line.

- The cross-encoder reranker (Jina v1 Turbo, ~150MB) was loaded under the
  shared `CognitiveEngine` mutex, one second after every startup. The load is
  synchronous: it downloads the model on a fresh install and reads it from
  disk on every later start. So the same lock the `dream` finding was about
  was held for the length of a 150MB download, stalling `explore`, `predict`,
  `session_context`, `memory_unified` and the rest, unconditionally rather
  than on demand, and it blocked a tokio worker thread while it ran. The load
  is now a `Reranker::load_cross_encoder` associated function that runs on the
  blocking pool holding nothing; the lock is taken only to install the result.
- The HTTP transport held the global `sessions` write lock across
  `handle_request().await` while answering `initialize`, so every other client
  on the multi-agent transport queued behind one client's handshake. The slot
  is now reserved under one write-lock acquisition (the `MAX_SESSIONS` check
  and the insert still cannot race), the lock is released, and the request is
  handled with no global lock held. A handshake that produces no usable
  protocol version releases its reservation instead of leaking a session.

### Fixed — Determinism and honest claims

- The Observatory brain print (`vb1-…`) folded `dueForReview` into the hashed
  shape payload and into the `review-pressure` trait. That count is
  `next_review <= now`, so an untouched store re-keyed every time a card
  crossed its due date, breaking "same store twice, identical print". Only
  stored shape is hashed now; vector lane 2 is reserved (always 0). Existing
  prints re-key exactly once.
- The salience-rescue walk without a receipt announced `root cause found`
  with a receipt-shaped line, while the receipt-backed walk said
  `candidate cause found`. Both now say `candidate cause found`, and the
  heuristic verdict's provenance line reads `heuristic, no receipt`. Nothing in
  the field asserts a root cause automatically.
- `ObservatoryStage` now defaults to `chrome="none"`. The `'full'` overlays
  render real memory labels and the export/capture paths mount this component,
  so a future mount that forgets the prop can no longer start exporting labels
  by accident; opt in to `'full'` explicitly (both routes already did).
- Loop-export comments no longer promise a "byte-identical" clip. The rendered
  frames are pixel-identical across machines; the H.264 bytes depend on the
  encoder.

### Fixed — Silent fallbacks now speak

- `schema_version` is validated before any migration decision: a non-integer,
  negative, or missing version on a populated database fails closed with a
  message that names the corrupted row instead of replaying early `ALTER`
  migrations into a `duplicate column` loop, and a store newer than the binary
  logs a warning instead of nothing.
- Vector-index rebuilds and vector loads count and log the rows they skip
  instead of dropping unreadable or undecodable embeddings silently. That
  includes the legacy `node_embeddings` mirror inside `get_all_embeddings`,
  which is the branch a store still on the legacy profile actually takes, and
  which kept dropping rows silently while the profile-table half above it
  logged; one summary line now covers both sources.
- `review_mode.json` with an unknown mode (a typo for `fast`, say) now logs a
  warning naming the accepted labels instead of silently running risk-gated.
  `ReviewMode::try_from_label` is the strict parser behind it.
- `vestige.toml` larger than 1 MiB is ignored with a warning instead of being
  read into memory on every startup.

### Fixed — Second pass: every remaining audit item, reproduced or not

- Every `ALTER TABLE ... ADD COLUMN` in every migration now runs through the
  idempotent `add_column_if_missing` guard, whatever version it belongs to
  (the runner splits them out of the migration body and applies the rest as
  one batch). The per-migration transaction already made crash replay clean;
  this additionally absorbs a database whose columns were added by an older
  runner or a pre-release build. A test half-applies every column-adding
  migration and proves the replay succeeds.
- V28's manifest count is authoritative on replay (`INSERT OR IGNORE` kept a
  row a pre-release build wrote), and the legacy repair pass reconciles a
  stale `vector_count` on open even when no vector needs repair.
- `schema_version` with more than one row logs a warning instead of silently
  taking `MAX()`.
- Writer transactions go through one helper: `BEGIN IMMEDIATE`, then three
  logged retries (100/200/400 ms) on `BUSY`/`LOCKED` past the busy timeout.
- Every remaining `filter_map(|r| r.ok())` on a SQLite row stream logs the
  row it skipped and the operation that skipped it (15 sites).
- `purge_node_in_transaction` now fails closed. Its three reference sweeps
  (`insights.source_memories`, `memory_receipts.payload`, `agent_traces.
  payload`) selected the rows that still name the memory being erased and then
  dropped any unreadable one with `filter_map(|row| row.ok())`, so a row the
  scrub could not read kept its reference while the caller was told the purge
  succeeded. On an erasure path that is the one failure that must never be
  silent, so an unreadable row now aborts the whole purge and the transaction
  rolls back with nothing half-scrubbed. A payload that parses as neither a
  `Receipt` nor a `MemoryTraceEvent` still falls through to the raw-text
  sweeps, but says so in the log instead of vanishing. Regression test seeds
  an insight whose TEXT primary key holds a BLOB: on the old code the purge
  returned `Ok`, on the fix it refuses and leaves the memory intact.
- `MemoryStoreSend::insert` indexes a supplied embedding under the active
  profile (vector table, `has_embedding`, in-memory index, legacy mirror) or
  fails loudly; it can no longer accept a vector and leave the memory
  unsearchable. The persistence is shared with the embedder path.
- The secret scanner has a work budget: 16 MiB scanned (the tail is logged,
  never silently skipped) and at most 64 distinct findings per kind.
- `OrdinalDirectory` exhaustion is a graceful limit: `ensure` returns `None`
  and the reality index counts the unindexed memory instead of panicking.
- The MCP server runs a `PASSIVE` WAL checkpoint every 60 s and warns when
  the WAL stays large afterwards, and sweeps expired agent traces at startup
  as well as during consolidation.
- Dashboard WebSocket subscribers that lag receive an explicit
  `EventsDropped { missed }` event instead of resuming mid-stream, the
  closed-channel case ends the socket cleanly, and the broadcast buffer grew
  from 1024 to 4096 events. The client logs the gap.
- Observatory pick readback runs inside `try/finally` (the staging buffer is
  destroyed on every exit), rapid clicks share one in-flight readback, the
  stage disposes its `NodeRenderer` on unmount and before a re-create, and a
  disposed renderer ignores late results.
- The WebGPU engine recovers from `device.lost`: it releases device-bound
  state and re-acquires the device with exponential backoff (0.5 s to 8 s,
  five attempts), reporting a `recovering` status; the canvas re-fires
  `onready` so the stage re-registers and re-uploads. After the last attempt
  it stays in `error` with the original reason.
- Regression tests pin the stage's `chrome` default to `'none'` and forbid
  any route from mounting it with `chrome="full"`.
- Every writer transaction in the storage layer now goes through
  `begin_write_transaction`, not just the ones in `sqlite.rs`. Thirteen
  writers in `synaptic_store`, `replay_store` and `attestation_store` began
  `IMMEDIATE` by hand, which is correct but silent: they took the write lock
  up front and then gave up on the first refusal past the 5 s busy timeout
  with nothing in the log to say a writer had lost a race. The policy lint now
  enforces the DEFERRED rule across nine storage modules and the
  helper-routing rule across five.
- The dashboard event-channel capacity is defined once. The MCP binary and
  `vestige-cli serve` each hardcoded `4096` beside `EVENT_CHANNEL_CAPACITY`,
  so tuning the constant would have silently left two servers on the old
  value.

### Added

- The consolidation cycle ends with a `PASSIVE` WAL checkpoint, so long
  uptimes fold the `.wal` back into the main file between busy periods.
- Migration regression test: applying every migration twice must apply nothing
  the second time and leave `sqlite_master` identical.
- Device-loss recovery is covered by behaviour tests, not just its delay
  table: the loop reports a numbered `recovering` status per attempt, stops at
  the first successful re-acquire, keeps the original reason in the terminal
  `error`, refuses to re-acquire or paint an error once the engine is
  disposed, and runs one loop at a time when `device.lost` fires twice.

### Fixed — MCP conformance

- `server/discover` now answers with the `DiscoverResult` shape the 2026-07-28
  schema defines (`supportedVersions`, `resultType`, `cacheScope`, `ttlMs`,
  identity under `_meta`) instead of a home-grown `protocolVersions` object. A
  conforming client could not read our supported revisions from the old answer,
  concluded the server offered none, and tested the newest revision anyway,
  which is exactly what the reporter's harness did in #175. Vestige still does
  not advertise 2026-07-28. `resources/templates/list` returns an empty list
  instead of method-not-found, and an unrecognised pagination cursor on any list
  method is rejected with `-32602` instead of being answered with page one.

## [2.7.1] - 2026-09-02 — "The first cloud write is never unconditional"

### Fixed — Managed Continuity first upload

- The cloud-sync client now sends `If-None-Match: *` when its initial read
  proves that no remote archive exists. The hosted service has always required
  an explicit create-only or ETag-matched write, so released 2.7.0 clients
  received `428 Precondition Required` on their first encrypted upload.
- Existing archives continue to update with `If-Match: <etag>`. The client
  never sends both conditions, and a concurrent create or stale update remains
  a fail-closed `412` conflict instead of an overwrite.
- The conditional-write regression fixture now records both headers and proves
  the create, update, and conflict branches independently.

### Fixed — Dashboard route arrivals

- Observatory organs now receive a visible, data-driven arrival surge instead
  of reading as static prints, while capture and export remain deterministic.
- Duplicate in-canvas shortcut and pause chrome no longer overprints route
  content; the DOM dock and native motion control remain the accessible UI.
- Empty first-frame timeline, contradiction, and duplicate draws are guarded,
  eliminating zero-instance WebGPU console noise.

### Verification

- The repository cloud-sync lane passes all 18 encryption, transport,
  conditional-write, downgrade, redaction, and conflict tests.
- A production acceptance used two distinct device credentials and one shared
  local encryption key: Device A created the encrypted archive, Device B pulled
  and merged it, and exact recall resolved from Device B. Authenticated
  readback was a `VSTGENC1` envelope whose ETag matched its ciphertext hash;
  neither the acceptance content nor its identifier appeared in server bytes.

## [2.7.0] - 2026-09-01 — "Share your brain, not your memories"

The dashboard becomes VestigeOS: a living WebGPU observatory of your memory,
a share loop that lets you show the world the shape of your store without
exposing a single memory, and the first native HTTP and receipt surface for
Retroactive Salience Backfill. 501 files, five transformation phases, every
one of them gated.

### Added — The share loop (zero memory text, by construction)

- **Deterministic loop export.** One tap renders the Observatory's full
  720-frame, 12-second loop offline, frame by frame, straight into a
  hardware-encoded mp4 (Mediabunny over WebCodecs). It is not a screen
  recording: the loop clock is a pure function of the frame index, so every
  machine exports the byte-identical clip of the same loop. A slow laptop
  takes longer; it never drops a frame.
- **Brain print.** A `vb1-…` signature hashed (FNV-1a) from your store's
  shape only: counts, type mix, retention buckets, edge density. Same store,
  same print, every time; two stores never collide. It seeds the Observatory,
  names your exported clips, and gives you a permalink that carries structure
  and nothing else.
- **Wrapped card and `?brain=` permalinks.** A shareable card drawn from the
  shape vector and trait chips, and a permalink that reconstructs the same
  field on someone else's machine with no backend and no memory content.
- **Receipts replay clip preset.** A loop-export preset focused on the
  recall-path demo with receipt ids: watch your agent's memory decide.

### Added — Native Backfill receipts and the HTTP surface

- `ReceiptEvidence::Backfill` joins the unified evidence stream with a
  stable schema URI, `schema_version`, and an explicit candidate-only claim
  boundary. Fail-closed: a backfill renders only when the receipt carries a
  complete, ordered `path_ids`; nothing is inferred by the renderer.
- `POST /api/backfill` runs the full trace pipeline (record call, execute,
  record result, save receipt), clamps inputs, and the Black Box salience
  rescue is wired to it live. The `backfill_candidate` evidence edge is now
  always persisted, idempotently, even in dry-run previews; promotion is
  gated on the edge existing, so a receipt can never claim an edge the graph
  does not hold.
- Receipt attestation covers the new evidence kind: the redaction-safe
  binding gains a `Backfill` variant and the attested memory set includes
  the failure id, path ids, and candidate ids.

### Changed — VestigeOS: one registry, breathing everywhere

- `os-routes.ts` is the single route registry; dock, rail, palette, and
  mobile navigation all derive from it. Explore absorbed Activation as a
  Walk/Spread physics toggle (Spread runs a real edge-weighted BFS over the
  graph); Stats absorbed the dream ritual; patterns, importance, schedule,
  activation, and settings are hidden from navigation.
- Ambient time is monotonic live and wrapped only in capture and export, so
  the 12-second loop no longer snaps at the seam. AmbientField living base
  coats sit under the DOM organs, fed by real vitals.
- A camera rig, hover states, pick receipts, and wired pickers: clicking a
  memory in the Observatory field lands on that memory in `/memories` via a
  real `?memory=` deep link.
- Route event pulses, feed jumps, timeline audit, memory state chips and
  legend, an error page, and the de-violet: the legacy silent `#8b5cf6` is
  gone, replaced by fossil cyan, per the palette doctrine.

### Fixed — Truth

- The websocket store no longer reports zeros while disconnected, and no
  longer hardcodes a dev port (a 5173-only branch had silently killed the
  live layer on every other port).
- Memory PR diffs render before/after instead of asking you to approve blind.
- Roughly 17,400 lines of dead dashboard code removed (the old Graph3D stack,
  orphaned components, a dead reasoning GPU pipeline).

### Verification

- `cargo test --workspace`: 1,961 passed, 0 failed; `clippy -D warnings`
  clean; svelte-check 0 errors across 1,001 files; vitest 826/826; production
  build clean; live-verified against a seeded demo store: `/api/backfill`
  returns real receipts with `path_ids`, the brain print is deterministic,
  the export produces a playable mp4.

## [2.6.1] - 2026-09-01 — "1.x stores open again"

### Fixed — 1.x stores open again after upgrading (#191)

A store created on Vestige 1.x holds raw 768-dimension Nomic vectors. The
2.x migration registered it under the 256-dimension legacy profile, so the
strict dimension check aborted storage init and the MCP connection closed at
session start. Reported with a full diagnosis, a rehearsed workaround, and
fix directions by @aaronukgarcia in #191 and the field report in #190.

- Legacy-profile vectors whose width disagrees with the profile are now
  repaired on open: Matryoshka-truncated to the declared dimension and
  L2-renormalized in place, no model or network needed, memories untouched.
  Undersized vectors are dropped for the background backfill to regenerate.
  Scoped strictly to the legacy profile; a mismatch on a pinned profile stays
  a hard error.
- New `vestige-cli upgrade --dry-run`: copies the store (with WAL/SHM) to a
  temp directory, reports what the strict checks see on disk, runs every
  migration against the copy, and leaves the original untouched.
- `vestige-cli health` no longer prints "Embedding Service: Not Ready" as if
  it were a store verdict; the CLI never starts the embedder, and it now says
  so. `consolidate` explains 0 generated embeddings the same way.
- `embeddings install` on the released Nomic profile now explains that Nomic
  needs no install, that legacy stores are repaired on open, and where the
  legal `migrate` targets are listed, instead of a bare refusal.

### Added — `state` node type that expires by default

"Current state" memories (version numbers, progress percentages,
inventories) are the rot class that pollutes recall worst: they stay true in
the store long after they stopped being true in the world. `smart_ingest`
now accepts `node_type: "state"`, which sets `validUntil` to
`VESTIGE_STATE_TTL_DAYS` (default 30, `0` disables) after ingest unless the
caller gives one. Once expired, recall down-ranks the memory to the bottom
of results and marks it `currentlyValid: false` (it stays retrievable for
audit through `validAt`), so stale state stops polluting the top of recall
on its own instead of by discipline. Requested by @aaronukgarcia after seven
months of enforcing the same rule by hand (#182, #190).

## [2.6.0] - 2026-08-30 — "Nothing deletes your memories except you"

### Fixed — Consolidation can no longer delete your memories

The background consolidation cycle contained two paths that could destroy
memories unattended. Both are gone or opt-in now, because forgetting in
Vestige means down-ranking, and destruction is reserved for explicit,
previewable commands.

The serious one was a "retention target" garbage collector: whenever average
retention slipped below a target, it hard-deleted every memory below 0.3
retention older than 30 days. It looked harmless for months only because
decay was broken (see below) so nothing ever sank that low. The day decay
came back to life, it silently destroyed 23 real memories from a live
2,929-memory store in one cycle — no line in the output, no reason in the
tombstone, and no exemption for pinned memories. Consolidation now reports
how many low-retention memories exist and deletes nothing; the explicit
`maintain {action:"gc"}` command (dry-run by default) is the only collector,
and it now refuses to touch protected memories no matter how decayed.

The second was the near-duplicate auto-merge from #142: it folds weaker
copies into a keeper and hard-deletes them, and it was on by default with a
fail-open gate (a typo in the env var still destroyed data). It is opt-in
now (`VESTIGE_AUTO_CONSOLIDATE_MERGE=1`), the gate fails closed, and when
enabled it only deletes a weak node after the keeper verifiably absorbed its
content — the previous code discarded that failure and deleted anyway. The
`dedup` tool remains the previewable, reversible path.

If you run a store that predates this release: memories already collected by
the old GC are recorded as content-free tombstones and cannot be recovered
from the store itself. Check your backups directory; the daily backup from
before your first post-decay-fix consolidation contains them.

### Fixed — Forgetting works again (the two dead accessibility states)

The four-state accessibility model (Active, Dormant, Silent, Unavailable) was
measured running as a two-state one: across a real 2,929-memory store,
retention never fell below 0.61, so Silent and Unavailable could not fire and
memories sat 217 days untouched without decaying into them.

The root cause was not the forgetting curve. The decay exponent is
personalized by an optimizer trained on the access log, and an agent memory
store's access log is success-dominated by construction: almost every event
says "remembered", almost none say "forgot". Given that data, the best fit is
"nothing is ever forgotten", and the fit collapsed into the optimizer's 0.01
lower bound and stayed there for a month. Decay ran on schedule, on every
node, and wrote values indistinguishable from no decay. Under the same
formula with the default exponent, 244 of the 404 oldest untouched memories
should have been Silent on the day this was measured.

Three repairs, each with a regression test:

- The optimizer refuses to fit without real forgetting evidence (at least 5
  failed-recall events). Success-only history is insufficient evidence, not
  proof of immortal memory.
- The fit is floored at 0.08, roughly half the FSRS-6 default. The old 0.01
  bound was a numeric convenience, not a forgetting curve any human has.
- Suppression now counts as the forgetting signal it is. It was being fed to
  the optimizer as a successful recall. Training also uses the most recent
  1,000 events instead of the oldest (the old window slid under the 90-day
  log pruning, which is why the fit swung between 0.0104 and 0.137 with no
  behavior change).

Also repaired: five memories had escaped the stability ceiling entirely (one
at 1.4e24 days) because the per-review sentiment boost compounded unclamped.
The boost is clamped now, and consolidation clamps existing outliers back.

### Added — Granite embedding profile (32k context, multilingual)

New built-in profile `granite-311m-multilingual-r2-256`:
ibm-granite/granite-embedding-311m-multilingual-r2 (Apache-2.0), ModernBERT,
32,768-token context — four times the Nomic profiles — with the official
Matryoshka truncation to the existing 256d storage, so switching profiles
reuses the vector store as-is via the reversible migration machinery. No
query or document prefixes; CLS pooling, verified from the pinned revision's
own pooling config.

The model is not in fastembed's catalogue, so it runs through the
user-defined ONNX path from an explicitly installed artifact directory,
hash-verified file by file against digests pinned in the profile (the same
no-network-at-attach contract as the Qwen profiles). Install, attach, and
migrate all flow through the existing `vestige embeddings` commands.

Honest claim boundary, recorded here on purpose: Granite beats
EmbeddingGemma-300m 65.2 vs 62.5 on MMTEB Multilingual Retrieval in its
paper, plus the context advantage. There is no same-source benchmark against
Nomic, so no number versus Nomic is claimed.

### Added — Rank-native fusion, opt-in

The retrieval pipeline's post-stages (temporal, accessibility, context,
utility) have folded into the score as stacked multipliers. With
`rank_native_fusion: true` (or `VESTIGE_RANK_NATIVE_FUSION=1`) they now join
as ranked lists via weighted reciprocal-rank fusion instead — the same
mechanism, and the same k=60, as the core keyword/semantic fusion. Signals
advise (a single signal cannot overturn adjacent base relevance) and
accumulate (agreeing signals can genuinely reorder). Suppression and
retrieval-competition penalties stay penalties in both modes.

Off by default until it beats the multiplicative path on the MemConflict
harness. The response reports `fusionMode` when it is active.

### Added — Staleness prediction for code memories

`codebase verify` now learns from its own sweeps. Every anchored verdict is
one observation about how long code memories survive before drifting (stale
= event, fresh = right-censored), and a Kaplan-Meier estimator over those
observations attaches a `predictedStaleProbability` to the memories
verification cannot reach. Backcalculation in the Brookmeyer & Gail sense:
rot is only ever observed at verification time, and the onset distribution
is inferred from the lags.

It refuses to predict without evidence — at least 12 anchored verdicts
including 4 observed drift events, and a fresh-only history fits nothing
(the mirror of the optimizer lesson above). A prediction is a probability
shown next to the memory, never an action taken on it.

## [2.5.0] - 2026-08-30 — "Corrections stick"

Telling Vestige it was wrong now works.

Until this release, saving a correction could do the opposite of what you
asked. A correction is worded almost identically to the thing it corrects, so
the write path read it as a repeat, threw it away, and made the wrong memory
stronger. This release fixes that, adds a benchmark so retrieval claims are
measured instead of argued, and picks up a SQLite security fix.

### Fixed — A correction no longer strengthens the claim it corrects

Contradiction detection existed twice in the codebase, and the two copies had
drifted apart.

The retrieval side could spot a conflict properly. The write side could not.
It only noticed a conflict when the incoming memory carried the negative word,
and it had no idea what to do with opposites or with two different values for
the same fact.

The write side is the one that decides whether your memory gets stored at all,
so the weaker copy was the one guarding the door. Protecting a memory during
search does not help if it was already discarded on the way in.

Measured against the real binary, every one of these was read as agreement,
and each one reinforced the claim it contradicted:

| You saved | Over the stored | Similarity |
|---|---|---|
| "Always use prompt diversity" | "Never use prompt diversity" | 0.965 |
| "prompt diversity improves accuracy" | "prompt diversity hurts accuracy" | 0.962 |
| "runs PostgreSQL 16" | "runs PostgreSQL 14" | 0.940 |
| "holds a Master degree" | "holds a Bachelor degree" | 0.976 |

All four sit above the 0.92 near-identical threshold, which is why they
short-circuited. Saving the same two in the opposite order worked fine, so
this was about which one arrived second, not about the threshold being wrong.

There is one detector now. Both paths use it, so they cannot drift again.

The shared detector itself then failed its pre-release audit and was tightened
before tagging. Measured against a real 2,929-memory store, its negation scan
fired on the mere presence of a word like "never" or "removed" in one of two
long notes — flagging 83% of same-subject pairs as contradictions and turning
84% of near-identical re-saves into duplicates instead of reinforcements. A
negation word now only counts when the OTHER text carries its paired positive
term ("never" against "always"), matched as whole words, and a correction
marker ("fixed", "actually") only counts when token overlap shows the two
texts genuinely share a subject. On the same store that brings the flag rate
from 83% to 13%, while every correction shape in the table above is still
detected in both orders.

Version numbers needed a further fix. Words of three characters or fewer were
being dropped before comparison, so "version is 4.2" and "version is 5.0"
looked like identical text with the only meaningful difference thrown away.

### Fixed — A corrupt search index no longer strands your memories

Startup treated a damaged full-text index as fatal and refused to open the
database. That index is derived data. It can be rebuilt from the memories
themselves, and it now is. Real corruption elsewhere still fails loudly.

### Fixed — Vestige sees writes from your other apps (#181)

If you run Claude Desktop and the CLI against the same store, one process
could not find memories the other had just written until you restarted it.
The in-memory vector index is now refreshed when a peer process writes.

### Fixed — A capital letter no longer blanks a tag search

`tag_prefix` compared case-sensitively while everything around it did not, so
searching `Reflection` missed a memory tagged `reflection`.

### Fixed — Memories that disagree are no longer suppressed for disagreeing

Search applies a penalty to results that compete with each other. A memory
contradicting another counted as competition, so the dissenting view got
pushed down exactly when you most needed to see it. Contradiction pairs are
now exempt, and the response says when this happened.

### Added — Code memories know when the code moved (schema V31)

A memory about a function can now tell you whether that function still looks
the way it did when you saved it. Three layers are checked in order: the file
path, the symbol, then a hash of the code itself.

### Added — `server/discover`, for MCP revision 2026-07-28

The current MCP revision requires it. `tools/list` is now sorted and
cacheable, so clients stop refetching it.

### Added — MemConflict benchmark harness

Retrieval changes can now be measured on a public benchmark instead of
argued about. Runs four arms, including a no-memory control and a BM25
control, because a memory system that cannot beat plain keyword search is
not earning its complexity.

Read the per-bucket sample size before quoting a number from it. One of its
three categories has three questions in it, and the harness warns you.

### Changed — Balanced search considers more candidates

The reranker's own configuration asks for 50 candidates and was being handed
30. It now gets 50. Measured on MemConflict this improved every category with
a real sample size, and costs about 38% more time on a 2,900-memory store.
For the record: the three-question category went down (1.0 to 0.667, one
question), and at 98 questions total the improvement is directionally
consistent rather than statistically settled — the depth-vs-recall curve from
T2-RAGBench is what carries the direction.

`precise` mode is unchanged. The same change cost it 103% and speed is that
mode's whole purpose.

### Security

SQLite 3.51.1 to 3.53.2, covering CVE-2026-11822, a memory corruption bug in
FTS5.

### Testing

A new end-to-end suite spawns the real binary and talks to it over stdio the
way a client does, covering protocol framing, migrations under a second live
process, and the embedding runtime. It is what caught the correction bug
above.

## [2.4.1] - 2026-08-30 — "Linux starts"

A packaging fix. v2.4.0 and every release before it shipped a Linux binary
that could not start on common distributions, so none of its correctness work
reached those users at all.

### Fixed — Linux binaries start on Ubuntu 22.04 and Debian 12 (#174, #175)

The published `x86_64-unknown-linux-gnu` asset was built on `ubuntu-latest`
(glibc 2.39). `npm install -g vestige-mcp-server` then `vestige-mcp` died
before any MCP handshake with `GLIBC_2.38 not found`. The MCP spec-test
failures were that crash, not protocol.

Linux-gnu is now produced in an `ubuntu:22.04` container (glibc 2.35, the
22.04 floor). The pyke ONNX Runtime archive still references C23
`__isoc23_strto*` symbols; a small shim forwards them to classic `strto*`
so embeddings keep working. musl was evaluated and rejected: ONNX Runtime
ships no musl prebuilts.

CI execs the binary on Ubuntu 22.04 and Debian 12 bookworm (`initialize`
over stdio, not just `--version`). npm 2.3.0 stays broken until the next
tagged release; this branch does not tag or publish.

## [2.4.0] - 2026-08-30 — "Memory that keeps its word"

A correctness release. Fourteen defects are fixed across the write path, keyword
search, the causal-reach engine and the storage layer. Twelve of them were live
in the shipped v2.3.0 binary; the remaining two existed only in unreleased code,
including one that would have made this release refuse to start for existing
users.

### Fixed — Upgrade no longer bricks an existing database (release blocker)

`run_integrity_checks` treated any `PRAGMA foreign_key_check` violation as
fatal at startup, with no environment override, no warning-only mode and no
repair path. Deletion residue from older builds is common — a real 2,868-memory
store carried 84 violations across 83 rows — so this release would have refused
to open for every affected user, recoverable only by manual SQLite surgery.
v2.3.0 opens that same store; the unreleased code did not.

Orphaned child rows are now repaired before migrations, and **only** where that
row's own foreign key is declared `ON DELETE CASCADE` — the schema already
states such a row should have gone with its parent, so it is unreachable
residue. Violations that are not cascade-declared still fail loudly. The
post-migration and runtime checks are unchanged and remain strict. Verified
end to end: the store that aborted now opens, `repaired=83 remaining=0`, all
2,868 memories preserved.

### Fixed — Corrections are no longer swallowed as reinforcements

`PredictionErrorGate::evaluate` returned `Update{Reinforce}` on similarity
alone, short-circuiting before anything consulted `appears_contradictory` —
which is already computed for that candidate. A correction is *lexically*
near-identical to what it corrects: "Never use the fp16lib feature for usearch on
Windows" against a stored "Always use the fp16lib feature for usearch on Windows"
measures 0.928 cosine, over the 0.92 near-identical threshold. So the gate read
corrections as agreement, discarded them, and
strengthened the very memory the user had just said was wrong. Contradictory
input now falls through to the contradiction branch, which keeps both.

### Fixed — Supersession no longer inverts which memory is authoritative

`assess_relation` gated supersession on "is B more trusted?" but chose the
newer/older labels independently, by date. When the newer memory was the *less*
trusted one, it reported the less-trusted memory as superseding the more-trusted
one and printed the older memory's own trust advantage as if it belonged to the
newer claim — exactly backwards for the case this guard exists to catch.
Supersession now requires the newer memory to also be the more trusted one; a
newer, weakly-supported claim yields no supersession and both are kept.

### Fixed — Suppression and demotion survive consolidation

`suppress_memory` and `demote_memory` stamped `last_accessed = now`.
`apply_decay` does not decay the stored value — it recomputes
`retrieval_strength` and `retention_strength` from `days_since(last_accessed)`.
Stamping "now" made an inhibited memory look freshly recalled, so the next
consolidation pass overwrote the whole penalty and silently un-suppressed it
within hours. An inhibition is not a recall.

### Fixed — Nightly consolidation no longer merges or deletes across projects

`auto_dedup_consolidation` clustered every embedding at cosine ≥ 0.85 with no
scope predicate and then hard-deleted the losers — unattended, with no audit
row. Two projects' near-identical notes naming different credentials would be
fused and one destroyed. Clustering is now scope-bounded.

### Fixed — Keyword search is unicode-aware (schema V30)

Three coupled defects, fixed together because the query sanitizers deliberately
mirror the index tokenizer:

- The FTS index used `porter ascii`, which folds multi-byte characters into the
  adjacent token instead of separating on them. An em dash, curly apostrophe,
  ellipsis, non-breaking space, leading emoji or accented letter therefore glued
  itself to the neighbouring word and made that word permanently unfindable.
  Note that a character with spaces around it is harmless, since the tokenizer
  separates on the space regardless; only a character glued directly between
  letters hides anything. Measured on a real 2,868-memory store, 201 memories
  (7%) contain words hidden this way, 161 of them through accented or Cyrillic
  text, which the ascii tokenizer cannot index at all.
  Rebuilt as `porter unicode61 remove_diacritics 2`.
- `sanitize_fts5_terms` used a deny list that left 16 ASCII punctuation
  characters unblanked. The demonstrated failure is the apostrophe, which opens a
  string literal in FTS5: `recall("cargo can't find crate")` returned zero
  keyword hits while the same query without it matched. Replaced with a
  conservative allow list, which does not depend on enumerating the grammar
  correctly.
- `sanitize_fts5_or_query` truncated non-ASCII tokens to their ASCII prefix to
  match the old index; those are real tokens under `unicode61`.

### Fixed — Exact lookup is no longer outranked by memories that merely cite it

`concrete_search_filtered` is the documented exact-lookup path: a UUID, env var,
path or quoted phrase routes here. It fed two incompatible scales into one
`combined_score`. The FTS leg used raw BM25 magnitude, which is unbounded, while
`literal_match_score` returns fixed constants (id-exact 3.0, content-exact 2.5,
prefix 2.0, contains 1.6, source 1.4, tag 1.2), and the merge takes the maximum.

Measured with SQLite FTS5 on a 202-document corpus, a note citing a UUID three
times scores a BM25 magnitude of 27.475. The memory whose id *is* that UUID
scores exactly 3.0 and never appears in the FTS leg at all, because the
identifier is its id rather than its text. The FTS leg is now normalized into
0.0..=1.0, strictly below the 1.2 literal floor, so relative BM25 order is kept
among pure keyword hits while any literal match outranks any non-literal one.

### Fixed — The claim-vs-memory conflict check can actually fire

`recall(mode="reason")` tests the caller's query against each analyzed memory so
that a claim contradicting a high-trust memory surfaces instead of passing in
silence. Its gate used a symmetric Jaccard that divides by the union, so the
score is bounded by (query length / memory length). A claim restating a real
26-substantive-word memory's own position in 8 words scores 0.214 against a gate
of 0.4. The stage never fired for any realistic memory. It now gates on query
coverage instead, which scores that same claim at 0.75.

The pre-existing test covered only the negative case, an agreeing claim not being
flagged, which passes trivially when the gate never fires at all.

### Fixed — A new memory is no longer stamped as already expired

smart_ingest auto-closes a dated claim's validity when a currently-valid newer
fact starts later. The comment stated the precondition — a claim that lost every
candidate — but the filter never checked it, and the trigger is recorded while
skipping *ineligible* candidates. So an unrelated newer fact elsewhere in the
store could close a brand-new memory at creation, leaving it invisible to
ordinary recall. This existed only in unreleased code.

### Fixed — Causal backfill joins on identifiers, not vocabulary

The backward reach links a failure to its cause through *shared entities*, but
the extractor was harvesting ordinary English: `is_env` accepted any all-caps
run of three or more characters (so `VERIFIED`, `BUG`, `CRITICAL` registered as
environment variables), tags were inserted unfiltered (so any shared topical tag
counted), and `is_path` accepted prose abbreviations like `e.g.`. Because the
causal score is a raw count of shared entities, junk matches outranked genuine
rare identifiers — the join preferred vocabulary over causality, the exact
failure backfill exists to avoid. Entities must now be identifier-shaped, and
the same test is applied to tags. Adds the first test exercising extraction on
realistic prose.

### Added — Official MCP Registry publish from GitHub Releases

Creating a GitHub Release now publishes repo-root `server.json` to
https://registry.modelcontextprotocol.io via GitHub OIDC
(`mcp-publisher login github-oidc`). No stored PAT. npm
`vestige-mcp-server@<version>` must already exist; the job fails rather
than racing the registry's npm `mcpName` check. Already-listed versions
(including 2.3.0) are not republished.

### Fixed — Memory PR write gate wired into the real tool path (#117)

`gate_writes` — the risk gate that quarantines risky memory writes and opens
Memory PRs for review — existed and was tested but had **no production
caller**, so `ReviewMode` was inert and `memory_prs` never populated outside
tests. It now runs on every traced tool call:

- New shared reader for `<data_dir>/review_mode.json` (default `risk_gated`;
  missing/corrupt files can never silently disable gating). The dashboard and
  the write path read the mode through one implementation.
- Risky writes are suppressed until their Memory PR is decided, and the tool
  response now carries `memoryPrs` + `memoryPrNotice` so the calling agent
  knows. The notice is truthful per-write: quarantined writes are reported as
  held; destructive writes (already applied) are reported as recorded for
  review, never as "quarantined".
- Confirmed purge/delete and direct suppression now open a durable Memory PR
  before execution in risk-gated/paranoid mode. Failed PR persistence blocks
  the mutation; review decisions then atomically purge, keep, or quarantine.
- `VESTIGE_TRACE=0` disables Black Box recording without disabling the
  pre-execution destructive safety gate.

## [2.3.0] - 2026-07-26 — "Cognitive Observatory + Zero-Knowledge Sync"

Two audits (39 verified fixes), three dormant features brought to life, a
raw-WebGPU dashboard, and the first Vestige Pro surface — a cloud-sync client
that refuses to sync anything it hasn't encrypted first.

### Added — Cognitive Observatory: a raw-WebGPU living memory field

The dashboard gains a full-bleed, zero-library WebGPU surface that renders the
memory graph as a living cognitive field: GPU force simulation, HDR bloom, and
a recall wavefront sweeping the **real** memory graph. Five deterministic demo
moments are driven by a URL contract (`?demo=<name>&seed=...&frame=N`):
recall-path, engram-birth, salience-rescue, forgetting-horizon, firewall —
capture mode (`?frame=N`) freezes the sim so the same URL produces identical
pixels. No Three.js, no chart library: bare-metal WebGPU engine, WGSL shaders,
DOM as instrument overlays only. The Observatory is also embedded in the main
graph page (an Observatory button beside Dream and Memory Cinema takes over
full-bleed; Esc exits), and the field is clickable — GPU picking opens the
same Memory Detail inspector Classic's picking drove.

### Added — Vestige Pro: zero-knowledge cloud-sync client + CLI/npm upgrade surfaces

The public client for the hosted Vestige Cloud managed-sync service lands
behind the optional `cloud-sync` cargo feature, and encryption is mandatory:
**the client refuses plaintext sync**. The portable archive is encrypted
on-device before upload (Argon2id KDF → XChaCha20-Poly1305 AEAD, a
self-describing `VSTGENC1` envelope) under a passphrase
(`VESTIGE_CLOUD_ENCRYPTION_KEY`) that is **never sent to the server** and is
independent of the bearer sync key — the hosted service only ever stores
ciphertext, so "we hold no keys" is literally true, and a lost passphrase means
the synced blob is unrecoverable by design (we cannot reset what we never
have). The refusal cuts both ways: the client will not upload an unencrypted
archive, and it rejects a plaintext blob on download instead of quietly
accepting it. The transport is the existing pull-merge-push portable-sync
engine over HTTP with ETag/`If-Match` optimistic concurrency, so two devices
converge without lost updates. The Pro upgrade surfaces that ship with it are
**CLI and npm only** — the `vestige sync --cloud` subscribe wall, the `--help`
and `vestige health` footers, the npm README, and the postinstall banner. The
dashboard gains no Pro surface in this release. **The hosted service is optional
and paid; local-first stays free** — the default `vestige-core` library build
links no HTTP client at all, and in the shipped server binary (whose default
features do include `connectors` and `cloud-sync`, so it links `reqwest`) the
cloud client is inert unless you set `VESTIGE_CLOUD_ENDPOINT`,
`VESTIGE_CLOUD_SYNC_KEY`, and `VESTIGE_CLOUD_ENCRYPTION_KEY` and explicitly run
`vestige sync --cloud`.

### Changed — The living field is now the main graph renderer

The main graph page defaults to the Observatory engine wherever WebGPU exists.
A new **Field | Classic** toggle in the control bar keeps the Three.js view one
click away and untouched (picking, colour modes, temporal scrubbing and legends
remain Classic features); a missing or non-functional WebGPU stack forces
Classic automatically — including the case where `'gpu' in navigator` is true
but `requestAdapter()` returns null, `requestDevice()` throws, or the device is
lost mid-session — and the choice persists in `localStorage` (the automatic
fallback deliberately does not persist, so a machine whose GPU recovers gets
the field back next session). Dream, Observatory takeover, Memory Cinema,
and Reload work in both modes.

### Changed — `smart_ingest` batch mode honors an explicit `forceCreate: false`

**Write-semantics change for existing clients.** Batch mode has defaulted to
`batchMergePolicy: "force_create"` since v2.1.23 — but under that default, an
explicit per-call `forceCreate: false` was silently inverted into a
force-create. An explicit `forceCreate` is now authoritative in both policies:
pass `forceCreate: false` and batch items go through Prediction Error Gating
(merge/update/create against existing memories) even under the default policy.
Callers that were sending `forceCreate: false` while relying on the old
always-create behavior will now see merges and updates instead of new nodes —
drop the parameter (or send `true`) to keep the old behavior.

### Fixed — 29 bugs from the full-backend adversarial audit (#139)

A backend-wide audit (18 feature areas, each finding adversarially re-verified)
surfaced 31 real bugs; this release fixes 29. Highlights: **migrations now run
in a transaction** (a mid-migration failure no longer bricks the DB),
`decide_memory_pr` rejects re-deciding a finalized PR, `suppress` reverse is a
true inverse (was leaving stability permanently halved), `update_node_content`
regenerates a stale embedding when the embedder wasn't ready, `plan_merge`
validates `survivor_id` (was an unchecked-unwrap panic), the contradiction
heuristic requires a real polarity flip (was demoting correct memories on
benign "do not" notes), and hybrid-search relevance is the min-max-normalized
RRF fused score. Full workspace stayed green (1556 tests, clippy `-D warnings`
clean).

### Fixed — Three dormant features wired live (#117, #124, #137 via #140)

Honesty first: each of these is now genuinely producing data, and none of the
three is 100% finished. The remaining edges are stated per item.

- **Agent Black Box records traces for real (#117)**: the trace recorder had
  zero production callers, so `agent_traces` never populated.
  `handle_tools_call` now records the opening `mcp.call` event before dispatch
  and the memory events after, under a shared `run_id` — including in pure
  stdio mode (was gated on a dashboard socket). **Tracing is on by default**
  and writes rows to your local database on every MCP tool call; set
  `VESTIGE_TRACE=0` (or `false`/`off`/`no`) to turn the recorder off. **Traces
  are pruned after 30 days by default** — the consolidation cycle sweeps
  `agent_traces` older than the retention window and drops any `agent_runs`
  roll-up left with no events. Override with `VESTIGE_TRACE_RETENTION_DAYS`;
  `0` keeps traces forever (sweep disabled). **Not yet wired**: the receipts
  and memory-PR producers — those Black Box surfaces still have no production
  writer and stay empty for now.
- **Recurring intentions re-arm (#124)**: `mark_triggered` advances a
  recurring trigger's `next_occurrence` and returns it to Active (was firing
  once and staying Triggered forever). **Not yet done**: the re-arm logic is
  fixed, but recurring intentions are not yet hydrated into the live engine,
  so a re-armed intention is not automatically picked up by the running
  trigger loop.
- **Co-access prediction is live (#137)**: `search_unified` feeds retrieved
  sets to the speculative retriever, so co-access patterns populate (were
  permanently empty). **Partially wired**: #137's remaining speculative
  channels are still only partially connected to production callers.

### Fixed — 10 more bugs from the second full-codebase audit (#141)

A second adversarial pass over areas the first under-covered. Majors: the FTS5
sanitizer leaked bare operators on doubled input ("foo AND AND AND"), aborting
MATCH or silently flipping AND→OR; unbounded MCP `hours_back`/`hours_forward`
and an unclamped `limit` could panic the server (DoS); and the connector
idempotency key omitted `source_project`, so two repos with overlapping issue
ids clobbered each other's memories — **migration V19** adds the project to the
key and unique index. Minors: `list_memories` honors `node_type`/`tag` on the
search path, HTTP Accept handles `*/*` wildcards, Bearer matches
case-insensitively (RFC 7235), dream insights no longer fabricate a
TemporalTrend from sentinel dates, the dashboard WebSocket can't resurrect
itself after `disconnect()`, and Redmine thread truncation keeps the newest
journals. 1559 tests + clippy clean; dashboard check green.

### Fixed — Dashboard mock data replaced with real APIs

The `/duplicates`, `/contradictions`, and `/patterns` routes shipped hardcoded
mock data — and `/duplicates` rendered a "Live" badge over it. The three mocks
are replaced (`898bd33`) with real dashboard HTTP endpoints backed by existing
core capabilities: `GET /api/duplicates` (dedup cluster detection),
`GET /api/contradictions` (trust-weighted contradiction analysis), and
`GET /api/patterns/cross-project` (cross-project pattern transfer). The "Live"
badge is now truthful. Two more honesty fixes on the same routes: `/duplicates`
loses its no-op "Merge all" button (the copy now points at the `dedup` MCP
tool, which actually performs previewable, reversible merges), and the
`/contradictions` stat card reports the number of memories actually analyzed
instead of an inflated total.

### Fixed — Auto-consolidation merge: opt-out lever + protected pins honored (#142, via #143)

The background consolidation cycle's auto-dedup pass silently concat-merges
near-duplicate memories (cosine ≥ 0.85): it keeps the strongest node, folds the
weaker ones in as `[MERGED]` blocks, and **hard-deletes** the originals — with no
reflog and no way to turn it off. Two fixes. First, it is now disableable: set
`VESTIGE_AUTO_CONSOLIDATE_MERGE=0` (or `false`/`off`/`no`) to suppress it. It
remains **on by default** (behavior unchanged), and the `dedup` MCP tool stays
available for on-demand, previewable, reversible merges regardless. Second,
**protected (pinned) memories are now excluded from this pass** — previously
`dedup protect` did nothing here, so a pinned memory could be absorbed or deleted
unattended, contradicting the interactive contract that a protected node may only
survive a merge, never be absorbed. A protected node is now never an anchor, never
a cluster member, and thus never merged into or deleted, whether the lever is on
or off. To be plain about what did **not** change: when the pass is enabled,
its merges are still hard-deletes with no reversible trail — the lever and the
pin exclusion narrow the blast radius, they do not add a reflog. Thanks
@Vrakoss for the report and the fix.

### Docs — README rewrite; CauseBench replaced by Silent Rotation

The README is rewritten for clarity, with stale facts and a dead link fixed.
The advertised CauseBench benchmark is withdrawn: `benchmarks/causebench/` no
longer exists, so its link and repro command 404'd, and its published numbers
are retracted. It is replaced by **Silent Rotation**, which is real and
auditable — three coding agents, one failing end-to-end test, a signing key
that exists only in the memory layer, and 246 raw agent transcripts published
instead of a summary table. The headline metric is the converged-wrong column:
a no-memory fleet agrees on a planted decoy 21 times in 25; dense cosine 12 in
23. The repro is three verbatim commands verified from a fresh clone. The
ComposeBench roadmap note now points at the silent-rotation harness.

### Upgrade notes

- **BREAKING for 2.2.x cloud-sync users: encryption is no longer optional.**
  In 2.2.x, `VESTIGE_CLOUD_ENCRYPTION_KEY` was optional and `vestige sync
  --cloud` would upload a plaintext archive when it was unset. 2.3.0 makes
  zero-knowledge encryption mandatory in **both** directions: it refuses to
  start a cloud sync without a passphrase, and on download it **hard-rejects a
  plaintext remote archive** ("refusing plaintext cloud archive") rather than
  quietly accepting it. So if you synced plaintext under 2.2.x, 2.3.0 will not
  read that blob. Recovery: on the machine that **still holds the local data**,
  set `VESTIGE_CLOUD_ENCRYPTION_KEY` to a strong passphrase and re-run `vestige
  sync --cloud` to re-upload an encrypted archive, then set that same
  passphrase on every other device. Vestige never receives the passphrase and
  cannot reset it for you.

- **Black Box tracing is on by default and writes to your database.** Every MCP
  tool call now records trace rows (`agent_traces` / `agent_runs`). Set
  `VESTIGE_TRACE=0` (or `false`/`off`/`no`) to opt out. **Retention changed
  too**: traces older than **30 days** are pruned during the consolidation
  cycle; tune with `VESTIGE_TRACE_RETENTION_DAYS`, where `0` keeps them
  forever.

- **Migrations V19 and V20 run automatically.** V19 adds `source_project` to
  the connector idempotency key and unique index. If you synced **two or more
  projects of the same source system** (e.g. two GitHub repos) under 2.2.x,
  their overlapping issue ids clobbered each other's memories. V20 then clears
  the connector sync cursors, so the next `source_sync` for each project does a
  full re-scan and repairs the clobbered rows **automatically** — there is no
  manual step beyond running your normal sync. One caveat for large projects: a
  single `source_sync` run is bounded by `max_pages`, which defaults to `10`, so
  a big backlog may take more than one call (or one call with a higher
  `max_pages`) before the re-scan is complete.

### Credits

This release was again driven in part by the community:

- **@Vrakoss** reported the silent auto-consolidation merge behavior (#142)
  with a precise write-up of the missing opt-out and the ignored `dedup
  protect` pins, and contributed the basis of the fix itself — the
  `VESTIGE_AUTO_CONSOLIDATE_MERGE` lever and the protected-pin exclusion
  shipped as they built them (PR #143, co-authored in `f7a782d`).

Thank you.

## [2.2.1] - 2026-07-02 — "Windows embeddings + backfill safety"

A focused patch release. Two fixes plus a first-run guide.

### Fixed — Windows embeddings never initialized (#101)

The `x86_64-pc-windows-msvc` v2.2.0 binary was built without the `vector-search`
feature, so the storage layer's `#[cfg(feature = "vector-search")]` paths compiled
out. On Windows this meant new memories got no embedding, semantic search returned
nothing, `vestige health` reported "Embedding Service: Not Ready" (0% coverage),
and no model download was ever attempted — while v2.1.23 worked on the same machine.
The release build now includes `vector-search` on Windows (it compiles cleanly on
MSVC because `usearch` is pinned with `features = ["fp16lib"]`). npm and direct
downloads are fixed by the same rebuilt release asset. Thanks @Vrakoss for the
precise report.

### Fixed — Retroactive Salience Backfill: bounded promote + opt-out lever (#103)

The consolidation-pass backfill promoted root-cause memories with an **uncapped**
`stability * 1.5` FSRS multiply, and a code comment wrongly claimed it was capped.
On a chronically-recurring failure this could inflate a cause's stability without
bound, distorting its review schedule. Backfill promotion is now bounded to
`MIN(stability * 1.5, stability + 365.0)` (the additive +365-day ceiling the
backfill module already computed but never applied), on both the auto-fire and the
manual `backfill` tool paths. Auto-fire remains **on by default** (it shipped and
was documented in v2.2.0) but is now disableable: set `VESTIGE_BACKFILL_AUTOFIRE=0`
(or `false`/`off`/`no`) to turn it off; the manual `backfill` tool + CLI remain
available regardless. Thanks @randomnimbus for the report and the initial patch.

### Added — First-run guide (#83)

A single `docs/GETTING-STARTED.md` that consolidates install, "what gets saved",
how to inspect your memory, and project scoping into one 30-minute first-run path,
linked from the README.

### Credits

This release was driven by the community:

- **@Vrakoss** reported the Windows embeddings regression (#101) with a clean,
  precise repro that pinned the failure immediately.
- **@randomnimbus** (Peter Lauzon) reported the backfill safety issue (#103) and
  contributed the fix — the bounded `promote_memory_backfill` and the
  `VESTIGE_BACKFILL_AUTOFIRE` lever shipped as they proposed them
  (co-authored in `f7530af`).

Thank you both.

## [2.2.0] - 2026-06-29 — "Retroactive Salience + Tool Consolidation"

Three independent value streams land together as a coherent release.

### Added — Retroactive Salience Backfill ("Memory with hindsight")

A faithful port of Cai 2024 (*Nature*). When a **failure** (bug/crash/regression)
is recorded, Vestige reaches **backward in time** and promotes the quiet earlier
memory that *caused* it — the root cause a vector search structurally cannot
surface, because it is not *similar* to the failure, only *causally upstream*
(it shares an entity: the same file, env var, or service). Backward-only by
construction. Auto-fires inside the consolidation pass; also exposed as the
`backfill` MCP tool and the `vestige backfill` CLI command (`--manual`,
`--contrast`, `--no-promote` dry-run).

### Changed — MCP Tool Consolidation (34 → 13 advertised tools)

The MCP surface is consolidated from 34 tools to **13**: `recall` (folds
search + deep_reference + contradictions), `maintain` (consolidate/dream/gc/
importance_score/backup/export/restore), `dedup` (8 merge tools → 1), `graph`
(explore/predict/memory_graph/composed_graph), `memory_status` (system_status/
memory_health/timeline/changelog), plus `memory`, `codebase`, `intention`,
`smart_ingest`, `source_sync`, `session_start`, `suppress`, and the flagship
`backfill`. Old tool names remain dispatchable as hidden back-compat aliases.

### Improved — `deep_reference` retrieval engine

- **F32 embeddings** (was I8 quantization) — lifts the 0.4–0.6 paraphrase cosine
  band so close-but-reworded queries actually retrieve.
- **Reciprocal Rank Fusion** replaces linear score combination in hybrid search.
- **Claim-vs-memory contradiction** — `recall`/`cross_reference` now test *your
  claim* against stored memory, surfacing `claim_contradicts_memory` instead of
  the old "confident silence."
- **Never-composed semantic-band gate** — admits no-shared-word memory pairs in
  the 0.45–0.85 cosine band for `vestige compose`.
- New `vestige recall <query>` and `vestige compose` CLI commands expose the
  engine outside the MCP path.

### Fixed — security & correctness (multi-model audit swarm)

SSRF/token-exfil hardening, panic/DoS/overflow fixes, deadlock and
lock-contention fixes, dedup and decay correctness. `usearch` keeps
`features = ["fp16lib"]` to avoid the Windows MSVC C1021 build break (#71/#94).

## [2.1.27] - 2026-06-19 — "External-Source Connectors"

Roadmap [#57](https://github.com/samvallad33/vestige/issues/57), **Phases 1–4
(complete)**: Vestige can now act as a durable, local, semantically-searchable
retrieval layer over an external system of record — GitHub Issues and Redmine —
without replacing it. The external system stays canonical; Vestige **indexes,
connects, retrieves, and cites back** to the source record.

Unlike a live ticket-system MCP proxy (which holds no state and is rate-limited
per query), Vestige keeps a durable embedded index: searchable **offline**,
**semantically**, joinable with the rest of your memory, temporally versioned,
and re-syncable **idempotently** with no duplication. To our knowledge no other
local-first memory layer combines native connectors, external-URL provenance,
content-hash idempotent sync, and tombstoning of vanished records.

### Added

- **`source_sync` MCP tool** — index an external system into Vestige.
  - GitHub: `{"source": "github", "repo": "owner/name"}` indexes every issue +
    its comments. Auth via `GITHUB_TOKEN` (public repos work tokenless at a
    lower rate limit).
  - Redmine: `{"source": "redmine", "project": "<id>"}` indexes a project's
    issues + journals (comments and status/assignment history). Host from
    `REDMINE_URL`, auth from `REDMINE_API_KEY`.
  - Re-running updates changed issues in place (no duplicates); `reconcile:
    true` tombstones issues no longer visible upstream.
- **Source-aware investigation filters on `search`** (Phase 4) — filter results
  by `source_system`, `source_project`, `source_id`, `source_type`,
  `source_author`, a `source_updated_after`/`source_updated_before` date range,
  and `source_status` (`valid` / `tombstoned` / `any`). Status, tracker, and
  priority remain filterable via the existing `tag_prefix` (the connectors emit
  `status:`/`tracker:`/`priority:`/`label:` tags). Applied as post-filters;
  non-connector memories are excluded from a source-scoped query.
- **Source envelope** on every memory — structured, machine-readable provenance
  (`source_system`, `source_id`, `source_url`, `source_updated_at`,
  `content_hash`, `synced_at`, `source_project`, `source_type`, `source_author`)
  distinct from the legacy free-form `source` label. Search results gain a
  `sourceRecord` object (with the canonical `url`) **only** for
  connector-ingested memories, so an agent can cite and follow the source.
- **Idempotent sync primitives** (`vestige-core`): `upsert_by_source` (keyed on
  `(source_system, source_id)`, content-hash change detection), per-connector
  cursor checkpoints (`connector_cursors`), and `reconcile_source_tombstones`
  (invalidate-don't-delete via the bitemporal `valid_until`, so a vanished
  record is retained for audit but drops out of current retrieval).
- **Connector contract** (`vestige_core::connectors`) — a small source-agnostic
  `Connector` trait + `run_sync` driver (cursor overlap window, incremental
  paging, optional deletion reconcile) with two reference connectors behind the
  optional `connectors` cargo feature (on by default in the MCP server, off in
  the core library's default features so non-connector consumers link no HTTP
  client):
  - **GitHub Issues** — `state=all`, `since` cursor, Link-header pagination,
    drops PRs, host-pinned next-url.
  - **Redmine** — `status_id=*` (open + closed), hex-encoded `updated_on>=`
    cursor, `offset` pagination, per-issue detail fetch for journals (the list
    endpoint omits them), `X-Redmine-API-Key` header auth.

### Database

- **Migration V17** — nine nullable source-envelope columns on `knowledge_nodes`
  (additive; every existing memory is untouched), a partial UNIQUE index on
  `(source_system, source_id)` enforcing one memory per external record while
  costing nothing for envelope-less legacy rows, and the `connector_cursors`
  checkpoint table. Idempotent on replay, following the established
  `add_column_if_missing` pattern.

### Notes

- Local-first and optional: with no `source_sync` call, behavior is unchanged.
  The default core-library build does not link an HTTP client.

## [2.1.26] - 2026-06-15 — "Configurable Output"

Roadmap **Phase 2: Configurable Output**. Users can now control the default
shape and size of high-traffic MCP responses with an optional, local-first
config file — without recompiling and without a cloud service. The default
behavior is unchanged: a fresh install with no `vestige.toml` behaves exactly
as before.

### Added

- **`vestige.toml` config file**, loaded from the active Vestige data directory
  (`<data_dir>/vestige.toml`, alongside `vestige.db`). A missing or malformed
  file falls back to built-in defaults, so existing installs are unaffected.
- **`[defaults]` table** with three keys: `detail_level`
  (`brief` | `summary` | `full`), `limit` (default result count for
  high-traffic tools), and `profile`.
- **Output profiles** — `lean`, `default`, `audit`, `research` — each presetting
  a coherent bundle of detail level, result limit, and whether scores and
  timestamps are included:
  - `lean`: `brief` detail, limit 5, scores and timestamps dropped (smallest
    context cost).
  - `default`: historical behavior — `summary` detail, tool's own default
    limit, scores and timestamps present. **Unchanged.**
  - `audit`: `full` detail with every field, score, and timestamp.
  - `research`: `full` detail with a larger default limit (25).
- **Three-layer precedence**, applied per call: an explicit MCP parameter wins
  over the config file, which wins over the built-in default.
- **`profile` field** echoed in `search`, `memory_timeline`, `codebase`
  (`get_context`), and `session_context` responses so the active profile is
  observable.

### Changed

- `search`, `memory_timeline`, `codebase` (`get_context`), and
  `session_context` now resolve their default detail level and result limit
  through the config file when no explicit parameter is supplied. With no
  `vestige.toml` present, their output is byte-for-byte identical to v2.1.25.

### Documentation

- `docs/CONFIGURATION.md` gains a **Output Configuration (`vestige.toml`)**
  section documenting the file location, `[defaults]` keys, profile presets,
  and precedence rules.

## [2.1.25] - 2026-06-12 — "Merge / Supersede Controls"

v2.1.25 ships Phase 3: diff-previewed, confidence-gated, reversible,
self-explaining combine/dedupe/supersede on a never-delete (bitemporal) store.
The default is always preview/review — these tools never silently mutate memory.
The differentiator is the reversible operation log: every merge/supersede/undo is
an auditable, reversible event with provenance ("why did these combine?") — a git
reflog for your agent's memory.

### Added

- **Seven new MCP tools** for merge/supersede control:
  - `merge_candidates` — surface likely duplicate/overlapping clusters with
    confidence scores and the signals behind each (Fellegi-Sunter
    match/possible/non-match). Read-only.
  - `plan_merge` — produce a previewable merge PLAN (a diff of combined
    content/tags/provenance) without applying it.
  - `plan_supersede` — preview superseding A with B (bitemporal invalidation,
    audit-preserving) without applying.
  - `apply_plan` — execute a previously-generated plan id; recorded as a
    reversible operation.
  - `merge_undo` — reverse a prior merge/supersede operation, or list the
    reversible operation log (the "memory reflog").
  - `protect` — pin a memory so it can never be auto-merged, superseded, or
    garbage-collected.
  - `merge_policy` — get/set the per-project Fellegi-Sunter two thresholds
    (`match_threshold`, `possible_threshold`) and `auto_apply`.
- **Bitemporal "invalidate, don't delete" supersede** (Graphiti-style): a
  superseded memory is kept and stays queryable for audit. It is stamped with
  `valid_until = now` and a new `superseded_by` lineage pointer, instead of being
  deleted or merely demoted.
- **Reversible operation log** (`merge_operations` table) — every applied
  merge/supersede records an undo payload and provenance signals so any operation
  can be reversed, including restoring survivor content/tags and clearing the
  bitemporal invalidation.
- **Fellegi-Sunter two-threshold scoring** for dedup/merge candidates, combining
  embedding cosine similarity with tag and content-token overlap. Borderline
  "possible" matches are surfaced for review instead of force-merged.
- **Memory protection / pinning** — `protected` column on `knowledge_nodes`;
  protected memories are excluded from auto-merge/supersede/GC paths.
- **Migration V14** adding the `merge_plans` and `merge_operations` tables, the
  `protected` and `superseded_by` columns on `knowledge_nodes`, and their
  indexes. Idempotent on replay.
- **Docs**: `docs/MERGE_SUPERSEDE.md` describing the design, the bitemporal
  model, the two-threshold policy, the reversible operation log, and the tool
  surface.

### Notes

- All merge/supersede operations are **opt-in and preview-first**. `apply_plan`
  requires `confirm=true` for `possible`/`non_match` plans, and only applies
  `match` plans without confirmation when `merge_policy.auto_apply` is enabled
  (default off). This deliberately avoids the silent-merge / auto-delete /
  audit-trail-loss anti-patterns reported against other memory systems.
- The merge policy persists per-project and is also overridable via
  `VESTIGE_MERGE_MATCH_THRESHOLD`, `VESTIGE_MERGE_POSSIBLE_THRESHOLD`, and
  `VESTIGE_MERGE_AUTO_APPLY` environment variables.

## [2.1.23] - 2026-05-27 — "Receipt Lock Hardening"

v2.1.23 hardens the Sanhedrin launch path so Receipt Lock is portable,
observable, and precise enough for broader use.

### Added

- **Model-agnostic Sanhedrin backend presets** for custom OpenAI-compatible
  servers, small laptops, Ollama, MLX, vLLM, llama.cpp, hosted APIs, and
  Anthropic via LiteLLM. Sanhedrin no longer guesses a large default verifier.
- **Fail-open telemetry** in `fail-open.jsonl`, plus a dashboard telemetry API
  and 7-day ambient dashboard counters for vetoes, appeals, and fail-open runs.
- **Receipt schema documentation** covering receipt artifacts, appeals, command
  ledgers, fail-open logs, compatibility rules, and staged-evidence trust
  boundaries.
- **Opt-in CUDA feature flags** for Qwen3 embedding builds on NVIDIA hardware.

### Changed

- Receipt Lock strips code fences, inline code, blockquotes, quoted regions, and
  scoped epistemic hedges before matching verification claims.
- Structured transcript tool-use receipts are the default evidence path; loose
  JSON command scanning now requires `VESTIGE_SANHEDRIN_ALLOW_LOOSE_LEDGER=1`.
- Claim-mode sampling now prioritizes higher-severity claims instead of taking
  the first eight source-order claims.
- Hosted Sanhedrin credentials now require `VESTIGE_SANHEDRIN_API_KEY` and are
  only sent to the configured Sanhedrin endpoint, never to Vestige retrieval.
- `smart_ingest` batch mode now defaults to `batchMergePolicy: "force_create"`
  so caller-separated items stay separate unless callers opt into smart merging.
- CUDA-enabled Qwen3 builds now try `Device::new_cuda(0)` before falling back to
  Metal or CPU.

### Fixed

- Standalone dashboard mode now hydrates the cognitive engine for Dream and
  Deep Reference instead of returning 503s.
- `--data-dir` now rejects existing non-directory paths with a clear error.
- `vestige-restore` now handles `--help` and `--version` instead of treating
  them as backup file paths.
- Smart ingest merge/update responses now include `previousContent`,
  `mergedFrom`, and `mergePreview` so callers can inspect mutated memories.
- Daily Sanhedrin telemetry now preserves NOTE and CAUTION buckets instead of
  folding both into PASS.

## [2.1.22] - 2026-05-25 — "Sanhedrin Receipts"

v2.1.22 makes the optional Sanhedrin hook quieter and more accountable by
turning draft judgment into local, appealable receipts instead of opaque vetoes.

### Added

- **Receipt Lock** blocks unsupported verification claims such as "tests passed"
  unless the current transcript contains a matching successful test, build,
  lint, or typecheck command receipt.
- **Veto receipts** are written to `~/.vestige/sanhedrin/latest.json` and
  `latest.html` with Claim -> Verdict -> Precedent -> Fix -> Appeal fields.
- **Dashboard Verdict Bar** surfaces the latest PASS, NOTE, CAUTION, VETO, or
  APPEALED state and lets users appeal stale, wrong, or too-strict vetoes.
- **Appeal training** records feedback in `appeals.jsonl` and suppresses future
  vetoes for the same claim fingerprint.

### Changed

- Sanhedrin claim-mode output now feeds a per-claim receipt ledger while keeping
  the existing one-line Stop-hook contract for Claude Code.

## [2.1.21] - 2026-05-24 — "Agent-Neutral Hardening"

v2.1.21 is a release-hardening pass for normal MCP usage across agents. It keeps
Claude Code Cognitive Sandwich companion files optional while making the MCP
server, package installer, release workflow, and portable sync path safer.

### Added

- **Agent-neutral memory protocol** — new `docs/AGENT-MEMORY-PROTOCOL.md` gives
  any MCP-compatible client the same practical memory loop: initialize context,
  search/deep-reference when needed, save durable facts with `smart_ingest`, and
  promote/demote/purge with `memory`.
- **HTTP transport opt-in** — `vestige-mcp` now requires `--http`,
  `--http-port`, or `VESTIGE_HTTP_ENABLED=1` before starting MCP-over-HTTP.
- **Release checksums** — release assets now publish `.sha256` files beside each
  archive.

### Changed

- **`vestige update` is binary-only by default** — Claude Code Cognitive
  Sandwich companion files refresh only with `vestige update --sandwich-companion`
  or `vestige sandwich install`.
- **MCP tool results include structured content** while keeping text content for
  clients that only consume the classic MCP response shape.
- **NPM install messaging is agent-neutral** and unsupported release targets
  fail fast instead of trying to download assets that do not exist.
- **Portable merge uses UPSERT instead of `INSERT OR REPLACE`** for keyed tables,
  preserving related rows instead of causing delete-and-insert side effects.

### Fixed

- **Destructive delete confirmation** — `memory(action="delete")` now requires
  `confirm=true`, matching `purge`; the deprecated `delete_knowledge` shim no
  longer bypasses confirmation.
- **Portable purge tombstone sync** — merge imports now carry
  `deletion_tombstones` and apply purges without retaining deleted memory text.
  Hard purge tombstones win over newer local edits during portable sync, while
  tombstone merges keep the newest deletion timestamp.
- **Vector index reload staleness** — loading persisted embeddings rebuilds the
  in-memory index from an empty index before adding current embeddings.
- **HTTP transport hardening** — origin, Accept, session, and protocol-version
  validation now reject incompatible or cross-origin browser requests earlier.
- **Init config safety** — `@vestige/init` backs up existing config files, writes
  atomically, accepts JSONC-style comments/trailing commas, and no longer writes
  Xcode trust-accepted flags.
- **Release tag checkout** — manual release builds now checkout the requested tag
  or ref before packaging.

### Verified

- `cargo test -p vestige-mcp --lib --no-fail-fast`
- `cargo test -p vestige-mcp --bin vestige-mcp --no-fail-fast`
- `cargo test -p vestige-core portable_merge_import --no-fail-fast`
- `cargo test -p vestige-mcp --bin vestige --no-fail-fast`
- `cargo test -p vestige-e2e-tests --test mcp_protocol --no-fail-fast`
- `cargo check --workspace`
- `cargo metadata --format-version 1 --locked --no-deps`
- `pnpm --filter @vestige/dashboard check`
- `pnpm --filter @vestige/dashboard test`
- `pnpm --filter @vestige/dashboard build`
- `node --check packages/vestige-init/bin/init.js`
- `node --check packages/vestige-mcp-npm/scripts/postinstall.js`
- `node --check packages/vestige-mcp-npm/bin/vestige-restore.js`

## [2.1.2] - 2026-05-01 — "Honest Memory"

v2.1.2 focuses on operational trust: exact search stays exact, purge really removes content, contradictions are directly inspectable, and the update flow no longer depends on copied curl commands.

### Added

- **Concrete search mode** — `search` now auto-detects literal queries such as quoted strings, env vars, UUIDs, paths, and code identifiers. Those queries take a keyword/literal path that skips HyDE, semantic fusion, FSRS reweighting, retrieval competition, and spreading activation so exact matches land first.
- **Irreversible purge** — `memory(action="purge", confirm=true)` permanently removes memory content and embeddings, scrubs `insights.source_memories`, detaches temporal-summary children, prunes graph edges, and writes only a non-content `deletion_tombstones` row for sync/audit.
- **First-class contradictions tool** — new `contradictions` MCP tool scans a topic or recent memories for trust-weighted disagreements using the same local contradiction logic as `deep_reference`.
- **Simple update flow** — `vestige update` refreshes the installed binary and companion Sandwich files without requiring users to paste a curl installer.
- **Pro waitlist preview** — `/dashboard/waitlist` adds a local-only marketing surface for Solo Pro and Team Pro early-access signups. `VITE_WAITLIST_ENDPOINT` and `VITE_SUPPORT_BOT_ENDPOINT` are opt-in dashboard env vars, so no signup data is captured unless endpoints are configured.

### Fixed

- **Dream connection persistence cap** — dense single-domain dreams now persist every connection discovered in that run instead of losing everything beyond the old 1,000-entry live buffer. The live dreamer buffer now keeps up to 200,000 high-scoring recent connections, and the MCP `dream` tool exposes `min_similarity` for corpus-specific tuning.
- **Embedding-model upgrade repair** — `vestige consolidate` now re-embeds every missing or active-model-mismatched memory in one pass, so v1/v2 mixed stores are no longer left partially unreachable after only the first 100 legacy embeddings are regenerated.

## [2.1.1] - 2026-05-01 — "Portable Sync"

v2.1.1 focuses on user-controlled portability: exact storage archives, merge-safe file sync, pluggable sync backends, and explicit hook opt-ins.

### Added

- **Exact portable archives** — `vestige portable-export` / `vestige portable-import` preserve raw Vestige storage rows: memory IDs, FSRS state, graph edges, suppression state, audit rows, sessions, intentions, and embedding blobs.
- **Merge-safe imports** — `vestige portable-import --merge` can merge into non-empty databases. It applies `sync_tombstones`, keeps newer local memory rows on timestamp conflicts, preserves stable IDs, and rebuilds FTS after import.
- **File-backed two-way sync** — `vestige sync <archive>` performs pull-merge-push through a shared portable archive. This works today with Dropbox, iCloud Drive, Syncthing, Git, network shares, and shared folders.
- **Pluggable portable-sync backend trait** — core now exposes `PortableSyncBackend`, `FilePortableSyncBackend`, and `PortableSyncReport`, so non-file backends can reuse the same merge semantics without reimplementing conflict handling.
- **Portable restore merge mode** — the MCP `restore` tool accepts `merge: true` for portable archives and returns inserted/updated/deleted/skipped/conflict counts.
- **Qwen3 embedding opt-in** — build-time and runtime support for Qwen3 embeddings, with model-aware retrieval safeguards so mixed embedding models are not compared in the same vector path.

### Fixed

- **Sanhedrin, preflight, and all Vestige Claude Code hooks are optional again.** The Cognitive Sandwich installer now activates no hooks by default and leaves every preflight hook, every Stop hook, the MLX launchd service, and the 19 GB Qwen model path behind explicit `--enable-preflight`, `--enable-sanhedrin`, or `--with-launchd` flags.
- **x86-friendly Sanhedrin path.** The verifier bridge now accepts any OpenAI-compatible chat endpoint via `VESTIGE_SANHEDRIN_ENDPOINT` and `VESTIGE_SANHEDRIN_MODEL`, so Linux and Intel Mac users can opt in without MLX or Apple Silicon.

### Verified

- `cargo test -p vestige-core portable --no-fail-fast`
- `cargo test -p vestige-mcp portable --no-fail-fast`
- `cargo test --workspace --no-fail-fast`
- Installer shell/Python/JSON validation and default/preflight/Sanhedrin migration dry-runs.

## [2.1.0] - 2026-04-27 — "Cognitive Sandwich Goes Local"

v2.1.0 ships the Cognitive Sandwich hook harness for Claude Code, with a hotfix that makes every hook layer opt-in. The default installer stages files, removes old Vestige hook wiring, starts no MLX service, downloads no model, and makes no automatic model calls. Users can opt into preflight context, Sanhedrin verification, or the Apple Silicon MLX backend separately.

### Added

- **`hooks/`** — first-class harness-side companion to the Vestige MCP server. 9 production hooks designed for `~/.claude/hooks/`:
  - `sanhedrin.sh` — Stop hook that invokes the local Qwen Executioner via the Python bridge.
  - `sanhedrin-local.py` — local backend that POSTs to `mlx_lm.server` (`localhost:8080`) with Vestige evidence injected via the dashboard `/api/deep_reference` HTTP endpoint. TRUST_FLOOR=0.55 evidence filter + topical-relevance gate + inference-verb ban + 8 worked few-shots covering true positives AND false-positive guards.
  - `synthesis-preflight.sh` — UserPromptSubmit hook that POSTs the user prompt to `/api/deep_reference` and injects the trust-scored reasoning chain into context.
  - `cwd-state-injector.sh` — captures git status, branch, modified files, open PRs/issues.
  - `vestige-pulse-daemon.sh` — surfaces fresh Vestige dream insights from the past 20 min.
  - `preflight-swarm.sh` — spawns the `lateral-thinker` subagent in fresh context for cross-disciplinary structural parallels.
  - `synthesis-stop-validator.sh` — Stop hook regex against forbidden hedging patterns.
  - `veto-detector.sh` — fast 50ms regex pre-screen against `veto`-tagged Vestige memories.
  - `synthesis-gate.sh` — legacy v1 trigger (kept for backward compat).
  - `settings.fragment.json` — empty default JSON snippet; the installer only wires hooks from the opt-in preflight/Sanhedrin fragments.
- **Dashboard `/api/changelog` endpoint** — bounded REST event feed for recent `DreamCompleted` and `ConnectionDiscovered` events, used by the Pulse hook to inject fresh synthesis into Claude Code context.
- **`agents/`** — `executioner.md` (legacy/fallback Haiku 4.5 path), `lateral-thinker.md`, `synthesis-composer.md`.
- **`launchd/com.vestige.mlx-server.plist.template`** — auto-start `mlx_lm.server` with the Qwen3.6-35B-A3B-4bit model on login. Templated with `__HOME__` and `__MODEL__` placeholders.
- **`scripts/install-sandwich.sh`** — one-command installer that stages hooks and agents, removes old Vestige hook wiring by default, and only wires optional layers with `--enable-preflight`, `--enable-sanhedrin`, or `--with-launchd`. Backs up `settings.json` to `.bak.pre-sandwich`. Supports `--force`, `--include-memory-loader`, and `--src=PATH`.
- **`scripts/check-sandwich-prereqs.sh`** — default verifier confirms no Vestige Claude Code hooks are wired. Optional `--preflight` and `--sanhedrin` modes check the corresponding enabled layer.
- **`docs/COGNITIVE_SANDWICH.md`** — architecture diagram, install guide, performance notes (82 tok/s on M3 Max), uninstall, configuration env vars.
- **PR #48** — `VESTIGE_DATA_DIR` env-var support + tilde expansion + secure unix perms (thanks @Jelloeater) — directly addresses the ghost env-vars exposed by v2.0.9 cleanup.

### Changed

- **Sanhedrin Executioner backend can run locally or remotely when explicitly enabled.** The bridge targets an OpenAI-compatible chat endpoint, with local `mlx_lm.server` + Qwen3.6-35B-A3B-4bit available behind `--with-launchd` on Apple Silicon. Anthropic API key no longer required for the post-cognitive layer. The `executioner.md` agent definition is retained as manual/fallback only when invoked explicitly via `Task(subagent_type='executioner')`.
- **All hooks sanitized for public release** — replaced hardcoded personal absolute paths with `$HOME` / `$VESTIGE_*` env vars; removed personal regex tokens.
- **NPM binary installer now follows package version** — `vestige-mcp-server@2.1.0` downloads release assets from `v2.1.0` instead of a stale hardcoded binary tag, while local workspace installs skip the release-asset download before the tag exists.

### Verified

- `cargo test --workspace --release --no-fail-fast`: **1,229 passing, 0 failed** (366 vestige-core + 358 vestige-mcp lib + 4 vestige-mcp bin + 497 e2e + 4 doctests).
- Sanhedrin bridge smoke checks: Python bytecode compilation passes, fail-open bridge invocation returns `yes`, and public hook settings validate as JSON.
- v2.1.0 hotfix installer matrix: default, preflight-only, Sanhedrin-only, full sandwich, legacy-all-hooks migration, and unrelated custom hooks preservation.
- 8-day Sandwich dogfood: **84% pass rate, 16% legitimate vetoes** caught real hallucinations.

### Closes

- #36 (Agent Hooks for Low-Effort Automatic Memory Capture) — Cognitive Sandwich is the answer.

### Prerequisites for optional local MLX Sanhedrin

- macOS Apple Silicon (M1+) — required only for `--with-launchd` MLX autostart
- Python 3.10+
- ~22 GB free RAM (Qwen3.6-35B-A3B-4bit at runtime)
- First-run model download: ~19 GB from Hugging Face (cached locally thereafter)

### Migration

None required for existing Vestige users. The Cognitive Sandwich is opt-in via `scripts/install-sandwich.sh`; running the default installer removes old Vestige hook wiring and leaves preflight, Sanhedrin, launchd, and the 19 GB model path disabled. The MCP server, schema, and tool surface are bit-identical to v2.0.9.

---

## [2.0.9] - 2026-04-24 — "Autopilot"

Autopilot flips Vestige from passive memory library to self-managing cognitive surface. A single supervised backend task subscribes to the 20-event WebSocket bus and routes live events into the cognitive engine — 14 previously dormant primitives (synaptic tagging, predictive memory, activation spread, prospective polling, auto-consolidation, Rac1 cascade emission) now fire without any MCP tool call. Shipped alongside a 3,091-LOC orphan-code cleanup of the v1.0 tool surface. **No schema changes, tool surface unchanged (24 tools), fully backward compatible with v2.0.8 databases. Opt-out via `VESTIGE_AUTOPILOT_ENABLED=0`.**

### Added

- **Autopilot event subscriber** (`crates/vestige-mcp/src/autopilot.rs`) — two supervised tokio tasks spawned at startup. The event subscriber consumes a `broadcast::Receiver<VestigeEvent>` and routes six event classes:
  - `MemoryCreated` → `synaptic_tagging.trigger_prp()` (9h retroactive PRP window, Frey & Morris 1997) + `predictive_memory.record_memory_access()`.
  - `SearchPerformed` → `predictive_memory.record_query()` + top-10 access records. The speculative-retrieval model now warms without waiting for an explicit `predict` call.
  - `MemoryPromoted` → `activation_network.activate(id, 0.3)` — a small reinforcement ripple through the graph.
  - `MemorySuppressed` → re-emits the previously-declared-never-emitted `Rac1CascadeSwept` event so the dashboard's cascade wave actually renders.
  - `ImportanceScored` with `composite_score > 0.85` AND a stored `memory_id` → auto-promote + re-emit `MemoryPromoted`.
  - `Heartbeat` with `memory_count > 700` → rate-limited `find_duplicates` sweep (6h cooldown + in-flight `JoinHandle` guard against concurrent scans on large DBs).

  The engine mutex is acquired only synchronously per handler and never held across `.await`, so MCP tool dispatch is never starved. A 60-second `tokio::interval` separately polls `prospective_memory.check_triggers(Context)` — matched intentions log at `info!` level today; v2.1 "Autonomic" will surface them mid-conversation.
- **Panic-resilient supervisors** — both background tasks run inside an outer supervisor loop. If a cognitive hook panics on one bad memory, the supervisor catches `JoinError::is_panic()`, logs the panic, sleeps 5 s, and respawns the inner task. Turns a permanent silent-failure mode into a transient hiccup.
- **`VESTIGE_AUTOPILOT_ENABLED=0` opt-out** — v2.0.8 users who want the passive-library contract can disable Autopilot entirely. Values `{0, false, no, off}` early-return before any task spawns; anything else (unset, `1`, `true`) enables the default v2.0.9 behavior.
- **`ImportanceScored.memory_id: Option<String>`** — new optional field on the event variant (`#[serde(default)]`, backward-compatible) so Autopilot's auto-promote path can target a stored memory. Existing emit sites pass `None`.

### Changed

- **3,091 LOC of orphan tool code removed** from `crates/vestige-mcp/src/tools/` — nine v1.0 modules (`checkpoint`, `codebase`, `consolidate`, `ingest`, `intentions`, `knowledge`, `recall`, plus two internal helpers) superseded by the `*_unified` / `maintenance::*` replacements shipped in v2.0.5. Each module verified for zero non-test callers before removal. Tool surface unchanged — all 24 tools continue to work via the unified dispatchers.
- **Ghost environment-variable documentation scrubbed** — three docs listed env vars (`VESTIGE_DATA_DIR`, `VESTIGE_LOG_LEVEL`, a `VESTIGE_API_KEY` typo) that never existed in any shipping Rust code. Replaced with the real variables the binary actually reads.

### Fixed

- **Dedup-sweep race on large databases** — the `Heartbeat`-triggered `find_duplicates` sweep previously set its cooldown timestamp BEFORE spawning the async scan, which on 100k+ memory DBs (where a sweep can exceed the 6h cooldown) allowed two concurrent scans. Rewritten to track the in-flight `JoinHandle` via `DedupSweepState::is_running()` — the next Heartbeat skips if the previous sweep is still live.

### Verified

- `cargo test --workspace --no-fail-fast`: **1,223 passing, 0 failed**.
- `cargo clippy -p vestige-mcp --lib --bins -- -D warnings`: clean.
- Five-agent parallel audit (security, dead-code, flow-trace, runtime-safety, release-prep): all GO.

### Migration

None. v2.0.9 is a pure backend upgrade — tool surface, JSON-RPC schema, storage schema, and CLI flags are bit-identical to v2.0.8. Existing databases open without any migration step. The only behavior change is the Autopilot task running in the background, which is `VESTIGE_AUTOPILOT_ENABLED=0`-gated if you want the old passive-library contract.

## [2.0.8] - 2026-04-23 — "Pulse"

The Pulse release wires the dashboard through to the cognitive engine. Eight new dashboard surfaces expose `deep_reference`, `find_duplicates`, `dream`, FSRS scheduling, 4-channel importance, spreading activation, contradiction arcs, and cross-project pattern transfer — every one of them was MCP-only before. Intel Mac is back on the supported list (Microsoft deprecated x86_64 macOS ONNX Runtime prebuilts; we link dynamically against a Homebrew `onnxruntime` instead). Reasoning Theater, Pulse InsightToast, and the Memory Birth Ritual all ship. No schema migrations.

### Added

- **Reasoning Theater (`/reasoning`)** — Cmd+K Ask palette over the 8-stage `deep_reference` cognitive pipeline: hybrid retrieval → cross-encoder rerank → spreading activation → FSRS-6 trust scoring → temporal supersession → trust-weighted contradiction analysis → relation assessment → template reasoning chain. Every query returns a pre-built reasoning block with evidence cards, confidence meter, contradiction geodesic arcs, superseded-memory lineage, and an evolution timeline. **Zero LLM calls, 100% local.** New HTTP surface `POST /api/deep_reference` wraps `crate::tools::cross_reference::execute`; new WebSocket event `DeepReferenceCompleted` carries primary / supporting / contradicting memory IDs for downstream graph animation.
- **Pulse InsightToast (v2.2 Pulse)** — real-time toast stack that surfaces `DreamCompleted`, `ConsolidationCompleted`, `ConnectionDiscovered`, `MemoryPromoted`/`Demoted`/`Suppressed`, `MemoryUnsuppressed`, `Rac1CascadeSwept` events the moment they fire. Rate-limited to 1 per 1500ms on connection-discovery cascades. Auto-dismiss after 5-6s, click-to-dismiss, progress bar. Bottom-right on desktop, top-center on mobile.
- **Memory Birth Ritual (v2.3 Terrarium)** — new memories materialize in the 3D graph on every `MemoryCreated` event: elastic scale-in from a camera-relative cosmic center, quadratic Bezier flight path, glow sprite fades in frames 5-10, label fades in at frame 40, Newton's Cradle docking recoil. 60-frame sequence, zero-alloc math, camera-relative so the birth point stays visible at every zoom level.
- **7 additional dashboard surfaces** exposing the cognitive engine (v2.4 UI expansion): `/duplicates` (find_duplicates cluster view), `/dreams` (5-stage replay + insight cards), `/schedule` (FSRS calendar + retention forecast), `/importance` (4-channel novelty/arousal/reward/attention radar), `/activation` (spreading-activation network viz), `/contradictions` (trust-weighted conflict arcs), `/patterns` (cross-project pattern-transfer heatmap). Left nav expanded from 8 → 16 entries with single-key shortcuts (R/A/D/C/P/U/X/N).
- **3D Graph brightness system** — auto distance-compensated node brightness (1.0× at camera <60u, up to 2.4× at far zoom) so nodes don't disappear into exponential fog at zoom-out. User-facing brightness slider in the graph toolbar (☀ icon, range 0.5×-2.5×, localStorage-persisted under `vestige:graph:brightness`). Composes with the auto boost; opacity + glow halo + edge weight track the combined multiplier so nodes stay coherent.
- **Intel Mac (`x86_64-apple-darwin`) support restored** via the `ort-dynamic` Cargo feature + Homebrew-installed ONNX Runtime. Microsoft is discontinuing x86_64 macOS prebuilts after ONNX Runtime v1.23.0 so `ort-sys` will never ship one for Intel; the dynamic-link path sidesteps that entirely. Install: `brew install onnxruntime` then `ORT_DYLIB_PATH=$(brew --prefix onnxruntime)/lib/libonnxruntime.dylib`. Full guide bundled in the Intel Mac tarball as `INSTALL-INTEL-MAC.md`. **Closes #41.**
- **Graph default-load fallback** — when the newest memory has zero edges (freshly saved, hasn't accumulated connections yet), `GET /api/graph` silently retries with `sort=connected` so the landing view shows real context instead of a lonely orb. Applies only to default loads; explicit `query` / `center_id` requests are honored as-is. Fires on both backend and client.

### Fixed

- **Contradiction-detection false positives** — adjacent-domain memories are no longer flagged as conflicts just because both contain the word "trust" or "fixed." Four thresholds tightened: `NEGATION_PAIRS` drops the `("not ", "")` + `("no longer", "")` wildcard sentinels; `appears_contradictory` shared-words floor 2 → 4 and correction-signal gating now requires ≥6 shared words + asymmetric presence (one memory carries the signal, the other doesn't); `assess_relation` topic-similarity floor raised 0.15 → 0.55; Stage 5 pairwise contradiction overlap floor 0.15 → 0.4. On an FSRS-6 query this collapses false contradictions from 12 → 0 without regressing the two legitimate contradiction test cases.
- **Primary-memory selection on `deep_reference`** — previously the reasoning chain picked via `max_by(trust)` and the recommended-answer card picked via `max_by(composite)`, so the chain and citation disagreed on the same query. Unified behind a shared composite (50% hybrid-search relevance + 20% FSRS-6 trust + 30% query-topic-term match fraction) with a hard topic-term filter: a memory cannot be primary unless its content contains at least one substantive query term. Three-tier fallback (on-topic + relevant → on-topic any → all non-superseded) so sparse corpora never starve. Closes the class of bug where high-trust off-topic memories won queries against the actual subject.
- **Reasoning page information hierarchy** — reasoning chain renders first as the hero (confidence-tinted border glow, inline metadata), then confidence meter + Primary Source citation card, then Cognitive Pipeline visualization, then evidence grid. "Template Reasoning" relabelled "Reasoning"; "Recommended Answer" relabelled "Primary Source" (it's a cited memory, not the conclusion — the chain is the conclusion).

### Changed

- **CI + release workflows** — `release-build` now runs on pull requests too so Intel Mac / aarch64-darwin / Linux / Windows regressions surface before merge. `x86_64-apple-darwin` back in both `ci.yml` and `release.yml` matrices with `cargo_flags: "--no-default-features --features ort-dynamic,vector-search"`. Intel Mac tarball bundles `docs/INSTALL-INTEL-MAC.md` alongside the binaries.
- **Cargo feature split** — `embeddings` is now code-only (fastembed dep + hf-hub + image-models). New `ort-download` feature carries the prebuilt backend (the historical default); `ort-dynamic` transitively enables `embeddings` so the 27 `#[cfg(feature = "embeddings")]` gates stay active when users swap backends. Default set `["embeddings", "ort-download", "vector-search", "bundled-sqlite"]` — identical behavior for every existing consumer.
- **Platform availability in README** — macOS Apple Silicon + Intel + Linux x86_64 + Windows x86_64 all shipped as prebuilts. Intel Mac needs `brew install onnxruntime` as a one-time prereq.

### Docs

- New `docs/INSTALL-INTEL-MAC.md` with the Homebrew prereq, binary install, source build, troubleshooting, and the v2.1 `ort-candle` migration plan.
- README Intel Mac section rewritten with the working install recipe + platform table updated.

### Migration

None. Additive features and bug fixes only. No schema changes, no breaking API changes, no config changes required.

### Contributors

- **danslapman** (#41, #42) — reported the Intel Mac build regression and investigated `ort-tract` as an alternative backend; closure documented that `ort-tract` returns `Unimplemented` when fastembed calls into it, confirming `ort-dynamic` as the correct path forward.

---

## [2.0.7] - 2026-04-19 — "Visible"

Hygiene release plus two UI gap closures. No breaking changes, no new major features, no schema migrations affecting user data beyond V11 dropping two verified-unused tables.

### Added

- **`POST /api/memories/{id}/suppress`** — Dashboard users can now trigger top-down inhibitory control (Anderson 2025 SIF + Davis Rac1 cascade) without dropping to raw MCP. Optional JSON body `{"reason": "..."}` logged for audit. Each call compounds; response includes `suppressionCount`, `priorCount`, `retrievalPenalty`, `reversibleUntil`, `estimatedCascadeNeighbors`, and `labileWindowHours`. Emits the existing `MemorySuppressed` WebSocket event so the 3D graph plays the violet implosion + compounding pulse shipped in v2.0.6.
- **`POST /api/memories/{id}/unsuppress`** — Reverses a suppression inside the 24h labile window. Returns `stillSuppressed: bool` so the UI can tell a full reversal from a compounded-down state. Emits `MemoryUnsuppressed` for the rainbow-burst reversal animation.
- **Suppress button on the Memories page** — Third action alongside Promote / Demote / Delete, hover-tooltip explaining the neuroscience ("Top-down inhibition (Anderson 2025). Compounds. Reversible for 24h.").
- **Uptime in the sidebar footer** — The Heartbeat WebSocket event has carried `uptime_secs` since v2.0.5 but was never rendered. Now displays as `up 3d 4h` / `up 18m` / `up 47s` (compact two-most-significant-units format) next to memory count + retention.

### Fixed

- **`execute_export` no longer panics on unknown format.** The write-out match arm at `maintenance.rs` was `_ => unreachable!()` — defensive `Err(...)` now returns a clean "unsupported export format" message instead of unwinding through the MCP dispatcher.
- **Dashboard graph page distinguishes empty-database from API failure** (landed in the first half of this branch). Before v2.0.7 any error from `/api/graph` rendered as "No memories yet," which masked real failures. Now the regex + node-count gate splits the two; real errors surface as "Failed to load graph: [sanitized message]" with filesystem paths stripped for info-disclosure hardening.
- **`predict` MCP tool surfaces a `predict_degraded` flag** instead of silently returning empty vecs on lock poisoning. `tracing::warn!` logs the per-channel error for observability.
- **`memory_changelog` honors `start` / `end` ISO-8601 bounds.** Previously advertised in the schema since v1.7 but runtime-ignored. Malformed timestamps now return a helpful error instead of silently dropping the filter. Response includes a `filter` field echoing the applied window.
- **`intention` check honors `include_snoozed`.** Previously silent no-op; snoozed intentions were invisible to check regardless of the arg. Dedup via HashSet guards against storage overlap.
- **`intention` check response exposes `status` and `snoozedUntil`** so callers can distinguish active-triggered from snoozed-overdue intentions.
- **Server tool-count comment at `server.rs:212`** updated (23 → 24) to match the runtime assertion.

### Removed

- **Migration V11: drops dead `knowledge_edges` + `compressed_memories` tables.** Both were added speculatively in V4 and marked deprecated in the same migration that created them. Zero INSERT or SELECT anywhere in `crates/`. Frees schema space for future migrations.
- **`execute_health_check` (71 LOC) + `execute_stats` (179 LOC) in `maintenance.rs`.** Both `#[allow(dead_code)]` since v1.7 with in-file comments routing users to `execute_system_status` instead. Zero callers workspace-wide. Net -273 LOC in the touched file.
- **`x86_64-apple-darwin` job from `.github/workflows/release.yml`.** The Intel Mac build failed the v2.0.5 AND v2.0.6 release workflows because `ort-sys 2.0.0-rc.11` (pinned by `fastembed 5.13.2`) does not ship Intel Mac prebuilts. `ci.yml` had already dropped the target; `release.yml` is now in sync. README documents the build-from-source path. Future releases should publish clean on all three supported platforms (macOS ARM64, Linux x86_64, Windows MSVC).

### Docs

- Reconciled tool / module / test counts across `README.md`, `CONTRIBUTING.md`, `docs/integrations/windsurf.md`, `docs/integrations/xcode.md`. Ground truth: **24 MCP tools · 29 cognitive modules · 1,292 Rust tests + 171 dashboard tests.**
- Historical CHANGELOG entries and `docs/launch/*.md` launch materials left unchanged because they are time-stamped artifacts of their respective releases.

### Tests

- **+7 assertions** covering the v2.0.7 behavioral changes: V11 migration drops dead tables + is idempotent on replay, `predict_degraded` false on happy path, `include_snoozed` both paths + `status` field exposure, malformed `start` returns helpful error + `filter` field echo.
- Full suite: **1,292 Rust passing / 0 failed** across `cargo test --workspace --release`. **171 dashboard tests passing.** Zero clippy warnings on `vestige-core` or `vestige-mcp` under `-D warnings`.

### Audit

Pre-merge audited by 4 parallel reviewers (security, code quality, end-to-end flow trace, external verification). Zero CRITICAL or HIGH findings. Two MEDIUM fixes landed in the branch: graph error-message path sanitization (strip `/path/to/*.{sqlite,rs,db,toml,lock}`, cap 200 chars) and `intention` response `status` field exposure.

---

## [2.0.6] - 2026-04-18 — "Composer"

Polish release aimed at new-user happiness. v2.0.5's cognitive stack was already shipping; v2.0.6 makes it *feel* alive in the dashboard and stays out of your way on the prompt side.

### Added

#### Dashboard visual feedback for six live events
- `MemorySuppressed` → violet implosion + compounding pulse whose intensity scales with `suppression_count` (Anderson 2025 SIF visualised).
- `MemoryUnsuppressed` → rainbow burst + green pulse when a memory is brought back within the 24h labile window.
- `Rac1CascadeSwept` → violet wave across a random neighbour sample while the background Rac1 worker fades co-activated memories.
- `Connected` → gentle cyan ripple on WebSocket handshake.
- `ConsolidationStarted` → subtle amber pulses across a 20-node sample during the FSRS-6 decay cycle (matches feed-entry colour).
- `ImportanceScored` → magenta pulse on the scored node with intensity proportional to composite score.

Before v2.0.6 all six events fired against a silent graph. Users perceived the dashboard as broken or unresponsive during real cognitive work.

#### `VESTIGE_SYSTEM_PROMPT_MODE` environment variable
- `minimal` (default) — 3-sentence MCP `instructions` string telling the client how to use Vestige and how to react to explicit feedback. Safe for every audience, every client, every use case.
- `full` — opt in to the composition mandate (Composing / Never-composed / Recommendation response shape + FSRS-trust blocking phrase). Useful for high-stakes decision workflows; misfires on trivial retrievals, which is why it is not the default.

Advertised in `vestige-mcp --help` alongside `VESTIGE_DASHBOARD_ENABLED`.

### Fixed

#### Dashboard intentions page
- `IntentionItem.priority` was typed as `string` but the API returns the numeric FSRS-style scale (1=low, 2=normal, 3=high, 4=critical). Every intention rendered as "normal priority" regardless of its real value. Now uses a `PRIORITY_LABELS` map keyed by the numeric scale.
- `trigger_value` was typed as a plain string but the API returns `trigger_data` as a JSON-encoded payload (e.g. `{"type":"time","at":"..."}`). The UI surfaced raw JSON for every non-manual trigger. A new `summarizeTrigger()` helper parses `trigger_data` and picks the most human-readable field — `condition` / `topic` / formatted `at` / `in_minutes` / `codebase/filePattern` — before truncating for display. Closes the loop on PR #26's snake_case TriggerSpec fix at the UI layer.

### Docs

- `README.md` — new "What's New in v2.0.6" header up top; v2.0.5 block strengthened with explicit contrast against Ebbinghaus 1885 passive decay and Anderson 1994 retrieval-induced forgetting; new "Forgetting" row in the RAG-vs-Vestige comparison table.
- Intel-Mac and Windows install steps replaced with a working `cargo build --release -p vestige-mcp` snippet. The pre-built binaries for those targets are blocked on upstream toolchain gaps (`ort-sys` lacks Intel-Mac prebuilts in the 2.0.0-rc.11 release pinned by `fastembed 5.13.2`; `usearch 2.24.0` hit a Windows MSVC compile break tracked as [usearch#746](https://github.com/unum-cloud/usearch/issues/746)).

### Safety

No regressions of merged contributor PRs — v2.0.6 only touches regions that are non-overlapping with #20 (resource URI strip), #24 (codex integration docs), #26 (snake_case TriggerSpec), #28 (deep_reference query relevance), #29 (older glibc feature flags), #30 (`VESTIGE_DASHBOARD_ENABLED`), #32 (dream eviction), and #33 (keyword-first search).

---

## [2.0.5] - 2026-04-14 — "Intentional Amnesia"

Every AI memory system stores too much. Vestige now treats forgetting as a first-class, neuroscientifically-grounded primitive. This release adds **active forgetting** — top-down inhibitory control over memory retrieval, based on two 2025 papers that no other AI memory system has implemented.

### Scientific grounding

- **Anderson, M. C., Hanslmayr, S., & Quaegebeur, L. (2025).** *"Brain mechanisms underlying the inhibitory control of thought."* Nature Reviews Neuroscience. DOI: [10.1038/s41583-025-00929-y](https://www.nature.com/articles/s41583-025-00929-y). Establishes the right lateral PFC as the domain-general inhibitory controller, and Suppression-Induced Forgetting (SIF) as compounding with each stopping attempt.
- **Cervantes-Sandoval, I., Chakraborty, M., MacMullen, C., & Davis, R. L. (2020).** *"Rac1 Impairs Forgetting-Induced Cellular Plasticity in Mushroom Body Output Neurons."* Front Cell Neurosci. [PMC7477079](https://pmc.ncbi.nlm.nih.gov/articles/PMC7477079/). Establishes Rac1 GTPase as the active synaptic destabilization mechanism — forgetting is a biological PROCESS, not passive decay.

### Added

#### `suppress` MCP Tool (NEW — Tool #24)
- **Top-down memory suppression.** Distinct from `memory.delete` (which removes) and `memory.demote` (which is a one-shot hit). Each `suppress` call compounds: `suppression_count` increments, and a `k × suppression_count` penalty (saturating at 80%) is subtracted from retrieval scores during hybrid search.
- **Rac1 cascade.** Background worker piggybacks the existing consolidation loop, walks `memory_connections` edges from recently-suppressed seeds, and applies attenuated FSRS decay to co-activated neighbors. You don't just forget "Jake" — you fade the café, the roommate, the birthday.
- **Reversible 24h labile window** — matches Nader reconsolidation semantics on a 24-hour axis. Pass `reverse: true` within 24h to undo. After that, it locks in.
- **Never deletes** — the memory persists and is still accessible via `memory.get(id)`. It's INHIBITED, not erased.

#### `active_forgetting` Cognitive Module (NEW — #30)
- `crates/vestige-core/src/neuroscience/active_forgetting.rs` — stateless helper for SIF penalty computation, labile window tracking, and Rac1 cascade factors.
- 7 unit tests + 9 integration tests = 16 new tests.

#### Migration V10
- `ALTER TABLE knowledge_nodes ADD COLUMN suppression_count INTEGER DEFAULT 0`
- `ALTER TABLE knowledge_nodes ADD COLUMN suppressed_at TEXT`
- Partial indices on both columns for efficient sweep queries.
- Additive-only — backward compatible with all existing v2.0.x databases.

#### Dashboard
- `ForgettingIndicator.svelte` — new status pill that pulses when suppressed memories exist.
- 3D graph nodes dim to 20% opacity and lose emissive glow when suppressed.
- New WebSocket events: `MemorySuppressed`, `MemoryUnsuppressed`, `Rac1CascadeSwept`.
- `Heartbeat` event now carries `suppressed_count` for live dashboard display.

### Changed

- `search` scoring pipeline now includes an SIF penalty applied after the accessibility filter.
- Consolidation worker (`VESTIGE_CONSOLIDATION_INTERVAL_HOURS`, default 6h) now runs `run_rac1_cascade_sweep` after each `run_consolidation` call.
- Tool count assertion bumped from 23 → 24.
- Workspace version bumped 2.0.4 → 2.0.5.

### Tests

- Rust: 1,284 passing (up from 1,237). Net +47 new tests for active forgetting, Rac1 cascade, migration V10.
- Dashboard (Vitest): 171 passing (up from 150). +21 regression tests locking in the issue #31 UI fix.
- Zero warnings, clippy clean across all targets.

### Fixed

- **Dashboard graph view rendered glowing squares instead of round halos** ([#31](https://github.com/samvallad33/vestige/issues/31)). Root cause: the node glow `THREE.SpriteMaterial` had no `map` set, so `Sprite` rendered as a solid-coloured 1×1 plane; additive blending plus `UnrealBloomPass(strength=0.8, radius=0.4, threshold=0.85)` then amplified the square edges into hard-edged glowing cubes. The aggressive `FogExp2(..., 0.008)` swallowed edges at depth and dark-navy `0x4a4a7a` lines were invisible against the fog. Fix bundled:
  - Generated a shared 128×128 radial-gradient `CanvasTexture` (module-level singleton) and assigned it as `SpriteMaterial.map`. Gradient stops: `rgba(255,255,255,1.0) → rgba(255,255,255,0.7) → rgba(255,255,255,0.2) → rgba(255,255,255,0.0)`. Sprite now reads as a soft round halo; bloom diffuses cleanly.
  - Retuned `UnrealBloomPass` to `(strength=0.55, radius=0.6, threshold=0.2)` — gentler, allows mid-tones to bloom instead of only blown-out highlights.
  - Halved fog density `FogExp2(0x050510, 0.008) → FogExp2(0x0a0a1a, 0.0035)` so distant memories stay visible.
  - Bumped edge color `0x4a4a7a → 0x8b5cf6` (brand violet). Opacity `0.1 + weight*0.5 → 0.25 + weight*0.5`, cap `0.6 → 0.8`. Added `depthWrite: false` so edges blend cleanly through fog.
  - Added explicit `scene.background = 0x05050f` and a 2000-point starfield distributed on a spherical shell at radius 600–1000, additive-blended with subtle cool-white/violet vertex colors.
  - Glow sprite scale bumped `size × 4 → size × 6` so the gradient has visible screen footprint.
  - All node glow sprites share a single `CanvasTexture` instance (singleton cache — memory leak guard for large graphs).
  - 21 regression tests added in `apps/dashboard/src/lib/graph/__tests__/ui-fixes.test.ts`. Hybrid strategy: runtime unit tests via the existing `three-mock.ts` (extended to propagate `map`/`color`/`depthWrite`/`blending` params and added `createRadialGradient` to the canvas context mock), plus source-level regex assertions on `scene.ts` and `nodes.ts` magic numbers so any accidental revert of fog/bloom/color/helper fails the suite immediately.
- `apps/dashboard/package.json` version stale at 2.0.3 — bumped to 2.0.5 to match the workspace.
- `packages/vestige-mcp-npm/.gitignore` missing `bin/vestige-restore` and `bin/vestige-restore.exe` entries — the other three binaries were already ignored as postinstall downloads.

---

## [2.0.4] - 2026-04-09 — "Deep Reference"

Context windows hit 1M tokens. Memory matters more than ever. This release removes artificial limits, adds contradiction detection, and hardens security.

### Added

#### cross_reference Tool (NEW — Tool #22)
- **Connect the dots across memories.** Given a query or claim, searches broadly, detects agreements and contradictions between memories, identifies superseded/outdated information, and returns a confidence-scored synthesis.
- Pairwise contradiction detection using negation pairs + correction signals, gated on shared topic words to prevent false positives.
- Timeline analysis (newest-first), confidence scoring (agreements boost, contradictions penalize, recency bonus).

#### retrieval_mode Parameter (search tool)
- `precise` — top results only, no spreading activation or competition. Fast, token-efficient.
- `balanced` — full 7-stage cognitive pipeline (default, no behavior change).
- `exhaustive` — 5x overfetch, deep graph traversal, no competition suppression. Maximum recall.

#### get_batch Action (memory tool)
- `memory({ action: "get_batch", ids: ["id1", "id2", ...] })` — retrieve up to 20 full memory nodes in one call.

### Changed
- **Token budget raised: 10K → 100K** on search and session_context tools.
- **HTTP transport CORS**: `permissive()` → localhost-only origin restriction.
- **Auth token display**: Guarded against panic on short tokens.
- **Dormant state threshold**: Aligned search (0.3 → 0.4) with memory tool for consistent state classification.
- **cross_reference false positive prevention**: Requires 2+ shared words before checking negation signals.

### Stats
- 23 MCP tools, 758 tests passing, 0 failures
- Full codebase audit: 3 parallel agents, all issues resolved

---

## [2.0.0] - 2026-02-22 — "Cognitive Leap"

The biggest release in Vestige history. A complete visual and cognitive overhaul.

### Added

#### 3D Memory Dashboard
- **SvelteKit 2 + Three.js dashboard** — full 3D neural visualization at `localhost:3927/dashboard`
- **7 interactive pages**: Graph (3D force-directed), Memories (browser), Timeline, Feed (real-time events), Explore (connections), Intentions, Stats
- **WebSocket event bus** — `tokio::broadcast` channel with 16 event types (MemoryCreated, SearchPerformed, DreamStarted/Completed, ConsolidationStarted/Completed, RetentionDecayed, ConnectionDiscovered, ActivationSpread, ImportanceScored, Heartbeat, etc.)
- **Real-time 3D animations** — memories pulse on access, burst particles on creation, shockwave rings on dreams, golden flash lines on connection discovery, fade on decay
- **Bloom post-processing** — cinematic neural network aesthetic with UnrealBloomPass
- **GPU instanced rendering** — 1000+ nodes at 60fps via Three.js InstancedMesh
- **Text label sprites** — distance-based visibility (fade in <40 units, out >80 units), canvas-based rendering
- **Dream visualization mode** — purple ambient, slow-motion orbit, sequential memory replay
- **FSRS retention curves** — SVG `R(t) = e^(-t/S)` with prediction pills at 1d/7d/30d
- **Command palette** — `Cmd+K` navigation with filtered search
- **Keyboard shortcuts** — `G` Graph, `M` Memories, `T` Timeline, `F` Feed, `E` Explore, `I` Intentions, `S` Stats, `/` Search
- **Responsive layout** — desktop sidebar + mobile bottom nav with safe-area-inset
- **PWA support** — installable via `manifest.json`
- **Single binary deployment** — SvelteKit build embedded via `include_dir!` macro

#### Engine Upgrades
- **HyDE query expansion** — template-based Hypothetical Document Embeddings: classify_intent (6 types) → expand_query (3-5 variants) → centroid_embedding. Wired into `semantic_search_raw`
- **fastembed 5.11** — upgraded from 5.9, adds Nomic v2 MoE + Qwen3 reranker support
- **Nomic Embed Text v2 MoE** — opt-in via `--features nomic-v2` (475M params, 305M active, 8 experts, Candle backend)
- **Qwen3 Reranker** — opt-in via `--features qwen3-reranker` (Candle backend, high-precision cross-encoder)
- **Metal GPU acceleration** — opt-in via `--features metal` (Apple Silicon, significantly faster embedding inference)

#### Backend
- **Axum WebSocket** — `/ws` endpoint with 5-second heartbeat, live stats (memory count, avg retention, uptime)
- **7 new REST endpoints** — `POST /api/dream`, `/api/explore`, `/api/predict`, `/api/importance`, `/api/consolidate`, `GET /api/search`, `/api/retention-distribution`, `/api/intentions`
- **Event emission from MCP tools** — `emit_tool_event()` broadcasts events for smart_ingest, search, dream, consolidate, memory, importance_score
- **Shared broadcast channel** — single `tokio::broadcast::channel(1024)` shared between dashboard and MCP server
- **CORS for SvelteKit dev** — `localhost:5173` allowed in dev mode

#### Benchmarks
- **Criterion benchmark suite** — `cosine_similarity` 296ns, `centroid` 1.3µs, HyDE expand 1.4µs, RRF fusion 17µs

### Changed
- Version: 1.8.0 → 2.0.0 (both crates)
- Rust edition: 2024 (MSRV 1.85)
- Tests: 651 → 734 (352 core + 378 mcp + 4 doctests)
- Binary size: ~22MB (includes embedded SvelteKit dashboard)
- CognitiveEngine moved from main.rs binary crate to lib.rs for dashboard access
- Dashboard served at `/dashboard` prefix (legacy HTML kept at `/` and `/graph`)
- `McpServer` now accepts optional `broadcast::Sender<VestigeEvent>` for event emission

### Technical
- `apps/dashboard/` — new SvelteKit app (Svelte 5, Tailwind CSS 4, Three.js 0.172, `@sveltejs/adapter-static`)
- `dashboard/events.rs` — 16-variant `VestigeEvent` enum with `#[serde(tag = "type", content = "data")]`
- `dashboard/websocket.rs` — WebSocket upgrade handler with heartbeat + event forwarding
- `dashboard/static_files.rs` — `include_dir!` macro for embedded SvelteKit build
- `search/hyde.rs` — HyDE module with intent classification and query expansion
- `benches/search_bench.rs` — Criterion benchmarks for search pipeline components

---

## [1.8.0] - 2026-02-21

### Added
- **`session_context` tool** — one-call session initialization replacing 5 separate calls (search × 2, intention check, system_status, predict). Token-budgeted responses (~15K tokens → ~500-1000 tokens). Returns assembled markdown context, `automationTriggers` (needsDream/needsBackup/needsGc), and `expandable` memory IDs for on-demand retrieval.
- **`token_budget` parameter on `search`** — limits response size (100-10000 tokens). Results exceeding budget moved to `expandable` array with `tokensUsed`/`tokenBudget` tracking.
- **Reader/writer connection split** — `Storage` struct uses `Mutex<Connection>` for separate reader/writer SQLite handles with WAL mode. All methods take `&self` (interior mutability). `Arc<Mutex<Storage>>` → `Arc<Storage>` across ~30 files.
- **int8 vector quantization** — `ScalarKind::F16` → `I8` (2x memory savings, <1% recall loss)
- **Migration v7** — FTS5 porter tokenizer (15-30% keyword recall) + page_size 8192 (10-30% faster large-row reads)
- 22 new tests for session_context and token_budget (335 → 357 mcp tests, 651 total)

### Changed
- Tool count: 18 → 19
- `EmbeddingService::init()` changed from `&mut self` to `&self` (dead `model_loaded` field removed)
- CLAUDE.md updated: session start uses `session_context`, 19 tools documented, development section reflects storage architecture

### Performance
- Session init: ~15K tokens → ~500-1000 tokens (single tool call)
- Vector storage: 2x reduction (F16 → I8)
- Keyword search: 15-30% better recall (FTS5 porter stemming)
- Large-row reads: 10-30% faster (page_size 8192)
- Concurrent reads: non-blocking (reader/writer WAL split)

---

## [1.7.0] - 2026-02-20

### Changed
- **Tool consolidation: 23 → 18 tools** — merged redundant tools while maintaining 100% backward compatibility via deprecated redirects
- **`ingest` → `smart_ingest`** — `ingest` was a duplicate of `smart_ingest`; now redirects automatically
- **`session_checkpoint` → `smart_ingest` batch mode** — new `items` parameter on `smart_ingest` accepts up to 20 items, each running the full cognitive pipeline (importance scoring, intent detection, synaptic tagging, hippocampal indexing). Old `session_checkpoint` skipped the cognitive pipeline.
- **`promote_memory` + `demote_memory` → `memory` unified** — new `promote` and `demote` actions on the `memory` tool with optional `reason` parameter and full cognitive feedback pipeline (reward signal, reconsolidation, competition)
- **`health_check` + `stats` → `system_status`** — single tool returns combined health status, full statistics, FSRS preview, cognitive module health, state distribution, warnings, and recommendations
- **CLAUDE.md automation overhaul** — all 18 tools now have explicit auto-trigger rules; session start expanded to 5 steps (added `system_status` + `predict`); full proactive behaviors table

### Added
- `smart_ingest` batch mode with `items` parameter (max 20 items, full cognitive pipeline per item)
- `memory` actions: `promote` and `demote` with optional `reason` parameter
- `system_status` tool combining health check + statistics + cognitive health
- 30 new tests (305 → 335)

### Deprecated (still work via redirects)
- `ingest` → use `smart_ingest`
- `session_checkpoint` → use `smart_ingest` with `items`
- `promote_memory` → use `memory(action="promote")`
- `demote_memory` → use `memory(action="demote")`
- `health_check` → use `system_status`
- `stats` → use `system_status`

---

## [1.6.0] - 2026-02-19

### Changed
- **F16 vector quantization** — USearch vectors stored as F16 instead of F32 (2x storage savings)
- **Matryoshka 256-dim truncation** — embedding dimensions reduced from 768 to 256 (3x embedding storage savings)
- **Convex Combination fusion** — replaced RRF with 0.3 keyword / 0.7 semantic weighted fusion for better score preservation
- **Cross-encoder reranker** — added Jina Reranker v1 Turbo (fastembed TextRerank) for neural reranking (~20% retrieval quality improvement)
- Combined: **6x vector storage reduction** with better retrieval quality
- Cross-encoder loads in background — server starts instantly
- Old 768-dim embeddings auto-migrated on load

---

## [1.5.0] - 2026-02-18

### Added
- **CognitiveEngine** — 28-module stateful engine with full neuroscience pipeline on every tool call
- **`dream`** tool — memory consolidation via replay, discovers hidden connections and synthesizes insights
- **`explore_connections`** tool — graph traversal with chain, associations, and bridges actions
- **`predict`** tool — proactive retrieval based on context and activity patterns
- **`restore`** tool — restore memories from JSON backup files
- **Automatic consolidation** — FSRS-6 decay runs on a 6-hour timer + inline every 100 tool calls
- ACT-R base-level activation with full access history
- Episodic-to-semantic auto-merge during consolidation
- Cross-memory reinforcement on access
- Park et al. triple retrieval scoring
- Personalized w20 optimization

### Changed
- All existing tools upgraded with cognitive pre/post processing pipelines
- Tool count: 19 → 23

---

## [1.3.0] - 2026-02-12

### Added
- **`importance_score`** tool — 4-channel neuroscience scoring (novelty, arousal, reward, attention)
- **`session_checkpoint`** tool — batch smart_ingest up to 20 items with Prediction Error Gating
- **`find_duplicates`** tool — cosine similarity clustering with union-find for dedup
- `vestige ingest` CLI command for memory ingestion via command line

### Changed
- Tool count: 16 → 19
- Made `get_node_embedding` public in core API
- Added `get_all_embeddings` for duplicate scanning

---

## [1.2.0] - 2026-02-12

### Added
- **Web dashboard** — Axum-based on port 3927 with memory browser, search, and system stats
- **`memory_timeline`** tool — browse memories chronologically, grouped by day
- **`memory_changelog`** tool — audit trail of memory state transitions
- **`health_check`** tool — system health status with recommendations
- **`consolidate`** tool — run FSRS-6 maintenance cycle
- **`stats`** tool — full memory system statistics
- **`backup`** tool — create SQLite database backups
- **`export`** tool — export memories as JSON/JSONL with filters
- **`gc`** tool — garbage collect low-retention memories
- `backup_to()` and `get_recent_state_transitions()` storage APIs

### Changed
- Search now supports `detail_level` (brief/summary/full) to control token usage
- Tool count: 8 → 16

---

## [1.1.3] - 2026-02-12

### Changed
- Upgraded to Rust edition 2024
- Security hardening and dependency updates

### Fixed
- Dedup on ingest edge cases
- Intel Mac CI builds
- NPM package version alignment
- Removed dead TypeScript package

---

## [1.1.2] - 2025-01-27

### Fixed
- Embedding model cache now uses platform-appropriate directories instead of polluting project folders
  - macOS: `~/Library/Caches/com.vestige.core/fastembed`
  - Linux: `~/.cache/vestige/fastembed`
  - Windows: `%LOCALAPPDATA%\vestige\cache\fastembed`
- Can still override with `FASTEMBED_CACHE_PATH` environment variable

---

## [1.1.1] - 2025-01-27

### Fixed
- UTF-8 string slicing issues in keyword search and prospective memory
- Silent error handling in MCP stdio protocol
- Feature flag forwarding between crates
- All GitHub issues resolved (#1, #3, #4)

### Added
- Pre-built binaries for Linux, Windows, and macOS (Intel & ARM)
- GitHub Actions CI/CD for automated releases

---

## [1.1.0] - 2025-01-26

### Changed
- **Tool Consolidation**: 29 tools → 8 cognitive primitives
  - `recall`, `semantic_search`, `hybrid_search` → `search`
  - `get_knowledge`, `delete_knowledge`, `get_memory_state` → `memory`
  - `remember_pattern`, `remember_decision`, `get_codebase_context` → `codebase`
  - 5 intention tools → `intention`
- Stats and maintenance moved from MCP to CLI (`vestige stats`, `vestige health`, etc.)

### Added
- CLI admin commands: `vestige stats`, `vestige health`, `vestige consolidate`, `vestige restore`
- Feedback tools: `promote_memory`, `demote_memory`
- 30+ FAQ entries with verified neuroscience claims
- Storage modes documentation: Global, per-project, multi-Claude household
- CLAUDE.md templates for proactive memory use
- Version pinning via git tags

### Deprecated
- Old tool names (still work with warnings, removed in v2.0)

---

## [1.0.0] - 2025-01-25

### Added
- FSRS-6 spaced repetition algorithm with 21 parameters
- Bjork & Bjork dual-strength memory model (storage + retrieval strength)
- Local semantic embeddings with fastembed v5 (BGE-base-en-v1.5, 768 dimensions)
- HNSW vector search with USearch (20x faster than FAISS)
- Hybrid search combining BM25 keyword + semantic + RRF fusion
- Two-stage retrieval with reranking (+15-20% precision)
- MCP server for Claude Desktop integration
- Tauri desktop application
- Codebase memory module for AI code understanding
- Neuroscience-inspired memory mechanisms:
  - Synaptic Tagging and Capture (retroactive importance)
  - Context-Dependent Memory (Tulving encoding specificity)
  - Spreading Activation Networks
  - Memory States (Active/Dormant/Silent/Unavailable)
  - Multi-channel Importance Signals (Novelty/Arousal/Reward/Attention)
  - Hippocampal Indexing (Teyler & Rudy 2007)
- Prospective memory (intentions and reminders)
- Sleep consolidation with 5-stage processing
- Memory compression for long-term storage
- Cross-project learning for universal patterns

### Changed
- Upgraded embedding model from all-MiniLM-L6-v2 (384d) to BGE-base-en-v1.5 (768d)
- Upgraded fastembed from v4 to v5

### Fixed
- SQL injection protection in FTS5 queries
- Infinite loop prevention in file watcher
- SIGSEGV crash in vector index (reserve before add)
- Memory safety with Mutex wrapper for embedding model

---

## [0.1.0] - 2025-01-24

### Added
- Initial release
- Core memory storage with SQLite + FTS5
- Basic FSRS scheduling
- MCP protocol support
- Desktop app skeleton
