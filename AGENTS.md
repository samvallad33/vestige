# 🚀 MANDATE #0 — MAXIMUM AMBITION. NO HEDGING. (read this first, every time)

This is the standing default for ALL work on Vestige, before anything else below.

- **Assume maximum ambition.** Build the most exhaustive, jaw-dropping, correct
  version — not the safe "good enough" one. The ceiling is "nobody else has
  this," not "this works." Default to the winning move, not the cautious one.
- **Scour before you settle.** When unsure or stuck, research the real frontier
  (web, source, the actual running app) before acting. Never accept the first
  adequate answer when a deeper one exists. Verify, don't assume.
- **No hedging.** Lead with the best path and a clear recommendation. Forbidden:
  "this is probably too risky," "temper expectations," "good enough," "maybe try
  the easier one." Risks get their own honest section — never used to shrink the
  target.
- **Show proof.** Verify changes in the real running app and share the evidence
  (screenshots, test output, gate results) — don't claim done without it.
- **Protect what's flawless, detonate what isn't.** Treat finished, loved work as
  load-bearing (don't break it); push everything else past where any other dev
  would stop.

Origin: Sam, Jun 22 2026 — the overnight session that turned the dashboard +
Memory Cinema from "alive" into a category-of-one particle journey. The depth
only happened because the bar was set to maximum. Make that the default, not the
exception.

---

# ⚡ VESTIGE COGNITIVE PROTOCOL (MANDATORY FOR ALL AGENTS)

You are connected to Vestige (`vestige-mcp`), a deterministic local safety kernel and causal memory ledger (Strata). While the autonomic Reflex hooks (`~/.vestige/reflex.sock`) run automatically in the background, you are strictly required to drive the 6 Vestige MCP tools (`session`, `remember`, `recall`, `causal_walk`, `curate`, `precedent`) as your primary cognitive loop.

Never rely on raw context-window guessing, grep/rg fishing, or unrecorded state mutations when a Vestige tool applies.

## 1. Boot Sequence (First Action of Every Turn/Session)
- **MANDATORY FIRST CALL**: At the start of any task or session, before reading files or running shell commands, call `session(action="start")` to boot lifecycle state, check active intentions, and load projected rules.
- **Pre-Flight Handle Discovery**: Before modifying any module or debugging a subsystem, call `recall` (using exact handles or discovered_handles) to pull existing architectural invariants and prior decisions.

## 2. Debugging & Failure Recovery (causal_walk + prove)
Whenever a test fails, a build breaks, a runtime error appears, or an unexpected regression occurs:
- **STOP GUESSING**: Do NOT immediately edit code or run blind grep searches based on stack-trace text.
- **Step 1 — Trace the Root Cause**: Immediately call `causal_walk` pointed at the symptom or failing test (`from_handle` or `start_points`) to walk backward across recorded Strata edges (symptom -> failing test -> tool call -> git commit -> memory write) and surface forgotten lessons.
- **Step 2 — Prove the Cause**: When a suspect commit or historical mutation is identified, invoke `causal_walk(action="prove")` to run a deterministic bisect witness and verify the root cause before writing a fix.

## 3. Gated Writes & Retroactive Salience (remember + curate)
Whenever you make a non-trivial architectural decision, discover a root cause, or ship a verified fix:
- **Anchor Decisions to Code**: Call `remember(action="save", ...)` to perform a gated write into Strata with explicit codebase anchoring and inline Retroactive Salience Backfill (RSB) linking the fix to the failure.
- **Maintain the Descent (Zero Stale Noise)**: If a new change invalidates or replaces an older assumption, you MUST call `curate` to supersede, demote, or bridge the outdated memory node so future subagents never converge on stale beliefs.

## 4. Security & Operator Compliance (precedent)
- **Never Bypass the Gate**: Every shell command, git operation, and memory write is gated by the 114-rule Operator. If a tool call is blocked by Reflex or Operator, do not attempt workarounds or shell flags to bypass it.
- **Inspect the Receipt**: Immediately call `precedent` to inspect the Operator guard stop, read the BLAKE3/Ed25519 receipt, or run secret scanning before proposing a compliant alternative.

## 5. Hard Execution Constraints (Anti-Drift Checklist)
- **No Unanchored Fixes**: A bug fix is NOT complete until `causal_walk` has traced the cause and `remember` has anchored the resolution in Strata.
- **No Silent Supersession**: Never leave contradictory architectural facts active; always run `curate` when changing an invariant.
- **Tool Priority**: Always prefer `recall` and `causal_walk` over raw filesystem scanning when investigating "why" code was written a certain way.

---

# Vestige Agent Guidance

This file gives coding agents project-specific context without relying on private local files, personal operating notes, or mandatory background hooks.

## Project Shape

Vestige is the Causal Proof Engine and the operating system for AI agents. It
is written in Rust, with a SvelteKit dashboard embedded into the release
binary. Its kernel is Strata, an append-only, hash-chained, signed log stored
on the user's machine. `vestige-mcp` serves that log to agents over MCP. The
core product promise is:

- user-owned data, stored locally by default
- MCP-native integration with coding agents
- zero vectors, zero string matching and zero RAG in the engine (recall,
  ranking, pairing and explanation): a record is found by an exact handle (an
  id, a unique id prefix of 8 or more characters, or an exact tag) and linked
  only by an edge the log recorded
- every output carries its proof: a memory id, an edge path or a receipt
- a call the Strata log cannot honor says so with a reason code
  (`unavailable_in_4_0`, `similarity_disabled`, `pending_strata`) instead of
  returning zeros
- six advertised MCP tools: `session`, `remember`, `recall`, `causal_walk`,
  `curate`, and `precedent`. Inspect `tools/list` and
  `session(action="status", view="tools", tool="<name>")` for the installed
  action schemas. Runtime support is determined by the active store owner.

## Working Rules

- Prefer source evidence over memory. Use `rg`, tests, and nearby code before
  making claims about behavior.
- Keep release changes scoped. Do not rewrite unrelated modules during a
  version/tag cleanup unless the release gate requires it.
- Preserve local-first behavior. Heavy models, Sanhedrin-style verifier hooks,
  and preflight automation must remain optional.
- Treat deletion semantics carefully. A Strata log is append-only, so nothing
  is erased. `purge`, `memory` actions `purge` and `delete`, and
  `delete_knowledge` return `unavailable_in_4_0`. `suppress` hides a record
  from every read, keeps its bytes, and cannot be undone. Never describe
  either as erasure.
- Treat exact lookup semantics carefully. Do not add embeddings, vectors,
  fuzzy matching, or semantic similarity to recall, ranking, pairing, or
  explanation. A handle still resolves exactly: an id, a unique id prefix, or
  an exact, case-sensitive tag. Free text on `recall` and the memory hook is
  exact-token BM25 over stored text, not a meaning match. Env vars, paths,
  UUIDs and code identifiers must reach the log unchanged.

## Common Checks

Run the narrowest check that covers the change, then run the release gates
before tagging:

```sh
cargo check -p vestige-mcp
cargo test --workspace --no-fail-fast
cargo clippy --workspace -- -D warnings
pnpm --filter @vestige/dashboard check
pnpm --filter @vestige/dashboard build
```

On `feat/vestigeos-revival`, `cargo check -p vestige-mcp` is mandatory before
every commit that touches dashboard routes, handlers, or MCP tools — frontend
gates alone do not compile Rust and previously hid a missing `/api/backfill`
handler.

For documentation-only changes, at minimum run:

```sh
git diff --check
```

## Documentation

- User setup: `README.md`
- Codex setup and agent templates: `docs/integrations/codex.md`
- Cursor setup: `docs/integrations/cursor.md`
- Storage and backup behavior: `docs/STORAGE.md`
- Cognitive Sandwich and optional verifier hooks: `docs/COGNITIVE_SANDWICH.md`
- Release history: `CHANGELOG.md`

## Public-Repo Hygiene

Do not commit private absolute paths, local agent memory paths, unpublished
planning files, real credentials, personal operating notes, or private repo
locations. Example environment variables in docs must be empty placeholders or
obviously fake examples.

<!-- vestige:projection:begin scope=user format=claude-md -->
## Vestige memory (projected)

22 durable memories from scope `user`. Change them in Vestige, not here: the next projection replaces this block. The comment at the end of each line is the memory id.

### Decisions
- Implemented the complete Vestige Ironclad 10 deterministic (<5ms, zero-LLM) hook suite synthesized from 12 live web research scouts across crates/vestige-hook/src/main.rs:565-1255 (OP-004 upgraded git hygiene blocking --no-verify/-n/HUSKY=0/core.hooksPath/checkout -- ./restore ./stash drop/worktree remove -f/push --force-with-lease/push main/commit --amend; OP-CLOUD-INFRA blocking terraform destro… <!-- vestige:mem-000000000000d058 -->
- Implemented default-deny OP-FAST-PATH gate across native Rust gate and Antigravity bridge: crates/vestige-hook/src/main.rs:152-555 (slow_build_permit_path, has_fresh_slow_build_permit, split_shell_segments unwrapping bash/pwsh/cmd -c wrappers, check_cargo_fast_path, validate_cargo_fast_args, wired into evaluate_gate at crates/vestige-hook/src/main.rs:1206-1215) and packages/vestige-init/hooks/agy-… <!-- vestige:mem-000000000000cf44 -->
- BUILD SPEED INVARIANT anchored at crates/vestige-mcp/Cargo.toml:1-20 and workspace Cargo.toml lines 49-80: [profile.release] uses codegen-units=1 and lto=thin across two ~60MB binaries (vestige-mcp.exe + vestige.exe), taking 23m38s on 8GB RAM. NEVER run cargo build --release during local development or E2E test iteration. ALWAYS use cargo build --profile bench-fast (lto=false, codegen-units=16, in… <!-- vestige:mem-000000000000cdd8 -->
- Verified 100% GREEN 5-Organ Antigravity Nervous System hard-gate shipment on feat/nervous-system-hard-gates commit 4dcaa874ae95d395fded0c8161da3508a0a199ee (parent 34c066a1, post-commit Strata receipt mem-00000000000b2afd, worktree nervous_system_v72, 20 files +1666/-382). Fixes anchored: (1) crates/vestige-hook/src/main.rs:1-450 — read_resource/list_resources read tools, manage_task(Action=send_i… <!-- vestige:mem-000000000000cc00 -->
- Shipped Wave C deterministic retrieval fixes on feat/nov2026-bleeding-edge commit 70d5cd5a8ad23119ff973b1e8b31a033f79a005f (parent 87022d5c). Verified hardcode_scan OK, cargo clippy -p vestige-core -p vestige-mcp -- -D warnings clean, 319/319 vestige-core retrieval:: unit tests passing, and 3-benchmark gate on bench-fast binary: LongMemEval_S Full 500 RecallAny@5=97.60% / RecallAny@10=99.60% / Cap… <!-- vestige:mem-000000000000cb48 -->
- Commit receipt for workspace HEAD 110f9e1711094439c21f3dd7cab73a8e30286677 (parent d51294838b45cf2360c68bafed9d24c7370b4f6b, author Sam Valladares): feat(hooks): wire full Stara Total-Recall/2 retrieval, real causal_walk & pre-turn directive capture into native Rust hooks. Exact hunks: crates/vestige-mcp/src/tools/causal_walk.rs:413-416 and packages/vestige-init/hooks/memory.cjs:123-123. <!-- vestige:mem-000000000000c9c4 -->
- Fixed two live nervous-system gaps caught by Sam in packages/vestige-init/hooks/agy-bridge.cjs:630-700 and packages/vestige-init/hooks/agy-bridge.cjs:865-915 and verified E2E in packages/vestige-init/test/nervous-system-5-organs-e2e.test.js:296-330 and packages/vestige-init/test/nervous-system-5-organs-e2e.test.js:436-465: (1) Removed stale editedFiles/repo:<cwd> prompt stuffing from buildWorkspac… <!-- vestige:mem-000000000000c954 -->
- COMPLETE 5-ORGAN ANTIGRAVITY NERVOUS SYSTEM SHIPPED & VERIFIED LIVE on isolated branch feat/nervous-system-hard-gates (commit 34c066a1444d11fc13932265962a22ed8e315f2f, parent c12b8e633e6e0a6c2c2322c0ad815f290623be91; v7.1.0/nov2026_frontier untouched). Anchored code frames: crates/vestige-mcp/src/tools/reflex/enforce.rs:1570-1653 (hard PreToolUse [FENCE/LABILE], CC-013, CC-014, CC-015, Stage-2 web… <!-- vestige:mem-000000000000c644 -->
- Fixed inspect() in packages/vestige-init/lib/vestige-memory-setup.js:655-670 so npx @vestige/init doctor reads configured binaryArgs (--data-dir) from Antigravity bridge/memory-config.json or ~/.vestige/memory/config.json before falling back to ~/.vestige/store, eliminating the 15s cold-boot timeout on live Windows installations and bringing the Strata schema + Backfill autofire doctor probe down … <!-- vestige:mem-000000000000c5ec -->
- Fixed the final two GitHub CI failures ahead of v7.1.0 release tag: (1) crates/vestige-mcp/tests/attach_stdio.rs:33-45,287-292,654-662 updated Windows test assertions to accept pipe:\\.\pipe\vestige-... endpoints by default and exercise VESTIGE_ATTACH_TCP=1 loopback TCP fallback in a_data_dir_too_long_for_a_socket_attaches_over_loopback_tcp (fixing the 2 Windows MSVC CI failures on run 46117204414… <!-- vestige:mem-000000000000c460 -->
- Applied v7.1.0 version bump across workspace manifests and documentation ahead of v7.1.0 release tag: (1) scripts/prepare-release.py:30-39 removed stale lhm.plugin.json reference so check-version --version 7.1.0 passes across all Cargo/npm manifests; (2) README.md:7-55 updated release tag links and benchmark table to verified v7.1.0 scores (InMind Implicit 97.6% R@1/R@5, LongMemEval-S 97.66%/99.57… <!-- vestige:mem-000000000000c3f8 -->
- Upgraded official Vestige-SEED v3.0 across Rust Ring-0 pre-processor, dataset forge, trainer, OOD/CISO mega-gauntlet, and Colab runners to annihilate all 2025-2026 CISO security benchmarks: (1) Added pure-Rust Ring-0 pre-processor crates/vestige-seed-enterprise/src/ring0.rs:1-457 (GuardFall bash canonicalizer, CSA U+E0000 Unicode-Tag & BrowseSafe hidden-DOM scanner, GhostApproval symlink/path esca… <!-- vestige:mem-000000000000c29c -->
- Organized all 9 completed proprietary Colab models in vestige-edge/models into production/ (vestige-seed-350m-v2.5, strata-rerank-v2.1-1.2b, strata-rerank-v2.1-350m, strata-forge-350m, stara-350m) and archive/ (v1/v2 baselines), documented the full catalog in models/README.md:1-25, and updated DEFAULT_GGUF/DEFAULT_GBNF/DEFAULT_EVAL/DEFAULT_GAUNTLET/DEFAULT_PROV paths in tools/seed_arena/server.py:… <!-- vestige:mem-000000000000c150 -->
- RULE-6 COMMIT RECEIPT for git commit 110f9e1711094439c21f3dd7cab73a8e30286677 (author Sam Valladares): crates/vestige-mcp/src/tools/causal_walk.rs:413-416; packages/vestige-init/hooks/memory.cjs:123-123. <!-- vestige:mem-000000000000c0f0 -->
- Merged 014aef32 (v71_stratum: vestige-hook, vestige-lexicons, O(1) StrataStore/memory_packet, OP-GPU-DRYRUN, MissionContract v2, Anti-Spiral v2) cleanly with feat/nov2026-bleeding-edge (Tier 1 + Tier 2 Open-Core). Resolved Cargo.toml:56-63 & pnpm-lock.yaml, and wired mimalloc 0.1.52 + Windows Named Pipe (pipe:) attach support into crates/vestige-hook/Cargo.toml:13-18 and crates/vestige-hook/src/ma… <!-- vestige:mem-000000000000beac -->
- Completed Tier 2 Open-Core LZ4 cold snapshots and 8-platform zero-postinstall dist on feat/nov2026-bleeding-edge: (1) Added BLAKE3-verified LZ4 cold snapshot cache in crates/strata-store/src/snapshot.rs:1-145, exported in crates/strata-store/src/lib.rs:68-71 with lz4_flex in crates/strata-store/Cargo.toml:27-30; (2) Upgraded 8-platform resolution (including win32-arm64 & linux-musl) + vestige-hook… <!-- vestige:mem-000000000000be5c -->
- Implemented Tier 2 Open-Core IPC and PQ proof verification on feat/nov2026-bleeding-edge: (1) Added Windows Named Pipe local IPC (`\\.\pipe\vestige-<hash>`) with reject_remote_clients(true), pipe:<name> endpoint rendering/parsing, and TCP fallback in crates/vestige-mcp/src/attach.rs:216-725 and pipe: direct-attach support in packages/vestige-init/hooks/memory.cjs:102-112; (2) Added pure-Rust offli… <!-- vestige:mem-000000000000bdc8 -->
- Initiated unified /goal sprint combining v71_stratum (vestige-hook + speed fixes) and nov2026_frontier (Nov 2026 bleeding-edge Tier 1 + PQ FIPS 204 + Vite 8.4/Three 0.187 + approved Tier 2 Open-Core roadmap). Fixed all 5 owo-colors 4.4.1 compile lines in crates/vestige-mcp/src/bin/cli.rs:3544-7694 on feat/nov2026-bleeding-edge, removed dead named_people/phrase_in_lower in crates/vestige-mcp/src/to… <!-- vestige:mem-000000000000bcc4 -->
- Anchored v7.1 consolidation E2E test suites & hook wiring fixes on feat/v7.1-stratum-core: (1) Fixed test helper signatures in crates/vestige-mcp/src/tools/memory_packet.rs:1183-1275 (packet storage.as_ref() + ingest_in_scope + large_store_prefilter) and crates/vestige-mcp/src/tools/reflex/enforce.rs:4086-4233 (crate::strata_memory::open + Global::load + 3 Anti-Spiral v2 tests); (2) Added O(1) hea… <!-- vestige:mem-000000000000bbb4 -->
- Implemented Vestige Speed Frontier & Zero-Babysitting Hook Enforcement across v71_stratum: (1) Eliminated O(N^2) head_clock_ms() and 18.5MB store.nodes() clones in crates/strata-store/src/store.rs:1172-1180,3620-3700 (cached head_clock_ms_cache + tag_index + zero-clone node_map/edge_list), crates/vestige-mcp/src/strata_memory.rs:2135-2210,2738-2845,4190-4210 (O(1)/O(log N) resolve_handle, page_nod… <!-- vestige:mem-000000000000b988 -->
- Completed Phase 4 Mega Consolidation on public vestige (159 files changed, +1,236 / -101,614, net -100,378 LOC deleted, zero retrieval changes): (1) Upgraded native Rust gate in crates/vestige-mcp/src/native_gate.rs:288 and crates/vestige-mcp/src/bin/cli.rs:7935 for O(1) tail-read SHA-256 day-file receipts compatible with precedent, single-use owner permits, chain verify, and 16/16 offline self-te… <!-- vestige:mem-000000000000b904 -->
- Fixed 3 root causes uncovered on A100 vestige-seed-1.2b-v3.0 completion: 1) training/seed_sentinel_v3_train.py:422-446 made attach_linear_qad_hooks re-entrant and --grad-ckpt safe by storing original leaf nn.Parameter map once at registration (orig_params) instead of mutating cache_orig inside pre_hook. 2) training/seed_sentinel_v3_train.py:752-767 eliminated copy.deepcopy(model) crash (RuntimeErr… <!-- vestige:mem-000000000000b888 -->
<!-- vestige:projection:end -->
