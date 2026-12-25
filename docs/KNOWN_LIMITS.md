# Vestige Known Limits

Vestige is a deterministic agent-harness safety kernel, causal memory engine, and policy gate. It operates inside the user's coding-agent host lifecycle and is **not** an OS, container, or hypervisor sandbox.

## 1. Threat Model: Same-User Hostile Process

- A hostile process running as the same OS user can bypass harness hooks, invoke syscalls outside the agent host, inspect or tamper with user-writable files, or kill the local daemon.
- To defend against untrusted code execution or hostile same-user binaries, pair Vestige with OS-level isolation such as containers, VMs, dedicated low-privilege users, or kernel sandboxes.

## 2. Opaque Scripts, Makefiles, and Binaries

- Arbitrary scripts, Makefiles, build hooks, and compiled executables cannot be statically proved safe before execution.
- Vestige mitigates opaque writes by capturing pre-call snapshots of protected files, diffing disk state on `PostToolUse`, next `PreToolUse`, and `Stop`/`SubagentStop`, restoring only the violated file while keeping unrelated user edits, and archiving removed bytes under `<data_dir>/reflex/reverted/`.
- Side effects outside the repository worktree or external network effects initiated by an already-admitted script are outside snapshot revert coverage.

## 3. Loopback Dashboard Default Read Access

- To preserve compatibility with existing local dashboards and tooling, `GET /api/*` requests from same-machine loopback hosts without `Sec-Fetch-Site: cross-site` remain readable without a Bearer token by default.
- Cross-site `Sec-Fetch-Mode: navigate` on `/api/*` and `/ws` is rejected with `403`.
- Unauthenticated WebSocket upgrades without a matching same-origin `Origin` header are rejected with `401`, and portless `http://[::1]` origins are rejected.
- All mutating dashboard endpoints always require `Authorization: Bearer <token>` or matching same-origin browser context.
- Set `VESTIGE_DASHBOARD_REQUIRE_READ_AUTH=1` to require `Authorization: Bearer <token>` on all non-health `/api/*` reads and all WebSocket upgrades.

## 4. Bounded Stop Escape

- On `Stop` and `SubagentStop`, unpaid debts such as `[UNSAVED-EDITS]`, unpaired failures, or unreceipted commits block up to two consecutive attempts per agent before allowing a bounded escape so the host cannot deadlock forever.
- Every bounded escape is recorded as an `OVERDUE` intention in Strata and surfaced through `systemMessage`.

## 5. Legacy Store Adoption

- Stores created before `head.sig` or using the older 104-byte segment trailer fail closed by default.
- Set `VESTIGE_ADOPT_LEGACY_HEAD=1` only when intentionally opening a verified copy of an older store for inspection or migration.

## 6. Remaining Open Audit Items

The following lower-priority findings from the fail-open audit remain open and are tracked for future releases:

- `crates/vestige-mcp/src/tools/reflex/shell_ast.rs`: non-read-only fallback parity for rare shell constructs.
- `crates/vestige-mcp/src/cognitive_kernel.rs`: persistent cross-restart anchor drift baselines and missing-file drift alerts; strict non-forged owner voice derivation across legacy helpers.
- `crates/vestige-hook/src/rules/compiler.rs`: rejecting arbitrary non-compiling prose lines inside `RULE:` blocks and supporting additional unit types beyond currency thresholds.
- `crates/vestige-hook/src/egraph_fence.rs`: recursion depth cap on pathologically nested `${a:-${a:-...}}` parameter expansions.
- `crates/strata/src/log.rs`: unsigned active crash window up to `MAX_BATCH_FRAMES` (64 frames) retained for crash recovery; `verify_path` full re-derivation sweep.
- `crates/vestige-core/src/codebase/decision_why.rs`: language-aware AST/lexer matching for rejected alternatives instead of token/quote matching.
- `crates/vestige-mcp/src/tools/reflex/lease.rs`: parsed-argv matching for lease command deny/mutex lists and cross-process locking on `consume_steers`.
- `integrations/python/pyproject.toml`: legacy Python integration package remains at `3.0.0a1`; official workspace crates, npm packages, `vestige-client`, `vestige-client-py`, and Claude plugin manifest are aligned at `7.2.3`.
