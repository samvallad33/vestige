# Vestige Known Limits

Vestige is a deterministic agent-harness safety kernel, causal memory engine, and policy gate. It operates inside the user's coding-agent host lifecycle and is **not** an OS, container, or hypervisor sandbox.

## 1. Threat Model: Same-User Hostile Process

- A hostile process running as the same OS user can bypass harness hooks, invoke syscalls outside the agent host, inspect or tamper with user-writable files, or kill the local daemon.
- To defend against untrusted code execution or hostile same-user binaries, pair Vestige with OS-level isolation such as containers, VMs, dedicated low-privilege users, or kernel sandboxes.

## 2. Opaque Scripts, Makefiles, and Binaries

- Arbitrary scripts, Makefiles, build hooks, and compiled executables cannot be statically proved safe before execution.
- Vestige mitigates opaque writes by comparing protected files on `PostToolUse`, the next `PreToolUse`, and `Stop`/`SubagentStop`. When a rejected value appears it reports the file and holds `Stop`. It never writes, restores or deletes a user's file.
- A script can still write to a forbidden path or outside the repository. Those writes, and external network effects, are not prevented or undone.

## 3. Loopback Dashboard Default Read Access

- To preserve compatibility with existing local dashboards and tooling, `GET /api/*` requests from same-machine loopback hosts without `Sec-Fetch-Site: cross-site` remain readable without a Bearer token by default.
- Cross-site `Sec-Fetch-Mode: navigate` on `/api/*` and `/ws` is rejected with `403`.
- Unauthenticated WebSocket upgrades without a matching same-origin `Origin` header are rejected with `401`, and portless `http://[::1]` origins are rejected.
- All mutating dashboard endpoints always require `Authorization: Bearer <token>` or matching same-origin browser context.
- Set `VESTIGE_DASHBOARD_REQUIRE_READ_AUTH=1` to require `Authorization: Bearer <token>` on all non-health `/api/*` reads and all WebSocket upgrades.

## 4. Stop Persistence and Host Limits

- On `Stop` and `SubagentStop`, Vestige never gives up on an open debt: there is no bounded escape, no block cap, and no timer. Every block returns the block number, every open debt with its exact clearing call, and `Take the next step now.`
- Claude Code itself ends a turn after 8 consecutive Stop blocks with no tool call, so no hook can hold a single turn forever. The debt stays open in Vestige, re-appears on the next `SessionStart`, and blocks again on the next `Stop` until it is cleared or the owner waives it in a terminal with `vestige waive <id>`.
- Hosts with no `Stop` event cannot enforce `Stop` debts.
- Edits made inside a script outside the watched files are only caught at commit.

## 5. Legacy Store Adoption

- Stores created before `head.sig` or using the older 104-byte segment trailer fail closed by default.
- Set `VESTIGE_ADOPT_LEGACY_HEAD=1` only when intentionally opening a verified copy of an older store for inspection or migration.

## 6. Remaining Open Audit Items

The following lower-priority findings from the fail-open audit remain open and are tracked for future releases:

- `crates/vestige-mcp/src/tools/reflex/shell_ast.rs`: non-read-only fallback parity for rare shell constructs.
- `crates/vestige-mcp/src/cognitive_kernel.rs`: persistent cross-restart anchor drift baselines and missing-file drift alerts; strict non-forged owner voice derivation across legacy helpers.
- `crates/vestige-hook/src/egraph_fence.rs`: recursion depth cap on pathologically nested `${a:-${a:-...}}` parameter expansions.
- `crates/strata/src/log.rs`: unsigned active crash window up to `MAX_BATCH_FRAMES` (64 frames) retained for crash recovery; `verify_path` full re-derivation sweep.
- `crates/vestige-core/src/codebase/decision_why.rs`: language-aware AST/lexer matching for rejected alternatives instead of token/quote matching.
- `crates/vestige-mcp/src/tools/reflex/lease.rs`: parsed-argv matching for lease command deny/mutex lists.
- `integrations/python/pyproject.toml`: legacy Python integration package remains at `3.0.0a1`; official workspace crates, npm packages, `vestige-client`, `vestige-client-py`, and Claude plugin manifest are aligned at `7.2.4`.

## 7. Deferred to v7.2.5

- `model_decision` sensitive-intention check and `pr_handles` citation checks in `crates/vestige-mcp/src/tools/reflex/enforce.rs`.
- `invalid_flag_locks` and `verify_effect_snapshots` symlink cache key alignment in `crates/vestige-mcp/src/tools/reflex/enforce.rs`.
- Additional `OP-005` bare `.git/hooks` mutator checks in `crates/vestige-hook/src/main.rs`.
- Remaining lower-priority Reflex items: `enforce.rs` per-file `RepoScope` edge cases on non-git folders, `reflex.rs` `admit_injection` legacy `chars` migration after session restart, and `witness.rs` non-Bash host exit-code coverage.
- Documentation reconciliation between 11 core numbered Operator gates `OP-001` through `OP-011` plus named fail-closed Reflex rules and legacy 102-rule references across docs.
