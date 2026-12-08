---
name: vestige-protocol
description: Operational runbook for driving Vestige's six MCP tools (session, remember, recall, causal_walk, curate, precedent) and resolving hard PreToolUse/Stop gates cleanly.
---

# Vestige Nervous System Runbook

Use this skill when resolving a Vestige hard gate (`[BOOT]`, `[INTENTION]`, `[FENCE/LABILE]`, `[CURATE]`, `[PRECEDENT]`, `[CC-013..CC-016]`, or `Anti-Spiral Stage 1/2`).

## Gate Resolution Cheat Sheet

| Gate / Block | Exact Next Call |
| :--- | :--- |
| `[BOOT]` | `session(action="start")` |
| `[INTENTION]` | `session(action="intention", params={"action": "set", "description": "..."})` |
| `[FENCE/LABILE]` | `causal_walk(action="fence", repoPath="<abs>", targets=["<rel>"])` |
| `[CURATE]` | `curate(action="edit" | "demote" | "suppress", ...)` |
| `[PRECEDENT]` | `precedent(query="stops")` (or `precedent(query="scan_secrets")` before committing sensitive edits) |
| `[CC-013]` | Run `<cli> --help` before retrying flags |
| `[CC-014]` | Replace offline `research` with `invoke_subagent(TypeName="browser", Model="flash", ...)` |
| `[CC-015]` | Use `Model="flash"` when invoking `browser` subagents |
| `[CC-016]` | Replace `curate(action="update", ...)` with `curate(action="edit", ...)` |
| `Anti-Spiral Stage 1` | `causal_walk(action="walk", from_handle="...")` or `recall(...)` |
| `Anti-Spiral Stage 2` | `search_web(...)` or parallel `invoke_subagent(TypeName="browser", Model="flash", ...)` |
| `Stop` unpaid edits | Re-run failed checks until green, then `remember(action="save", files=[...], repo_path="...", content="...")` |
| Rust PR/diff audit | Run [`agents/rust-auditor.md`](../../../../../../agents/rust-auditor.md) & [`docs/RUST_QUALITY_GATE.md`](../../../../../../docs/RUST_QUALITY_GATE.md) (`./scripts/quality_gate.sh`) |
