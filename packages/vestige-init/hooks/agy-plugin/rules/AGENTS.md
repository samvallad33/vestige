# Vestige Cognitive Protocol

Vestige enforces deterministic local memory, causal proof, and fail-closed safety gates on every tool call via three MCP tools (`recall`, `causal_walk`, `remember`).

## Hard Rules (Enforced by Hooks)
- **Boot & Intentions:** Repo-scoped invariants hydrate automatically on session boot or via `causal_walk` / `recall`. Editing 4+ source files or supply-chain files requires an active intention recorded with `remember(node_type="intention", content="...", ...)`.
- **Pre-Edit Fence & Labile Anchors:** When a file is guarded by a Chesterton's Fence or drifted anchor, inspect it with `causal_walk(action="fence", ...)` before modifying.
- **Zero-Guessing Debugging:** On any build/test/runtime failure, run `causal_walk` or `recall` first. If local history has 0 matches or the failure repeats, escalate to `search_web` or parallel `browser` subagents (`Model="flash"`) for external/docs/UI errors. Never guess CLI flags after an invalid-option failure; inspect `--help` or source first.
- **Closed Learning & Research Loop:** Anchor every code change via `remember(content=..., files=[...], repo_path=..., decision_why={...})` and every external research lookup via `remember(content=..., source=..., evidence=..., implication=...)`. Supersede or close stale/contradicting beliefs via `remember(..., supersedes=[...])` or `remember(..., closes=[...])`.
- **Operator Compliance:** Never bypass a stopped command. Call `recall(query="op-receipt")` or `causal_walk(...)` to inspect the signed receipt before proposing a compliant alternative.
