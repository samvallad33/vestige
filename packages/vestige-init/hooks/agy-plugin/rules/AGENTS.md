# Vestige Cognitive Protocol

Vestige enforces deterministic local memory, causal proof, and fail-closed safety gates on every tool call via six MCP tools (`session`, `remember`, `recall`, `causal_walk`, `curate`, `precedent`).

## Hard Rules (Enforced by Hooks)
- **Boot & Intentions:** `session(action="start")` hydrates repo-scoped invariants before edits. Editing 3+ source files requires an active `session(action="intention", ...)`.
- **Pre-Edit Fence & Labile Anchors:** When a file is guarded by a Chesterton's Fence or drifted anchor, inspect it with `causal_walk(action="fence", ...)` or `recall(...)` before modifying.
- **Zero-Guessing Debugging:** On any build/test/runtime failure, run `causal_walk` or `recall` first. If local history has 0 matches or the failure repeats, escalate to `search_web` or parallel `browser` subagents (`Model="flash"`) for external/docs/UI errors. Never guess CLI flags after an invalid-option failure — inspect `--help` or source first.
- **Closed Learning Loop:** Anchor every architectural decision and verified fix via `remember(action="save", ...)` with exact `files` and `repo_path`. Resolve any contradicting or retired memory via `curate(...)` before mutating further.
- **Operator Compliance:** Never bypass a stopped command. Call `precedent(query="stops")` to inspect the signed receipt before proposing a compliant alternative.
