# How Vestige Hooks and Strata Work in a Live Session

Most memory tools wait for the model to remember to call a save tool, and most guardrails ask a second LLM to judge a command after the model has already drifted. Vestige takes a different approach by wiring a small native Rust hook binary called `vestige-hook` directly into your coding agent's lifecycle alongside an append-only BLAKE3 hash-chained store called Strata.

Every rule check runs locally on your machine in single-digit milliseconds without calling an external model or sending code to a cloud server.

## 1. Before a dangerous command ever executes

When Claude Code, Cursor, Windsurf, Codex CLI, or Antigravity tries to run a shell command or edit a file, the `PreToolUse` hook intercepts the call before anything touches your repository. Here is what a blocked call looks like in practice:

```text
Agent attempts: git reset --hard HEAD~1
Vestige hook:   BLOCKED (OP-004): `git reset --hard` wipes uncommitted work.

Agent attempts: npm install suspicious-pkg
Vestige hook:   BLOCKED (OP-SUPPLY-CHAIN): installing packages without `--ignore-scripts`
                can run untrusted lifecycle scripts. Pass `--ignore-scripts` first.

Agent attempts: cargo test || true
Vestige hook:   BLOCKED (OP-TEST-INTEGRITY): `|| true` hides real test failures.
                Run the check directly and inspect its real exit code.
```

Across 102 deterministic rules (`OP-000` through `OP-114`), `vestige-hook` catches destructive git resets and forced pushes, cloud teardown commands like `terraform destroy` or `kubectl delete`, database resets, secret leaks, DNS or webhook exfiltration, slopsquatting package installs, and hidden test exit masking before they happen. Every allow and block decision is appended to a local hash-chained `GateReceipt` log.

## 2. Standing rules and project history save automatically

Developers should not have to remind an agent to remember a rule. When you tell your agent something like "never touch production migrations without a backup" or "always run `cargo check -p vestige-mcp` before committing," the `PreInvocation` hook detects the standing rule and automatically saves it to Strata as a pinned owner directive before the agent replies.

At the start of every session and turn, Vestige loads your pinned rules, active intentions, and relevant prior fixes back into context automatically. When you make a git commit, the post-commit hook writes a commit receipt into Strata anchored to the commit SHA and modified files so future sessions know which commit changed which lines.

## 3. Guarded files and debugging loops

Two runtime mechanisms stop agents from repeating yesterday's mistakes:

- **Chesterton's Fence before edits:** When an agent tries to modify lines guarded by a pinned decision or a past bug-fix commit, the pre-edit hook blocks the write until the agent runs `causal_walk` to inspect why those lines exist.
- **Anti-Spiral protection:** When commands or tool calls start failing repeatedly, the hook blocks blind trial-and-error edits and shell fishing, forcing the agent to trace the failure in Strata or inspect real documentation first.

## 4. No silent turn endings

When an agent finishes editing files and tries to end its turn, the `Stop` hook verifies that every new commit has a structured receipt on the log and that failed tool calls were properly resolved. If a commit was made without recording what changed and why, the turn is blocked until the receipt is written to Strata.

## 5. Offline proof-carrying pull requests

When your agent runs tests from `.vestige/witness.toml`, Vestige records a signed witness tying the command, exit code, and git tree hash inside a standard in-toto Statement v1 DSSE envelope signed with an Ed25519 `did:key`. In CI, `samvallad33/proof-carrying-pr-action` runs `vestige-verify-proof` completely offline against your base branch's pinned keys and blocks the merge if the tree has no green witness.
