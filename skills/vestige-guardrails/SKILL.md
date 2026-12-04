---
name: vestige-guardrails
description: Enforce 102 local Rust PreToolUse safety rules, inspect BLAKE3 Operator stop receipts, and persist standing repository rules across sessions with Vestige.
---

# Vestige Guardrails

Use this skill when working in a repository protected by Vestige so your coding agent stops destructive commands before execution, respects owner directives across sessions, and resolves safety stops cleanly.

## Why Vestige is different

Most coding-agent safety checks rely on asking another cloud model to judge a command or only scan static config files. Vestige runs 102 deterministic rules locally in Rust in under 10 ms at `$0.00` API cost and records every stop into an append-only BLAKE3 ledger called Strata.

## Workflow

1. **Boot session state first:** Call `session(action="start")` before reading files or running shell commands so pinned owner directives and active plans load immediately.
2. **Respect PreToolUse blocks:** Vestige stops destructive operations including `git reset --hard`, `git clean -fdx`, `terraform destroy`, `npm install` without `--ignore-scripts`, hidden `|| true` test exit-code masking, `.env` secret leaks, and concealed Unicode smuggling.
3. **Never try to bypass a stop:** If a command is blocked by Operator, do not add flags like `--no-verify` or shell wrappers. Call `precedent(query="stops")` to inspect the signed BLAKE3 receipt and propose a compliant command.
4. **Scan for secrets before committing:** Run `precedent(query="scan_secrets")` before staging sensitive configuration or deployment changes.
5. **Anchor standing rules:** Save durable project rules with `remember(action="save", ...)` so future sessions compile them into constant-time PreToolUse and Stop enforcement.

## Install

```bash
npx @vestige/init
```

Install this skill across supported agents with:

```bash
npx skills add samvallad33/vestige
```
