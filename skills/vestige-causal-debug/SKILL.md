---
name: vestige-causal-debug
description: Trace test failures and regressions backward to exact git commits with Vestige causal_walk and inspect Chesterton Fence guards before modifying protected code.
---

# Vestige Causal Debugging

Use this skill whenever a build breaks, a test fails, or you are about to modify code guarded by a previous bug fix.

## Why Vestige is different

Vector memory plugins retrieve fuzzy text chunks that often miss exact commit SHAs, file paths, or why a subtle bug fix exists. Vestige stores exact code handles and real causal edges in a local BLAKE3 ledger on CPU so debugging starts from recorded history instead of blind guessing.

## Workflow

1. **Stop guessing on failure:** Do not run blind edits right after a stack trace appears.
2. **Walk backward to the cause:** Call `causal_walk(action="walk", from_handle="...")` or `recall(handle="...")` pointed at the failing test, file, or error handle to trace symptom to tool call to commit to prior memory.
3. **Check Chesterton Fence before editing:** Run `causal_walk(action="fence", repoPath="<abs-path>", targets=["<rel-path>"])` to see why guarded lines exist and check for zombie regressions before rewriting code.
4. **Prove and anchor the fix:** After tests pass, call `remember(action="save", files=[...], repo_path="...", content="...")` with exact file and line anchors linking the fix to the root cause.
5. **Retire stale beliefs:** If your fix invalidates an older architectural assumption, call `curate(...)` to supersede or demote the outdated record so future agents stay aligned.

## Install

```bash
npx @vestige/init
npx skills add samvallad33/vestige
```
