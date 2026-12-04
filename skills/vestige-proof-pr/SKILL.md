---
name: vestige-proof-pr
description: Generate offline Ed25519 in-toto Statement v1 DSSE Proof-Carrying Pull Requests linking passing local tests and safety receipts to a git tree hash.
---

# Vestige Proof-Carrying PRs

Use this skill when preparing an AI-authored pull request that needs cryptographic proof that local tests passed and safety rules were enforced, verified offline in CI for SOC 2 and EU AI Act audit trails.

## Why Vestige is different

CI logs can be skipped, mocked, or separated from what actually ran during an AI coding session. Vestige binds your local test execution and Operator stop receipts directly to the git tree SHA inside a standard Ed25519 `in-toto` Statement v1 DSSE envelope that verifies offline with zero cloud telemetry.

## Workflow

1. **Run the real test suite cleanly:** Execute the workspace checks without masking exit codes.
2. **Generate a signed proof bundle:** Export the local Strata test witness bound to the current git tree hash using Vestige's proof command or `vestige verify-proof`.
3. **Verify offline in GitHub Actions:** Add `samvallad33/proof-carrying-pr-action@v1` to your repository workflow so every pull request checks the Ed25519 DSSE signature and git tree digest offline before merge.
4. **Record the release receipt:** Anchor the verified commit SHA, parent SHA, changed file ranges, and gate output into Strata with `remember(action="save", ...)`.

## GitHub Action snippet

```yaml
- name: Verify Proof-Carrying PR
  uses: samvallad33/proof-carrying-pr-action@v1
```

## Install

```bash
npx @vestige/init
npx skills add samvallad33/vestige
```
