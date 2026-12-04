# Using Vestige with Cline and Kilo Code

Vestige gives Cline and Kilo Code exact code-anchored cross-session memory, root-cause tracing with `causal_walk`, and local secret scanning without paying for embeddings or sending source code to a cloud API.

## Autonomous install

Paste the raw URL of [llms-install.md](../../llms-install.md) into Cline or Kilo Code and ask it to install Vestige:

```text
https://raw.githubusercontent.com/samvallad33/vestige/main/llms-install.md
```

## Manual MCP configuration

Add Vestige to your Cline or Kilo Code `cline_mcp_settings.json`:

```json
{
  "mcpServers": {
    "vestige": {
      "command": "npx",
      "args": ["-y", "vestige-mcp-server"],
      "disabled": false,
      "autoApprove": ["session", "recall", "causal_walk", "precedent"]
    }
  }
}
```

## Install reusable agent skills

```bash
npx skills add samvallad33/vestige
```

## Verify

Reload MCP servers in Cline or Kilo Code and call `session(action="start")` to confirm Vestige boots with a local Strata receipt.
