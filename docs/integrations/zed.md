# Using Vestige with Zed

Vestige connects to Zed as a local MCP `context_servers` provider so Zed's AI assistant remembers exact repository decisions, walks regressions backward with `causal_walk`, and logs actions in a local BLAKE3 audit trail at `$0.00` API cost.

## Configure Zed `settings.json`

Open Zed settings (`~/.config/zed/settings.json`) and add:

```json
{
  "context_servers": {
    "vestige": {
      "command": {
        "path": "npx",
        "args": ["-y", "vestige-mcp-server"]
      }
    }
  }
}
```

## Native Rust binary option

Install the standalone Rust binary via Homebrew:

```bash
brew install samvallad33/tap/vestige
```

Then point Zed directly to `vestige-mcp`:

```json
{
  "context_servers": {
    "vestige": {
      "command": {
        "path": "vestige-mcp",
        "args": []
      }
    }
  }
}
```

## Verify

Open the Zed Assistant panel and call `session(action="start")` on the `vestige` context server.
