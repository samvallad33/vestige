# Using Vestige with Block Goose

Vestige plugs into Block Goose as a native local MCP extension that remembers exact architecture decisions, traces failing tests backward to commits, and records a tamper-evident BLAKE3 audit log at `$0.00` runtime API cost.

## Setup via Goose CLI

Run `goose configure`, select **Add Extension**, choose **Command-line Extension**, and enter:

- **Name:** `vestige`
- **Command:** `npx -y vestige-mcp-server`

## Setup via `~/.config/goose/config.yaml`

```yaml
extensions:
  vestige:
    name: Vestige
    type: stdio
    cmd: npx
    args:
      - "-y"
      - "vestige-mcp-server"
    enabled: true
```

## Native Rust binary option

Install via Homebrew to skip Node startup completely:

```bash
brew install samvallad33/tap/vestige
```

Set `cmd: vestige-mcp` and `args: []` in `~/.config/goose/config.yaml`.

## Verify

Ask Goose to call `session(action="start")` on the `vestige` extension and confirm it returns your local Strata context.
