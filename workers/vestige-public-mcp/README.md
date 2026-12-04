# Vestige Authless Public Remote MCP Server

Stateless Cloudflare Worker exposing Vestige's deterministic safety rules, verified CPU benchmarks, and OWASP `ASI01`-`ASI09` control mapping over Streamable HTTP at `/mcp` with zero authentication or local setup.

## Tools

- `check_command`: Dry-run Vestige's deterministic guardrails on any shell command.
- `query_benchmarks`: Inspect verified `v7.1.1` CPU retrieval and security scores.
- `owasp_audit`: Map coding-agent workflows to OWASP Agentic Top 10 controls.

## Deploy to Cloudflare Workers

```bash
cd workers/vestige-public-mcp
npx wrangler deploy
```

## Publish to Official MCP Registry without npm

Once deployed, update the remote URL in `server.remote.json` and publish via `mcp-publisher`:

```bash
mcp-publisher login github-oidc
mcp-publisher publish ./server.remote.json
```
