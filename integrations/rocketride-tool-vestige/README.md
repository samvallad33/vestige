# RocketRide `tool_vestige` Integration (`classType: ["tool", "ledger"]`)

Drop-in RocketRide Engine node connecting RocketRide agent pipelines to **Vestige MCP** over a strict process or HTTP boundary (zero Python imports from Vestige; AGPL-3.0 boundary preserved).

## What This Covers

- **RocketRide `#2843`**: Live stdio JSON-RPC smoke test (`smoke_test_live.py`) verifying all 6 canonical Vestige MCP tools (`session`, `remember`, `recall`, `causal_walk`, `curate`, `precedent`).
- **RocketRide `#2844`**: `tool_vestige` node (`services.json`, `IGlobal.py`, `IInstance.py`, `__init__.py`, `requirements.txt`) exposing the 6 canonical tools on the `ledger` control-plane slot.
- **RocketRide `#2846`**: Dual transport support (`transport="stdio"` for local pipelines via `vestige-mcp --data-dir <dir>`, and `transport="streamable-http"` with optional `VESTIGE_GATEWAY_TOKEN` bearer auth for hosted pipelines).
- **RocketRide `#2847`**: Deterministic exact-tag convention automatically injecting `pipe:<pipe_id>`, `run:<run_id>`, and `agent:rocketride` tags plus replay-safe `intent_id` on `remember(action="save", ...)`.

## Installation Into `rocketride-server`

Copy this directory's node files into `nodes/src/nodes/tool_vestige/` inside `rocketride-org/rocketride-server`:

```sh
cp __init__.py IGlobal.py IInstance.py requirements.txt services.json smoke_test_live.py \
   /path/to/rocketride-server/nodes/src/nodes/tool_vestige/
```

## Live Smoke Test

With `vestige-mcp` on `PATH`:

```sh
python smoke_test_live.py
```

The smoke test spawns `vestige-mcp --data-dir <tempdir>`, validates `tools/list`, runs `session(start)`, commits a signed record via `remember(save)` with `pipe:` / `run:` tags, verifies synchronous zero-polling exact-handle `recall`, and queries `precedent(stops)`.
