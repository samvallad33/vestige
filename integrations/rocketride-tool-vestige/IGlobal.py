"""Global transport lifecycle for RocketRide tool_vestige over local stdio or hosted HTTP."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from ai.common.config import Config
from rocketlib import IGlobalBase, OPEN_MODE
from nodes.tool_mcp_client.mcp_stdio_client import McpStdioClient
from nodes.tool_mcp_client.mcp_streamable_http_client import McpStreamableHttpClient

CANONICAL_TOOLS = ('session', 'remember', 'recall', 'causal_walk', 'curate', 'precedent')


class IGlobal(IGlobalBase):
    """Shared Vestige MCP connection per pipeline node."""

    transport: str = 'stdio'
    data_dir: str = './vestige-store'
    pipe_id: str = 'default'
    run_id: str = ''
    _client: Optional[Any] = None

    def beginGlobal(self) -> None:
        if self.IEndpoint.endpoint.openMode == OPEN_MODE.CONFIG:
            return
        cfg = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.transport = str(cfg.get('transport') or 'stdio').strip().lower()
        self.data_dir = str(cfg.get('dataDir') or './vestige-store').strip()
        self.pipe_id = str(cfg.get('pipeId') or 'default').strip()
        self.run_id = str(cfg.get('runId') or '').strip()

        if self.transport in ('http', 'streamable-http'):
            url = str(cfg.get('url') or '').strip()
            if not url:
                raise ValueError('tool_vestige http transport requires a `url` endpoint')
            token = str(cfg.get('bearerToken') or os.environ.get('VESTIGE_GATEWAY_TOKEN', '')).strip()
            self._client = McpStreamableHttpClient(url=url, headers={'Authorization': f'Bearer {token}'} if token else {})
        else:
            self._client = McpStdioClient(command=str(cfg.get('binary') or 'vestige-mcp').strip(), args=['--data-dir', self.data_dir])
        self._client.start()

    def call_vestige(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        if tool_name not in CANONICAL_TOOLS:
            raise ValueError(f'Unknown Vestige tool {tool_name!r}; expected one of {CANONICAL_TOOLS}')
        if self._client is None:
            raise RuntimeError('tool_vestige client not initialized')
        return self._client.call_tool(tool_name, arguments)

    def endGlobal(self) -> None:
        if self._client is not None:
            try:
                self._client.stop()
            finally:
                self._client = None
