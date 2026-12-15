"""Exposes Vestige's 6 canonical MCP tools to RocketRide agents and ledger slot."""

from __future__ import annotations

from typing import Any, Dict, List

from ai.common.utils import normalize_tool_input
from rocketlib import IInstanceBase, tool_function

from .IGlobal import IGlobal


class IInstance(IInstanceBase):
    """Node instance exposing Vestige's 6 canonical tools on the ledger slot."""

    IGlobal: IGlobal

    def _default_tags(self, extra: Any) -> List[str]:
        tags: List[str] = [f'pipe:{self.IGlobal.pipe_id}', 'agent:rocketride']
        if self.IGlobal.run_id:
            tags.append(f'run:{self.IGlobal.run_id}')
        if isinstance(extra, list):
            for item in extra:
                if (text := str(item).strip()) and text not in tags:
                    tags.append(text)
        return tags

    def _forward(self, name: str, args: Any) -> Any:
        return self.IGlobal.call_vestige(name, normalize_tool_input(args, tool_name=name))

    @tool_function(
        input_schema={'type': 'object', 'properties': {'action': {'type': 'string', 'description': 'start | status | intention'}, 'params': {'type': 'object'}}, 'required': ['action']},
        description='Boot Vestige lifecycle state, inspect active rules, or manage pipeline intentions.',
    )
    def session(self, args: Any) -> Any:
        return self._forward('session', args)

    @tool_function(
        input_schema={
            'type': 'object',
            'properties': {'action': {'type': 'string', 'description': 'save'}, 'content': {'type': 'string'}, 'memory_type': {'type': 'string'}, 'tags': {'type': 'array', 'items': {'type': 'string'}}, 'intent_id': {'type': 'string'}},
            'required': ['content'],
        },
        description='Synchronously commit a signed record into Strata with auto-injected pipe/run exact tags.',
    )
    def remember(self, args: Any) -> Any:
        payload: Dict[str, Any] = dict(normalize_tool_input(args, tool_name='remember'))
        payload.setdefault('action', 'save')
        payload['tags'] = self._default_tags(payload.get('tags'))
        if self.IGlobal.run_id and not payload.get('intent_id'):
            payload['intent_id'] = f'rr-{self.IGlobal.pipe_id}-{self.IGlobal.run_id}'
        return self.IGlobal.call_vestige('remember', payload)

    @tool_function(
        input_schema={'type': 'object', 'properties': {'handle': {'type': 'string', 'description': 'Exact memory id, 8+ char prefix, or exact tag (e.g. pipe:default)'}}, 'required': ['handle']},
        description='Deterministic zero-vector exact-handle recall from Strata.',
    )
    def recall(self, args: Any) -> Any:
        return self._forward('recall', args)

    @tool_function(
        input_schema={'type': 'object', 'properties': {'from_handle': {'type': 'string'}, 'action': {'type': 'string'}}},
        description='Walk recorded causal edges backward across Strata to trace root causes or verify fences.',
    )
    def causal_walk(self, args: Any) -> Any:
        return self._forward('causal_walk', args)

    @tool_function(
        input_schema={'type': 'object', 'properties': {'action': {'type': 'string'}, 'id': {'type': 'string'}, 'superseded_by': {'type': 'string'}}},
        description='Supersede, demote, or bridge outdated Strata records cleanly.',
    )
    def curate(self, args: Any) -> Any:
        return self._forward('curate', args)

    @tool_function(
        input_schema={'type': 'object', 'properties': {'query': {'type': 'string', 'description': 'stops | scan_secrets'}}},
        description='Inspect signed Operator guard stop receipts or run local secret scanning.',
    )
    def precedent(self, args: Any) -> Any:
        return self._forward('precedent', args)
