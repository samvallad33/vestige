"""AutoGen `Memory` provider drop-in backed by Vestige causal graph."""

from __future__ import annotations

from typing import Any, Optional

from ..client import ProofReceipt, VestigeClient, extract_recall_rows


class VestigeCausalMemory:
    """Drop-in causal memory provider for AutoGen multi-agent swarms."""

    def __init__(self, client: Optional[VestigeClient] = None, *, swarm_name: str = "autogen-swarm", scope: str = "user") -> None:
        self.client = client or VestigeClient()
        self.swarm_name = swarm_name
        self.scope = scope

    def add(
        self,
        content: str,
        *,
        sender: Optional[str] = None,
        links: Optional[list[str]] = None,
        node_type: str = "fact",
        source: Optional[str] = None,
        evidence: Optional[str] = None,
        implication: Optional[str] = None,
        decision_why: Optional[dict[str, Any]] = None,
    ) -> ProofReceipt:
        actor = sender or self.swarm_name
        return self.client.remember(
            content,
            node_type=node_type,
            tags=[f"swarm:{self.swarm_name}", *([f"sender:{sender}"] if sender else [])],
            links=links,
            source=source or f"autogen:{actor}",
            evidence=evidence or f"AutoGen swarm message recorded by {actor}",
            implication=implication or "Retained for causal coordination across AutoGen agents",
            decision_why=decision_why,
            scope=self.scope,
        )

    def query(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return extract_recall_rows(self.client.recall(query=query, limit=limit, scope=self.scope), exclude_tombstones=False)

    def trace_cause(self, handle: str, *, depth: int = 5) -> dict[str, Any]:
        return self.client.causal_walk(handle, direction="backward", depth=depth)
