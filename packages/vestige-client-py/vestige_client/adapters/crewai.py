"""CrewAI `ShortTermMemory` / `LongTermMemory` drop-in backed by Vestige."""

from __future__ import annotations

from typing import Any, Optional

from ..client import ProofReceipt, VestigeClient, extract_node_ids, extract_recall_rows


class VestigeMemory:
    """Drop-in replacement for CrewAI ShortTermMemory & LongTermMemory."""

    def __init__(self, client: Optional[VestigeClient] = None, *, crew_tag: str = "crewai", scope: str = "user") -> None:
        self.client = client or VestigeClient()
        self.crew_tag = crew_tag
        self.scope = scope

    def save(self, value: str, metadata: Optional[dict[str, Any]] = None, agent: Optional[str] = None) -> ProofReceipt:
        tags = [self.crew_tag, *([f"agent:{agent}"] if agent else [])]
        if metadata:
            tags.extend(f"{k}:{v}" for k, v in metadata.items() if isinstance(v, str) and v)
        return self.client.remember(
            value,
            node_type="note",
            tags=tags,
            source=f"crewai:{agent or self.crew_tag}",
            evidence="CrewAI agent task execution output",
            implication="Retained for downstream CrewAI task coordination",
            scope=self.scope,
        )

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        return extract_recall_rows(self.client.recall(query=query, limit=limit, scope=self.scope))

    def reset(self) -> dict[str, Any]:
        ids = extract_node_ids(self.client.recall(handle=self.crew_tag, limit=100, scope=self.scope))
        return self.client.remember(
            f"Reset CrewAI tag view {self.crew_tag}",
            node_type="note",
            tags=["tombstone", self.crew_tag],
            supersedes=ids,
            source=f"crewai:{self.crew_tag}",
            evidence=f"Explicit CrewAI reset called on {self.crew_tag}",
            implication="Supersedes prior crew records without erasing Strata bytes",
            scope=self.scope,
        ).raw
