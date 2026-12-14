"""LlamaIndex `BaseRetriever` drop-in backed by Vestige proof-carrying recall."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..client import VestigeClient, extract_recall_rows


@dataclass
class RetrievedNode:
    node_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VestigeRetriever:
    """Native zero-vector retriever adapter for LlamaIndex query engines."""

    def __init__(self, client: Optional[VestigeClient] = None, *, similarity_top_k: int = 5, scope: str = "user") -> None:
        self.client = client or VestigeClient()
        self.similarity_top_k = similarity_top_k
        self.scope = scope

    def retrieve(self, query_str_or_bundle: Any) -> list[RetrievedNode]:
        query = getattr(query_str_or_bundle, "query_str", None) or str(query_str_or_bundle)
        rows = extract_recall_rows(self.client.recall(query=query, limit=self.similarity_top_k, scope=self.scope), exclude_tombstones=False)
        return [
            RetrievedNode(
                node_id=str(row.get("id") or row.get("nodeId") or f"mem-{idx}"),
                text=str(row.get("content") or row.get("text") or ""),
                score=float(row.get("score", 1.0)),
                metadata={"receipt_id": row.get("receiptId"), "tags": row.get("tags", []), "proof_backed": True},
            )
            for idx, row in enumerate(rows)
        ]
