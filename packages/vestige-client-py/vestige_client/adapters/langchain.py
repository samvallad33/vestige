"""LangChain / LangGraph `BaseStore` drop-in backed by Vestige Strata."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ..client import VestigeClient

try:
    from langchain_core.stores import BaseStore as _LCBaseStore  # type: ignore
except ImportError:
    class _LCBaseStore:  # type: ignore[no-redef]
        pass


@dataclass(frozen=True)
class StoreItem:
    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    receipt_id: Optional[str] = None


class VestigeStore(_LCBaseStore):
    """Drop-in LangGraph / LangChain store backed by exact-handle Strata records."""

    def __init__(self, client: Optional[VestigeClient] = None, *, scope: str = "user") -> None:
        self.client = client or VestigeClient()
        self.scope = scope

    @staticmethod
    def _tag_for(namespace: tuple[str, ...], key: str) -> str:
        ns = "/".join(namespace) if namespace else "default"
        return f"lg:{ns}:{key}"

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> StoreItem:
        tag = self._tag_for(namespace, key)
        existing = self.client.recall(handle=tag, limit=20, scope=self.scope)
        prior_ids = [
            n.get("id") or n.get("nodeId")
            for n in (existing.get("nodes") or existing.get("results") or [])
            if (n.get("id") or n.get("nodeId"))
        ]
        receipt = self.client.remember(
            json.dumps(value, sort_keys=True),
            node_type="fact",
            tags=[tag, f"ns:{'/'.join(namespace)}"],
            supersedes=prior_ids or None,
            source=f"langgraph:{tag}",
            evidence=f"LangGraph BaseStore put on key {key}",
            implication=f"Canonical state value for {tag}",
            scope=self.scope,
        )
        return StoreItem(namespace=namespace, key=key, value=value, receipt_id=receipt.receipt_id)

    def get(self, namespace: tuple[str, ...], key: str) -> Optional[StoreItem]:
        tag = self._tag_for(namespace, key)
        res = self.client.recall(handle=tag, limit=10, scope=self.scope)
        items = [
            n
            for n in (res.get("nodes") or res.get("results") or res.get("memories") or [])
            if "tombstone" not in (n.get("tags") or [])
        ]
        if not items:
            return None
        top = items[0]
        raw_text = top.get("content", "{}")
        if "\n\n[RESEARCH-WHY]" in raw_text:
            raw_text = raw_text.split("\n\n[RESEARCH-WHY]", 1)[0]
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = {"content": raw_text}
        return StoreItem(
            namespace=namespace,
            key=key,
            value=parsed,
            receipt_id=top.get("receiptId") or top.get("id"),
        )

    def delete(self, namespace: tuple[str, ...], key: str) -> dict[str, Any]:
        tag = self._tag_for(namespace, key)
        existing = self.client.recall(handle=tag, limit=20, scope=self.scope)
        prior_ids = [
            n.get("id") or n.get("nodeId")
            for n in (existing.get("nodes") or existing.get("results") or [])
            if (n.get("id") or n.get("nodeId"))
        ]
        receipt = self.client.remember(
            f"Deleted LangGraph key {tag}",
            node_type="note",
            tags=["tombstone", tag],
            supersedes=prior_ids or None,
            source=f"langgraph:{tag}",
            evidence=f"LangGraph BaseStore delete on key {key}",
            implication=f"Retires live state for {tag} without erasing Strata bytes",
            scope=self.scope,
        )
        return receipt.raw

    def search(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        query: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        ns_tag = f"ns:{'/'.join(namespace_prefix)}" if namespace_prefix else None
        res = self.client.recall(handle=ns_tag, query=query, limit=limit, scope=self.scope)
        rows = list(res.get("nodes") or res.get("results") or res.get("memories") or [])
        return [r for r in rows if "tombstone" not in (r.get("tags") or [])]

    def mget(self, keys: Iterable[str]) -> list[Optional[dict[str, Any]]]:
        out: list[Optional[dict[str, Any]]] = []
        for k in keys:
            item = self.get(("langchain",), k)
            out.append(item.value if item else None)
        return out

    def mset(self, key_value_pairs: Iterable[tuple[str, dict[str, Any]]]) -> None:
        for k, v in key_value_pairs:
            self.put(("langchain",), k, v)

    def mdelete(self, keys: Iterable[str]) -> None:
        for k in keys:
            self.delete(("langchain",), k)
