import { VestigeClient, extractRecallRows } from "../index.js";

/** Drop-in Letta / MemGPT archival & recall memory adapter backed by Vestige Strata. */
export class VestigeLettaAdapter {
  constructor(client = new VestigeClient(), { agentId = "default-agent", scope = "user" } = {}) {
    this.client = client;
    this.agentId = agentId;
    this.scope = scope;
  }

  async archivalMemoryInsert(content, tags = [], options = {}) {
    return this.client.remember(content, {
      nodeType: options.nodeType || "fact",
      tags: [`letta:${this.agentId}`, ...tags],
      source: options.source || `letta:${this.agentId}`,
      evidence: options.evidence || "Archival memory observation recorded by Letta agent",
      implication: options.implication || "Retained as factual context for downstream agent turns",
      scope: this.scope,
      ...options,
    });
  }

  async archivalMemorySearch(query, { count = 5 } = {}) {
    return extractRecallRows(await this.client.recall({ query, limit: count, scope: this.scope }));
  }

  async archivalMemoryDelete(memoryHandle, reason = "Superseded archival entry via Letta delete") {
    const handleStr = String(memoryHandle || "");
    const targetIds = handleStr.startsWith("mem-")
      ? [handleStr]
      : extractRecallRows(await this.client.recall({ handle: handleStr, limit: 50, scope: this.scope }), { excludeTombstones: false })
          .map((n) => n.id || n.nodeId)
          .filter(Boolean);
    return this.client.remember(`Retired archival memory ${memoryHandle}`, {
      nodeType: "note",
      tags: ["tombstone", `letta:${this.agentId}`],
      supersedes: targetIds,
      source: `letta:${this.agentId}`,
      evidence: `Explicit archivalMemoryDelete requested for ${memoryHandle}`,
      implication: reason,
      scope: this.scope,
    });
  }
}
