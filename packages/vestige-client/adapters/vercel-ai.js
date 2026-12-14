import { VestigeClient } from "../index.js";

/**
 * Drop-in Vercel AI SDK (`ai` package) tools backed by Vestige Strata's 3-tool surface.
 */
export function createVestigeTools(client = new VestigeClient(), { scope = "user" } = {}) {
  return {
    vestigeRemember: {
      description: "Save a verified research finding or architectural decision to the local Strata causal log.",
      parameters: {
        type: "object",
        properties: {
          content: { type: "string" },
          nodeType: { type: "string", enum: ["fact", "pattern", "decision", "note", "preference", "rule", "lesson"] },
          tags: { type: "array", items: { type: "string" } },
          repoPath: { type: "string" },
          files: { type: "array", items: { type: "string" } },
          supersedes: { type: "array", items: { type: "string" } },
          closes: { type: "array", items: { type: "string" } },
          source: { type: "string" },
          sourceUrl: { type: "string" },
          evidence: { type: "string" },
          implication: { type: "string" },
          decisionWhy: { type: "object" },
        },
        required: ["content", "tags"],
      },
      execute: async (params) => {
        const { content, ...opts } = params;
        return client.remember(content, { scope, ...opts });
      },
    },
    vestigeRecall: {
      description: "Recall memories by exact handle or exact-token BM25 with proof receipts.",
      parameters: {
        type: "object",
        properties: {
          handle: { type: "string" },
          query: { type: "string" },
          file: { type: "string" },
          limit: { type: "number" },
        },
      },
      execute: async ({ handle, query, file, limit = 5 }) => {
        return client.recall({ handle, query, file, limit, scope });
      },
    },
    vestigeCausalWalk: {
      description: "Trace backward lineage, check Chesterton's Fence before edits, or bundle test proofs.",
      parameters: {
        type: "object",
        properties: {
          fromHandle: { type: "string" },
          action: { type: "string", enum: ["walk", "fence", "prove"] },
          targets: { type: "array", items: { type: "string" } },
          repoPath: { type: "string" },
        },
      },
      execute: async ({ fromHandle, action = "walk", targets, repoPath }) => {
        return client.causalWalk(fromHandle, { action, targets, repoPath });
      },
    },
  };
}
