import { VestigeClient } from "../index.js";

const STR = { type: "string" };
const STR_ARR = { type: "array", items: STR };

/** Drop-in Vercel AI SDK (`ai` package) tools backed by Vestige Strata's 3-tool surface. */
export function createVestigeTools(client = new VestigeClient(), { scope = "user" } = {}) {
  return {
    vestigeRemember: {
      description: "Save a verified research finding or architectural decision to the local Strata causal log.",
      parameters: {
        type: "object",
        properties: {
          content: STR,
          nodeType: { type: "string", enum: ["fact", "pattern", "decision", "note", "preference", "rule", "lesson"] },
          tags: STR_ARR, repoPath: STR, files: STR_ARR, supersedes: STR_ARR, closes: STR_ARR,
          source: STR, sourceUrl: STR, evidence: STR, implication: STR, decisionWhy: { type: "object" },
        },
        required: ["content", "tags"],
      },
      execute: async ({ content, ...opts }) => client.remember(content, { scope, ...opts }),
    },
    vestigeRecall: {
      description: "Recall memories by exact handle or exact-token BM25 with proof receipts.",
      parameters: { type: "object", properties: { handle: STR, query: STR, file: STR, limit: { type: "number" } } },
      execute: async ({ handle, query, file, limit = 5 }) => client.recall({ handle, query, file, limit, scope }),
    },
    vestigeCausalWalk: {
      description: "Trace backward lineage, check Chesterton's Fence before edits, or bundle test proofs.",
      parameters: {
        type: "object",
        properties: { fromHandle: STR, action: { type: "string", enum: ["walk", "fence", "prove"] }, targets: STR_ARR, repoPath: STR },
      },
      execute: async ({ fromHandle, action = "walk", targets, repoPath }) => client.causalWalk(fromHandle, { action, targets, repoPath }),
    },
  };
}
