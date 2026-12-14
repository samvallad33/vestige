export interface ProofReceipt {
  nodeId: string | null;
  receiptId: string | null;
  canonicalHash: string | null;
  raw: Record<string, unknown>;
}

export interface MemoryPacket {
  id: string;
  content: string;
  nodeType?: "fact" | "pattern" | "decision" | "note" | "preference" | "rule" | "lesson";
  tags?: string[];
  receiptId?: string;
}

export interface RejectedAlternative {
  alternative: string;
  why_rejected: string;
}

export interface DecisionWhyInput {
  root_cause: string;
  invariant: string;
  rejected_alternatives: RejectedAlternative[];
  verification: string;
}

export interface RememberOptions {
  nodeType?: "fact" | "pattern" | "decision" | "note" | "preference" | "rule" | "lesson";
  tags?: string[];
  repoPath?: string;
  files?: string[];
  symbols?: string[];
  links?: Array<string | { kind: string; to: string }>;
  supersedes?: string[];
  closes?: string[];
  source?: string;
  sourceUrl?: string;
  evidence?: string;
  implication?: string;
  decisionWhy?: DecisionWhyInput;
  rootCause?: string;
  invariant?: string;
  rejectedAlternatives?: RejectedAlternative[];
  verification?: string;
  scope?: string;
}

export interface RecallOptions {
  handle?: string;
  id?: string;
  query?: string;
  file?: string;
  limit?: number;
  scope?: string;
  detailLevel?: "summary" | "full" | "full_neighbors";
}

export type TransportFn = (
  tool: "recall" | "causal_walk" | "remember",
  args: Record<string, unknown>
) => Promise<Record<string, unknown>>;

export interface VestigeClientOptions {
  mcpBin?: string;
  dataDir?: string;
  socketPath?: string;
  passportToken?: string;
  transport?: TransportFn;
}

export class VestigeError extends Error {
  code: string | number | null;
  constructor(message: string, code?: string | number | null);
}

export function defaultDataDir(env?: NodeJS.ProcessEnv): string;
export function defaultReflexSocket(dataDir?: string): string;

export class VestigeClient {
  constructor(options?: VestigeClientOptions);
  callTool(tool: "recall" | "causal_walk" | "remember", args?: Record<string, unknown>): Promise<Record<string, unknown>>;
  remember(content: string, options?: RememberOptions): Promise<ProofReceipt>;
  recall(options?: RecallOptions): Promise<Record<string, unknown>>;
  causalWalk(
    fromHandle?: string,
    options?: {
      action?: "walk" | "fence" | "prove";
      targets?: string[];
      repoPath?: string;
      commit?: string;
      receiptId?: string;
      out?: string;
      direction?: "backward" | "forward";
      depth?: number;
    }
  ): Promise<Record<string, unknown>>;
  close(): Promise<void>;
}
