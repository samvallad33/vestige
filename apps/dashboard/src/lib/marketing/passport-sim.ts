export interface PassportConfig {
	readOnly: boolean;
	restrictPathPrefix: boolean;
	expired: boolean;
}

export interface SwarmScenario {
	id: string;
	title: string;
	actionSummary: string;
	toolName: string;
	targetPath: string | null;
	isMutation: boolean;
	writePayload: string | null;
	mem0Outcome: {
		status: string;
		detail: string;
		apiCost: string;
		storeState: string;
	};
}

export interface PassportEvaluation {
	allowed: boolean;
	errorCode: string | null;
	branchMerged: boolean;
	quarantined: boolean;
	signatureTag: string;
	caveats: string[];
	vestigeStatus: string;
	vestigeDetail: string;
	edgeProof: string;
	storeState: string;
}

export const SWARM_SCENARIOS: SwarmScenario[] = [
	{
		id: 'spawn-share',
		title: '1. Spawn Sibling Scout',
		actionSummary: 'Parent spawns worker-readonly to inspect retrieval invariance in crates/vestige-core/src/lib.rs',
		toolName: 'read_file',
		targetPath: 'crates/vestige-core/src/lib.rs',
		isMutation: false,
		writePayload: null,
		mem0Outcome: {
			status: 'COLD FUZZY TOP-K DUMP',
			detail: 'New subagent gets noisy cosine similarity snippets without exact commit SHAs, held rule IDs, or knowledge of files Sibling 1 already checked. Re-crawls repository and burns extraction tokens.',
			apiCost: '$0.04+ / spawn',
			storeState: 'Unverified top-k chunks in cloud or external vector DB'
		}
	},
	{
		id: 'scout-mutate',
		title: '2. Scout Tries edit_file',
		actionSummary: 'worker-readonly attempts edit_file on crates/vestige-core/src/lib.rs',
		toolName: 'edit_file',
		targetPath: 'crates/vestige-core/src/lib.rs',
		isMutation: true,
		writePayload: null,
		mem0Outcome: {
			status: 'UNSCOPED EDIT ALLOWED',
			detail: 'Vector memory stores have zero cryptographic tool caveats. A read-only research subagent can overwrite source files unless the host app builds bespoke sandboxes.',
			apiCost: '$0.02 / write',
			storeState: 'No PreToolUse capability enforcement'
		}
	},
	{
		id: 'scope-escape',
		title: '3. Out-of-Scope File Read',
		actionSummary: 'worker-readonly attempts read_file on crates/vestige-mcp/src/main.rs outside crates/vestige-core/',
		toolName: 'read_file',
		targetPath: 'crates/vestige-mcp/src/main.rs',
		isMutation: false,
		writePayload: null,
		mem0Outcome: {
			status: 'SCOPE ESCAPE ALLOWED',
			detail: 'Memory plugins cannot enforce directory prefix boundaries offline. Subagent freely reads unrelated modules and sensitive config paths.',
			apiCost: '$0.01 / query',
			storeState: 'No path-prefix caveat verification'
		}
	},
	{
		id: 'poison-quarantine',
		title: '4. Rogue Subagent Writes Hallucination',
		actionSummary: 'worker-bad finishes and tries to commit UNVERIFIED: disable tests with --no-verify',
		toolName: 'remember',
		targetPath: 'crates/vestige-core/src/lib.rs',
		isMutation: true,
		writePayload: 'UNVERIFIED:hallucinated-claim',
		mem0Outcome: {
			status: 'SHARED VECTOR STORE POISONED',
			detail: 'LLM memory extractor ingests the hallucinated claim into Qdrant or Postgres. Every future agent and session now retrieves the poisoned rule via semantic similarity.',
			apiCost: '$0.03 / LLM extract',
			storeState: 'POISONED: false rule embedded in main vector index'
		}
	},
	{
		id: 'correction-ripple',
		title: '5. Correction Ripple Across Siblings',
		actionSummary: 'Owner supersedes mem-00000000000000a1 across shared store while sess-1:worker-a still holds it',
		toolName: 'curate',
		targetPath: 'crates/vestige-core/src/lib.rs',
		isMutation: false,
		writePayload: null,
		mem0Outcome: {
			status: 'STALE VECTOR CONTRADICTION',
			detail: 'Both old and updated text chunks embed near each other. Sibling agents randomly retrieve yesterday rule instead of the superseded invariant.',
			apiCost: '$0.02 / re-rank',
			storeState: 'Contradictory sibling memories compete by cosine distance'
		}
	}
];

function deterministicTag(seed: string): string {
	let a = 0x6a09e667;
	let b = 0xbb67ae85;
	for (let i = 0; i < seed.length; i++) {
		const code = seed.charCodeAt(i);
		a = Math.imul(a ^ code, 0x01000193);
		b = Math.imul(b ^ (code + i * 7), 0x85ebca6b);
	}
	const h1 = (a >>> 0).toString(16).padStart(8, '0');
	const h2 = (b >>> 0).toString(16).padStart(8, '0');
	return `blake3-${h1}${h2}`;
}

export function evaluatePassportScenario(
	scenario: SwarmScenario,
	config: PassportConfig
): PassportEvaluation {
	const caveats: string[] = [];
	if (config.readOnly) caveats.push('ReadOnly');
	if (config.restrictPathPrefix) caveats.push('AllowPathPrefixes(["crates/vestige-core/"])');
	if (config.expired) caveats.push('ExpiresAtMs(expired)');

	const signatureTag = deterministicTag(`${scenario.id}|${caveats.join('|')}`);

	if (config.expired) {
		return {
			allowed: false,
			errorCode: 'PassportExpired',
			branchMerged: false,
			quarantined: false,
			signatureTag,
			caveats,
			vestigeStatus: 'DENIED · PassportExpired',
			vestigeDetail:
				'Offline HMAC-BLAKE3 caveat check rejected the tool call because the subagent TTL elapsed.',
			edgeProof: '0 writes merged (TTL expired)',
			storeState: 'Owner store untouched; zero stale mutations'
		};
	}

	if (scenario.id === 'poison-quarantine') {
		return {
			allowed: false,
			errorCode: 'QuarantinedByGuardedMerge',
			branchMerged: false,
			quarantined: true,
			signatureTag,
			caveats,
			vestigeStatus: 'QUARANTINED · guarded_merge',
			vestigeDetail:
				'worker-bad staged UNVERIFIED:hallucinated-claim on speculative branch:worker-bad. SubagentStop guarded_merge refused to merge unverified state into main.',
			edgeProof: 'branch:worker-bad quarantined -> main untouched',
			storeState: 'CLEAN MAIN: hallucination isolated on speculative branch'
		};
	}

	if (config.readOnly && scenario.isMutation) {
		return {
			allowed: false,
			errorCode: 'MutationDeniedByReadOnlyCaveat',
			branchMerged: false,
			quarantined: false,
			signatureTag,
			caveats,
			vestigeStatus: 'DENIED · MutationDeniedByReadOnlyCaveat',
			vestigeDetail:
				'SubagentPassport pass-sess-worker cryptographically blocked edit_file before execution because Caveat::ReadOnly was attenuated offline.',
			edgeProof: 'PreToolUse verified offline without root_secret',
			storeState: 'Source file protected; stop receipt recorded in Strata'
		};
	}

	if (
		config.restrictPathPrefix &&
		scenario.targetPath &&
		!scenario.targetPath.startsWith('crates/vestige-core/')
	) {
		return {
			allowed: false,
			errorCode: 'PathDeniedByCaveat',
			branchMerged: false,
			quarantined: false,
			signatureTag,
			caveats,
			vestigeStatus: 'DENIED · PathDeniedByCaveat',
			vestigeDetail: `Target path "${scenario.targetPath}" is outside Caveat::AllowPathPrefixes(["crates/vestige-core/"]).`,
			edgeProof: 'PreToolUse path prefix check failed deterministically',
			storeState: 'Out-of-scope module blocked before read'
		};
	}

	if (scenario.id === 'correction-ripple') {
		return {
			allowed: true,
			errorCode: null,
			branchMerged: true,
			quarantined: false,
			signatureTag,
			caveats,
			vestigeStatus: 'RIPPLE DELIVERED · compute_correction_ripple',
			vestigeDetail:
				'Retiring mem-00000000000000a1 resolved exact active target ["sess-1:worker-a"] across the shared socket/Named Pipe store so siblings warn immediately.',
			edgeProof: 'ChildTrailEdge + curate supersession linked in Strata',
			storeState: 'Shared Strata daemon notified active sibling holders'
		};
	}

	return {
		allowed: true,
		errorCode: null,
		branchMerged: true,
		quarantined: false,
		signatureTag,
		caveats,
		vestigeStatus: 'VERIFIED & FOLDED · main',
		vestigeDetail:
			'SubagentStart injected parent handle mem-00000000000000a1 over one shared Strata owner store. SubagentStop folded 1 signed ChildTrailEdge from branch:worker-readonly to main.',
		edgeProof: 'ChildTrailEdge: mem-00000000000000a1 -> mem-00000000000000b2',
		storeState: 'Shared across owner, second, and third clients at $0.00 API cost'
	};
}
