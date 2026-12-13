<script lang="ts">
	import {
		DEFAULT_COMMIT_PROOF_CLI,
		normalizeNodeTypeLabel,
		shortDigest,
		smartMiddlePath,
		type ObservatoryWhyResponse
	} from '$lib/api/vestige-client';

	interface Props {
		whyData: ObservatoryWhyResponse | null;
		loading: boolean;
		zoomedIn?: boolean;
		busyMemoryId: string | null;
		walkingMemoryId: string | null;
		teachBusy: boolean;
		teachSavedMessage: string;
		onClose: () => void;
		onToggleZoom?: () => void;
		onFocusUpstream: (memoryId: string) => void;
		onSuppressMemory: (memoryId: string) => void;
		onSelectMemory: (memoryId: string) => void;
		onFilterByFile: (filePath: string) => void;
		onSaveCorrectiveRule: (params: {
			content: string;
			nodeType: 'decision' | 'fact' | 'pattern';
			tags: string[];
		}) => Promise<void>;
	}

	let {
		whyData,
		loading,
		zoomedIn = false,
		busyMemoryId,
		walkingMemoryId,
		teachBusy,
		teachSavedMessage,
		onClose,
		onToggleZoom,
		onFocusUpstream,
		onSuppressMemory,
		onSelectMemory,
		onFilterByFile,
		onSaveCorrectiveRule
	}: Props = $props();

	let ruleContent = $state('');
	let ruleType = $state<'decision' | 'fact' | 'pattern'>('decision');
	let copiedCommand = $state(false);
	let copiedProofCli = $state(false);

	const inferredTargetFile = $derived.by<string | null>(() => {
		if (!whyData) return null;
		if (whyData.intent?.targetFile) return whyData.intent.targetFile;
		if (whyData.blastRadius.affectedFiles.length > 0) return whyData.blastRadius.affectedFiles[0];
		const inputWithFile = whyData.inputs.find((i) => Boolean(i.fileAnchor));
		return inputWithFile?.fileAnchor ?? null;
	});

	async function copyText(text: string, which: 'cmd' | 'proof'): Promise<void> {
		if (!text || typeof navigator === 'undefined' || !navigator.clipboard) return;
		await navigator.clipboard.writeText(text);
		if (which === 'cmd') {
			copiedCommand = true;
			setTimeout(() => (copiedCommand = false), 1400);
		} else {
			copiedProofCli = true;
			setTimeout(() => (copiedProofCli = false), 1400);
		}
	}

	async function handleTeachSubmit(e: SubmitEvent): Promise<void> {
		e.preventDefault();
		const trimmed = ruleContent.trim();
		if (!trimmed || teachBusy) return;
		const tags: string[] = ['control-plane'];
		if (inferredTargetFile) {
			tags.push(`file:${inferredTargetFile}`);
		}
		if (whyData?.verdict?.ruleId) {
			tags.push(`rule:${whyData.verdict.ruleId}`);
		}
		await onSaveCorrectiveRule({
			content: trimmed,
			nodeType: ruleType,
			tags
		});
		ruleContent = '';
	}
</script>

<aside class="v-why-drawer" aria-label="Forensic Why and Remediation Drawer">
	<header class="v-drawer-header">
		<div class="v-drawer-title-group">
			<span class="v-drawer-diamond" data-kind={whyData?.focusKind ?? 'memory'}></span>
			<span class="v-drawer-title">WHY &amp; REMEDIATION</span>
		</div>
		<div class="v-drawer-head-actions">
			{#if onToggleZoom}
				<button
					type="button"
					class="v-drawer-zoom"
					data-active={zoomedIn ? 'true' : 'false'}
					onclick={onToggleZoom}
					title="Toggle live 3D close-up zoom vs 4-column macro bus [Z]"
				>
					{zoomedIn ? 'Macro [R]' : 'Zoom 3D [Z]'}
				</button>
			{/if}
			<button type="button" class="v-drawer-close" onclick={onClose} title="Close forensic drawer [Esc]">
				Close [Esc]
			</button>
		</div>
	</header>

	<div class="v-drawer-body">
		{#if loading && !whyData}
			<div class="v-drawer-loading">Resolving causal chain across Strata…</div>
		{:else if whyData}
			<!-- SECTION 01: WHY IT HAPPENED — INPUT MEMORIES & RULES -->
			<section class="v-drawer-section">
				<div class="v-sec-head">
					<span class="v-sec-title">01 · Why It Happened — Input Memories &amp; Rules</span>
					<span class="v-sec-count">{whyData.inputs.length}</span>
				</div>

				{#if whyData.inputs.length === 0}
					<div class="v-sec-empty">
						No upstream Strata memory or OP rule constrained this action. Teach a corrective rule below to govern future runs.
					</div>
				{:else}
					<div class="v-input-list">
						{#each whyData.inputs as inp (inp.id)}
							{@const cleanedCopy = inp.content.split('[DECISION-WHY]')[0].trim()}
							<div
								class="v-input-card"
								data-kind={inp.kind}
								data-suppressed={inp.isSuppressed ? 'true' : 'false'}
							>
								<div class="v-input-meta">
									{#if inp.kind === 'rule'}
										<span class="v-badge-rule">
											{inp.ruleId || inp.id}{inp.owaspAsi ? ` · ${inp.owaspAsi}` : ''}
										</span>
										<span class="v-meta-dim">Deterministic Rule</span>
									{:else}
										{#if inp.fileAnchor}
											<button
												type="button"
												class="v-file-badge"
												onclick={() => inp.fileAnchor && onFilterByFile(inp.fileAnchor)}
												title={inp.fileAnchor}
											>
												{smartMiddlePath(inp.fileAnchor, 32)}
											</button>
										{/if}
										<span class="v-meta-dim">
											{normalizeNodeTypeLabel(inp.nodeType)} · {Math.round(inp.retention * 100)}%
										</span>
									{/if}
								</div>

								<div class="v-input-headline">{inp.headline}</div>
								{#if cleanedCopy && cleanedCopy !== inp.headline}
									<div class="v-input-copy">{cleanedCopy}</div>
								{/if}

								{#if inp.kind === 'memory'}
									<div class="v-input-actions">
										<button
											type="button"
											class="v-act-btn"
											disabled={walkingMemoryId === inp.id}
											onclick={() => onFocusUpstream(inp.id)}
										>
											{walkingMemoryId === inp.id ? 'Walking…' : 'Focus Upstream'}
										</button>
										{#if inp.isSuppressed}
											<span class="v-suppressed-tag">Suppressed</span>
										{:else}
											<button
												type="button"
												class="v-act-btn v-act-danger"
												disabled={busyMemoryId === inp.id}
												onclick={() => onSuppressMemory(inp.id)}
											>
												{busyMemoryId === inp.id ? 'Suppressing…' : 'Suppress Memory'}
											</button>
										{/if}
									</div>
								{/if}
							</div>
						{/each}
					</div>
				{/if}
			</section>

			<!-- SECTION 02: AGENT ACTION (ONLY WHEN INSPECTING AN AGENT COMMAND / GATE EVENT) -->
			{#if whyData.intent}
			<section class="v-drawer-section">
				<div class="v-sec-head">
					<span class="v-sec-title">02 · Agent Action</span>
					{#if whyData.intent?.command}
						<button
							type="button"
							class="v-inline-copy"
							onclick={() => whyData?.intent?.command && copyText(whyData.intent.command, 'cmd')}
						>
							{copiedCommand ? 'Copied' : 'Copy'}
						</button>
					{/if}
				</div>

				{#if whyData.intent}
					<dl class="v-kv-grid">
						<div class="v-kv-row">
							<dt>Runtime</dt>
							<dd>{whyData.intent.runtime || 'Strata'}</dd>
						</div>
						<div class="v-kv-row">
							<dt>Tool</dt>
							<dd>{whyData.intent.tool || '--'}</dd>
						</div>
						{#if whyData.intent.session}
							<div class="v-kv-row">
								<dt>Session</dt>
								<dd>{whyData.intent.session}</dd>
							</div>
						{/if}
						{#if whyData.intent.cwd}
							<div class="v-kv-row">
								<dt>Directory</dt>
								<dd title={whyData.intent.cwd}>{smartMiddlePath(whyData.intent.cwd, 34)}</dd>
							</div>
						{/if}
					</dl>
					<pre class="v-command-block">{whyData.intent.command}</pre>
				{/if}
			</section>
			{/if}

			<!-- SECTION 03: EXECUTION GATE VERDICT -->
			<section class="v-drawer-section">
				<div class="v-sec-head">
					<span class="v-sec-title">03 · Execution Gate Verdict</span>
				</div>

				{#if whyData.verdict}
					{@const v = whyData.verdict}
					<div class="v-verdict-banner" data-decision={v.decision}>
						<span class="v-verdict-word">{v.decision}</span>
						{#if v.latencyUs > 0}
							<span>· {v.latencyUs} µs</span>
						{/if}
						{#if v.decision !== 'RECORDED'}
							<span>· Process Spawned: {v.processSpawned ? 'Yes' : 'No'}</span>
						{/if}
					</div>

					<p class="v-verdict-detail">{v.detail}</p>

					<dl class="v-kv-grid">
						{#if v.ruleId}
							<div class="v-kv-row">
								<dt>Rule</dt>
								<dd>{v.ruleId}{v.owaspAsi ? ` (${v.owaspAsi})` : ''}</dd>
							</div>
						{/if}
						{#if shortDigest(v.receiptDigest)}
							<div class="v-kv-row">
								<dt>Receipt ID</dt>
								<dd class="v-mono-accent">{shortDigest(v.receiptDigest, 12)}</dd>
							</div>
						{/if}
					</dl>

					<div class="v-proof-row">
						<code class="v-proof-cli">{v.commitProofCli || DEFAULT_COMMIT_PROOF_CLI}</code>
						<button
							type="button"
							class="v-act-btn"
							onclick={() => copyText(v.commitProofCli || DEFAULT_COMMIT_PROOF_CLI, 'proof')}
						>
							{copiedProofCli ? 'Copied' : 'Copy Proof CLI'}
						</button>
					</div>
				{:else}
					<div class="v-sec-empty">No execution gate receipt recorded for this item.</div>
				{/if}
			</section>

			<!-- SECTION 04: BLAST RADIUS & TEACH CORRECT RULE -->
			<section class="v-drawer-section">
				<div class="v-sec-head">
					<span class="v-sec-title">04 · Blast Radius &amp; Teach Correct Rule</span>
				</div>

				{#if whyData.blastRadius.affectedFiles.length > 0}
					<div class="v-sub-label">Affected Repository Files</div>
					<div class="v-chip-wrap">
						{#each whyData.blastRadius.affectedFiles as fp (fp)}
							<button
								type="button"
								class="v-file-badge"
								onclick={() => onFilterByFile(fp)}
								title="Filter workspace to {fp}"
							>
								{smartMiddlePath(fp, 36)}
							</button>
						{/each}
					</div>
				{/if}

				{#if whyData.blastRadius.dependentMemories.length > 0}
					<div class="v-sub-label">Dependent Strata Memories ({whyData.blastRadius.dependentMemories.length})</div>
					<div class="v-dep-list">
						{#each whyData.blastRadius.dependentMemories as dep (dep.id)}
							<button
								type="button"
								class="v-dep-row"
								onclick={() => onSelectMemory(dep.id)}
							>
								<span class="v-dep-rel">{dep.relation}</span>
								<span class="v-dep-head">{dep.headline}</span>
							</button>
						{/each}
					</div>
				{/if}

				{#if whyData.blastRadius.contradictions.length > 0}
					<div class="v-sub-label v-amber-text">
						Active Contradictions ({whyData.blastRadius.contradictions.length})
					</div>
					{#each whyData.blastRadius.contradictions as contra (`${contra.memory_a_id}-${contra.memory_b_id}`)}
						<div class="v-contra-box">
							<div>A: {contra.memory_a_preview}</div>
							<div>B: {contra.memory_b_preview}</div>
						</div>
					{/each}
				{/if}

				<form class="v-teach-form" onsubmit={handleTeachSubmit}>
					<div class="v-teach-top">
						<span class="v-sub-label">Save Corrective Team Rule / Decision</span>
						{#if inferredTargetFile}
							<span class="v-auto-tag" title="Auto-tagged with file:{inferredTargetFile}">
								file:{smartMiddlePath(inferredTargetFile, 24)}
							</span>
						{/if}
					</div>

					<div class="v-type-segmented" role="group" aria-label="Memory node type">
						{#each [
							{ val: 'decision', label: 'Decision' },
							{ val: 'fact', label: 'Fact' },
							{ val: 'pattern', label: 'Pattern' }
						] as opt (opt.val)}
							<button
								type="button"
								class="v-seg-btn"
								data-active={ruleType === opt.val ? 'true' : 'false'}
								onclick={() => (ruleType = opt.val as 'decision' | 'fact' | 'pattern')}
							>
								{opt.label}
							</button>
						{/each}
					</div>

					<textarea
						bind:value={ruleContent}
						rows="2"
						placeholder="State the standing engineering rule or architectural decision..."
						class="v-teach-input"
					></textarea>

					<div class="v-teach-footer">
						<button
							type="submit"
							class="v-teach-submit"
							disabled={teachBusy || ruleContent.trim().length === 0}
						>
							{teachBusy ? 'Committing to Strata…' : 'Save Corrective Rule'}
						</button>
						{#if teachSavedMessage}
							<span class="v-teach-saved">{teachSavedMessage}</span>
						{/if}
					</div>
				</form>
			</section>
		{/if}
	</div>
</aside>

<style>
	.v-why-drawer {
		display: flex;
		flex-direction: column;
		width: 388px;
		flex-shrink: 0;
		height: 100%;
		background: #0E1217;
		border-left: 1px solid #232C38;
		z-index: 30;
	}

	.v-drawer-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		height: 32px;
		padding: 0 10px 0 12px;
		background: #141A21;
		border-bottom: 1px solid #232C38;
		flex-shrink: 0;
	}

	.v-drawer-title-group {
		display: inline-flex;
		align-items: center;
		gap: 7px;
	}

	.v-drawer-head-actions {
		display: inline-flex;
		align-items: center;
		gap: 5px;
	}

	.v-drawer-diamond {
		width: 7px;
		height: 7px;
		background: #36BFFA;
		clip-path: polygon(50% 0%, 100% 50%, 50% 100%, 0% 50%);
	}

	.v-drawer-diamond[data-kind='stop'] {
		background: #F04438;
	}

	.v-drawer-diamond[data-kind='allow'] {
		background: #28C780;
	}

	.v-drawer-title {
		font-size: 11px;
		font-weight: 600;
		letter-spacing: 0.06em;
		color: #EDF2F7;
	}

	.v-drawer-zoom {
		height: 22px;
		padding: 0 8px;
		background: #0E1217;
		border: 1px solid #2A3646;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 5px 100%, 0 calc(100% - 5px));
		color: #36BFFA;
		font-family: inherit;
		font-size: 10px;
		font-weight: 600;
		cursor: pointer;
	}

	.v-drawer-zoom[data-active='true'] {
		background: rgba(54, 191, 250, 0.14);
		border-color: #36BFFA;
	}

	.v-drawer-close {
		height: 22px;
		padding: 0 8px;
		background: #0E1217;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 5px) 0, 100% 5px, 100% 100%, 5px 100%, 0 calc(100% - 5px));
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
	}

	.v-drawer-close:hover {
		border-color: #36BFFA;
		color: #EDF2F7;
	}

	.v-drawer-body {
		flex: 1;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
	}

	.v-drawer-loading {
		padding: 18px 14px;
		font-size: 11px;
		color: #A3B1C2;
	}

	.v-drawer-section {
		padding: 12px;
		border-bottom: 1px solid #232C38;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.v-sec-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
	}

	.v-sec-title {
		font-size: 10.5px;
		font-weight: 600;
		color: #36BFFA;
		letter-spacing: 0.03em;
	}

	.v-sec-count {
		font-size: 10px;
		padding: 1px 6px;
		background: #141A21;
		border: 1px solid #232C38;
		clip-path: polygon(3px 0, 100% 0, calc(100% - 3px) 100%, 0 100%);
		color: #A3B1C2;
	}

	.v-sec-empty {
		font-size: 11px;
		line-height: 1.5;
		color: #6E7E91;
	}

	.v-input-list {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.v-input-card {
		padding: 8px 10px;
		background: #141A21;
		border: 1px solid #232C38;
		border-left: 2px solid #36BFFA;
		clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
		display: flex;
		flex-direction: column;
		gap: 5px;
	}

	.v-input-card[data-kind='rule'] {
		border-left-color: #F04438;
	}

	.v-input-card[data-suppressed='true'] {
		opacity: 0.55;
		border-left-color: #F79009;
	}

	.v-input-meta {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		justify-content: space-between;
		gap: 6px;
	}

	.v-badge-rule {
		padding: 1px 7px;
		background: rgba(240, 68, 56, 0.14);
		border: 1px solid rgba(240, 68, 56, 0.45);
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #F04438;
		font-size: 10px;
		font-weight: 600;
	}

	.v-file-badge {
		padding: 1px 7px;
		background: #090B0E;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #36BFFA;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
		text-align: left;
	}

	.v-file-badge:hover {
		border-color: #36BFFA;
	}

	.v-meta-dim {
		font-size: 10px;
		color: #A3B1C2;
	}

	.v-input-headline {
		font-size: 11.5px;
		font-weight: 600;
		line-height: 1.4;
		color: #EDF2F7;
	}

	.v-input-copy {
		font-size: 11px;
		line-height: 1.45;
		color: #A3B1C2;
		max-height: 76px;
		overflow-y: auto;
		white-space: pre-wrap;
		word-break: break-word;
	}

	.v-input-actions {
		display: flex;
		align-items: center;
		gap: 6px;
		margin-top: 2px;
	}

	.v-act-btn {
		height: 22px;
		padding: 0 9px;
		background: #0E1217;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px));
		color: #EDF2F7;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
		white-space: nowrap;
	}

	.v-act-btn:hover:not(:disabled) {
		border-color: #36BFFA;
		color: #36BFFA;
	}

	.v-act-danger {
		border-color: rgba(240, 68, 56, 0.45);
		color: #F04438;
	}

	.v-act-danger:hover:not(:disabled) {
		border-color: #F04438;
		background: rgba(240, 68, 56, 0.12);
		color: #F04438;
	}

	.v-suppressed-tag {
		font-size: 10px;
		color: #F79009;
	}

	.v-inline-copy {
		height: 20px;
		padding: 0 7px;
		background: #141A21;
		border: 1px solid #232C38;
		border-radius: 0;
		clip-path: polygon(4px 0, 100% 0, calc(100% - 4px) 100%, 0 100%);
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
	}

	.v-inline-copy:hover {
		border-color: #36BFFA;
		color: #EDF2F7;
	}

	.v-kv-grid {
		margin: 0;
		display: flex;
		flex-direction: column;
		border: 1px solid #232C38;
		background: #090B0E;
	}

	.v-kv-row {
		display: grid;
		grid-template-columns: 92px 1fr;
		border-bottom: 1px solid #19202A;
		font-size: 10.5px;
	}

	.v-kv-row:last-child {
		border-bottom: 0;
	}

	.v-kv-row dt {
		padding: 4px 8px;
		color: #6E7E91;
		border-right: 1px solid #19202A;
		background: #0E1217;
	}

	.v-kv-row dd {
		margin: 0;
		padding: 4px 8px;
		color: #EDF2F7;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-mono-accent {
		color: #36BFFA;
	}

	.v-command-block {
		margin: 0;
		padding: 8px 9px;
		background: #090B0E;
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
		color: #EDF2F7;
		font-family: inherit;
		font-size: 11px;
		line-height: 1.45;
		white-space: pre-wrap;
		word-break: break-word;
		max-height: 132px;
		overflow-y: auto;
	}

	.v-verdict-banner {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 6px;
		padding: 6px 10px;
		background: #141A21;
		border: 1px solid #232C38;
		border-left: 3px solid #28C780;
		clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
		font-size: 11px;
		color: #EDF2F7;
	}

	.v-verdict-banner[data-decision='STOPPED'] {
		border-left-color: #F04438;
		background: rgba(240, 68, 56, 0.11);
	}

	.v-verdict-banner[data-decision='STOPPED'] .v-verdict-word {
		color: #F04438;
		font-weight: 700;
	}

	.v-verdict-banner[data-decision='ALLOWED'] .v-verdict-word {
		color: #28C780;
		font-weight: 700;
	}

	.v-verdict-banner[data-decision='RECORDED'] {
		border-left-color: #36BFFA;
	}

	.v-verdict-banner[data-decision='RECORDED'] .v-verdict-word {
		color: #36BFFA;
		font-weight: 700;
	}

	.v-verdict-detail {
		margin: 0;
		font-size: 11px;
		line-height: 1.45;
		color: #A3B1C2;
	}

	.v-proof-row {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 6px;
		padding: 5px 7px;
		background: #090B0E;
		border: 1px solid #232C38;
	}

	.v-proof-cli {
		font-size: 10px;
		color: #28C780;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-sub-label {
		font-size: 10px;
		font-weight: 600;
		color: #A3B1C2;
	}

	.v-amber-text {
		color: #F79009;
	}

	.v-chip-wrap {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}

	.v-dep-list {
		display: flex;
		flex-direction: column;
		border: 1px solid #232C38;
	}

	.v-dep-row {
		display: flex;
		align-items: center;
		gap: 7px;
		padding: 5px 8px;
		background: #141A21;
		border: 0;
		border-bottom: 1px solid #19202A;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 10.5px;
		text-align: left;
		cursor: pointer;
	}

	.v-dep-row:last-child {
		border-bottom: 0;
	}

	.v-dep-row:hover {
		background: #1A222D;
		color: #36BFFA;
	}

	.v-dep-rel {
		font-size: 9.5px;
		color: #6E7E91;
		flex-shrink: 0;
	}

	.v-dep-head {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.v-contra-box {
		padding: 6px 8px;
		background: rgba(247, 144, 9, 0.08);
		border: 1px solid rgba(247, 144, 9, 0.4);
		font-size: 10.5px;
		line-height: 1.45;
		color: #EDF2F7;
	}

	.v-teach-form {
		margin-top: 4px;
		padding: 9px;
		background: #141A21;
		border: 1px solid #232C38;
		clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
		display: flex;
		flex-direction: column;
		gap: 7px;
	}

	.v-teach-top {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 6px;
	}

	.v-auto-tag {
		font-size: 9.5px;
		padding: 1px 6px;
		background: #090B0E;
		border: 1px solid #232C38;
		clip-path: polygon(3px 0, 100% 0, calc(100% - 3px) 100%, 0 100%);
		color: #36BFFA;
		white-space: nowrap;
	}

	.v-type-segmented {
		display: grid;
		grid-template-columns: repeat(3, 1fr);
		border: 1px solid #232C38;
	}

	.v-seg-btn {
		height: 22px;
		background: #090B0E;
		border: 0;
		border-right: 1px solid #232C38;
		border-radius: 0;
		color: #A3B1C2;
		font-family: inherit;
		font-size: 10px;
		cursor: pointer;
	}

	.v-seg-btn:last-child {
		border-right: 0;
	}

	.v-seg-btn[data-active='true'] {
		background: #1A222D;
		color: #36BFFA;
		font-weight: 600;
	}

	.v-teach-input {
		width: 100%;
		padding: 6px 8px;
		background: #090B0E;
		border: 1px solid #232C38;
		border-radius: 0;
		color: #EDF2F7;
		font-family: inherit;
		font-size: 11px;
		line-height: 1.4;
		resize: vertical;
	}

	.v-teach-input:focus {
		border-color: #36BFFA;
		outline: none;
	}

	.v-teach-footer {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 8px;
	}

	.v-teach-submit {
		height: 26px;
		padding: 0 12px;
		background: #0E1217;
		border: 1px solid #28C780;
		border-radius: 0;
		clip-path: polygon(0 0, calc(100% - 7px) 0, 100% 7px, 100% 100%, 7px 100%, 0 calc(100% - 7px));
		color: #28C780;
		font-family: inherit;
		font-size: 10.5px;
		font-weight: 600;
		cursor: pointer;
	}

	.v-teach-submit:hover:not(:disabled) {
		background: rgba(40, 199, 128, 0.14);
	}

	.v-teach-submit:disabled {
		opacity: 0.4;
		border-color: #232C38;
		color: #6E7E91;
		cursor: default;
	}

	.v-teach-saved {
		font-size: 10px;
		color: #28C780;
	}
</style>
