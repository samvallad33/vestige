<script lang="ts">
	import { page } from '$app/stores';
	import { base } from '$app/paths';

	const missing = $derived($page.status === 404);
	const message = $derived($page.error?.message ?? '');
</script>

<svelte:head>
	<title>{missing ? 'Route Not Found' : 'Control Plane Error'} · Vestige</title>
</svelte:head>

<main class="v-err-shell">
	<div class="v-err-slab">
		<p class="v-err-kicker">{missing ? 'HTTP 404 · UNMAPPED ROUTE' : `HTTP ${$page.status} · FAULT`}</p>
		<h1>{missing ? 'Route is not mapped on this control plane.' : 'Control plane view failed to render.'}</h1>
		<p class="v-err-copy">
			{message ||
				(missing
					? 'The requested URL does not correspond to an active Vestige workspace view. Strata state and hook enforcement remain active.'
					: 'An unhandled client exception interrupted rendering. Strata records and receipts were not modified.')}
		</p>
		<nav class="v-err-actions" aria-label="Recovery destinations">
			<a href="{base}/observatory" class="v-err-primary">Open Live Control Plane</a>
			<a href="{base}/memories" class="v-err-secondary">Memory &amp; Contradictions</a>
		</nav>
	</div>
</main>

<style>
	.v-err-shell {
		min-height: 100dvh;
		display: grid;
		place-items: center;
		padding: 24px;
		background: #090B0E;
		color: #EDF2F7;
	}

	.v-err-slab {
		width: min(520px, 100%);
		padding: 24px;
		background: #0E1217;
		border: 1px solid #232C38;
		border-left: 2px solid #F04438;
		border-radius: 0;
	}

	.v-err-kicker {
		margin: 0 0 8px;
		font-size: 11px;
		letter-spacing: 0.12em;
		color: #F04438;
	}

	h1 {
		margin: 0 0 10px;
		font-size: 18px;
		font-weight: 600;
		line-height: 1.35;
		color: #EDF2F7;
	}

	.v-err-copy {
		margin: 0 0 18px;
		font-size: 12px;
		line-height: 1.6;
		color: #A3B1C2;
	}

	.v-err-actions {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
	}

	.v-err-primary,
	.v-err-secondary {
		display: inline-flex;
		align-items: center;
		height: 30px;
		padding: 0 12px;
		font-size: 11px;
		text-decoration: none;
		border-radius: 0;
	}

	.v-err-primary {
		background: #141A21;
		border: 1px solid #36BFFA;
		color: #36BFFA;
	}

	.v-err-primary:hover {
		background: #1A222D;
	}

	.v-err-secondary {
		background: #141A21;
		border: 1px solid #232C38;
		color: #EDF2F7;
	}

	.v-err-secondary:hover {
		border-color: #344255;
	}
</style>
