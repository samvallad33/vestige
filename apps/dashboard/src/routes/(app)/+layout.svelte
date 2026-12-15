<script lang="ts">
	let { children } = $props();
</script>

<svelte:head>
	<title>Vestige Control Plane · Causal Bus &amp; Strata Authority</title>
	<meta
		name="description"
		content="Vestige Stateful AI Agent Control Plane: live WebGPU causal bus, deterministic execution gates, and Strata proof verification."
	/>
</svelte:head>

<div class="v-app-shell">
	{@render children()}
</div>

<style>
	.v-app-shell {
		position: relative;
		width: 100%;
		height: 100dvh;
		overflow: hidden;
		background: #090B0E;
		color: #EDF2F7;
		border-radius: 0;
	}
</style>
