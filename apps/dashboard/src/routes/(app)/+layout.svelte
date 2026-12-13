<script lang="ts">
	let { children } = $props();
</script>

<svelte:head>
	<title>Vestige Control Plane // Live Slang WebGPU &amp; Strata</title>
	<meta
		name="description"
		content="Vestige Stateful AI Agent Control Plane: live Slang WebGPU + CubeCL spatial causal stage for Strata and vestige-hook."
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
		background: #020407;
		color: #f2f5f8;
		border-radius: 0;
	}
</style>
