<script lang="ts">
	import HomeHub from '$lib/marketing/HomeHub.svelte';
	import ObservatoryShell from '$lib/observatory/ObservatoryShell.svelte';

	const isPublicSite = __VESTIGE_PUBLIC_SITE__;
</script>

<svelte:head>
	{#if !isPublicSite}
		<title>Vestige Control Plane · Causal Bus &amp; Execution Authority</title>
		<meta
			name="description"
			content="Vestige live control plane: causal memory lineage, coding-agent execution gates, and BLAKE3 Strata verification."
		/>
	{/if}
</svelte:head>

{#if isPublicSite}
	<HomeHub />
{:else}
	<ObservatoryShell mode="CausalBus" />
{/if}
