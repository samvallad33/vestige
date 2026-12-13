<script lang="ts">
	import { goto } from '$app/navigation';
	import { onMount } from 'svelte';
	import { base } from '$app/paths';
	import HomeHub from '$lib/marketing/HomeHub.svelte';

	const isPublicSite = __VESTIGE_PUBLIC_SITE__;
	const HOME_ROUTE = '/palace';
	const TRACE_SEEN_KEY = 'vestige_trace_seen';

	if (!isPublicSite) {
		onMount(() => {
			let seen = true;
			try {
				seen = localStorage.getItem(TRACE_SEEN_KEY) === '1';
			} catch {
				seen = true;
			}
			goto(`${base}${seen ? HOME_ROUTE : '/trace'}`, { replaceState: true });
		});
	}
</script>

<svelte:head>
	{#if !isPublicSite}
		<title>Vestige</title>
		<meta
			name="description"
			content="Vestige Observatory: live WebGPU + Slang + CubeCL telemetry spine for Strata, Guard, and RSB."
		/>
	{/if}
</svelte:head>

{#if isPublicSite}
	<HomeHub />
{/if}
