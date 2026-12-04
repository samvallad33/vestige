<script lang="ts">
	import { goto } from '$app/navigation';
	import { onMount } from 'svelte';
	import { base } from '$app/paths';
	import { HOME_ROUTE } from '$lib/os-routes';
	import { TRACE_SEEN_KEY } from '$lib/trace/trace-data';
	import HomeHub from '$lib/marketing/HomeHub.svelte';

	const isPublicSite = __VESTIGE_PUBLIC_SITE__;

	// The VestigeOS home is the Palace (the spatial launcher), NOT /graph. Use the
	// base-safe path so /dashboard/ lands on /dashboard/palace — a bare
	// goto('/graph') escapes the configured base and 404s on the deployed site.
	//
	// A first visit opens Trace instead, so the first thing anyone sees is
	// their own day answered by exact handle, with its receipt. Trace marks
	// itself seen; storage can be blocked, in which case the Palace wins.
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
			content="Vestige dashboard: the Strata log, its timeline, its receipts and its causal walks."
		/>
	{/if}
</svelte:head>

{#if isPublicSite}
	<HomeHub />
{/if}
