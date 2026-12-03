<script lang="ts">
	import HubShell from '$lib/marketing/HubShell.svelte';
	import { ACTION_REPO_URL, RELEASE_DATE, SITE_URL, baseSoftwareSchema } from '$lib/marketing/data';

	const jsonLd = {
		'@context': 'https://schema.org',
		'@graph': [
			baseSoftwareSchema(),
			{
				'@type': 'TechArticle',
				headline: 'Proof-Carrying PRs: Offline in-toto DSSE Verification for AI Pull Requests',
				datePublished: RELEASE_DATE,
				dateModified: RELEASE_DATE,
				proficiencyLevel: 'Expert',
				url: `${SITE_URL}/proof-carrying-pr/`
			}
		]
	};
</script>

<HubShell
	title="Proof-Carrying PRs | Offline in-toto DSSE GitHub Action for AI Pull Requests"
	description="Verify that an AI coding agent actually ran and passed tests on the exact git tree being merged using standard in-toto Statement v1 DSSE envelopes signed with Ed25519 keys."
	path="/proof-carrying-pr/"
	{jsonLd}
>
	<article class="space-y-8">
		<header class="space-y-4 border-b border-[#243836] pb-8">
			<p class="text-xs font-semibold uppercase tracking-widest text-[#29F2A9]">
				Offline in-toto Statement v1 and DSSE Verification
			</p>
			<h1 class="text-3xl font-bold text-white md:text-4xl">
				How do you prove an AI coding agent actually ran tests before a pull request merges?
			</h1>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				Vestige signs local test executions from your witness allowlist inside an in-toto Statement v1 payload wrapped in a DSSE envelope with an Ed25519 did:key. In CI, the standalone proof-carrying-pr-action checks the git tree hash completely offline against keys pinned on the base branch.
			</p>
		</header>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">Drop-in GitHub Actions workflow</h2>
			<p class="text-sm leading-relaxed text-[#c6deda]">
				The verifier never connects to a third-party cloud service and never opens a developer's local Vestige store. Changing a single byte in the repository tree or bundle fails verification immediately.
			</p>
			<pre class="overflow-x-auto rounded-lg border border-[#243836] bg-[#07100D] p-4 text-xs text-[#29F2A9]"><code>name: Proof-carrying PR
on: [pull_request]

jobs:
  verify:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: $&#123;&#123; github.event.pull_request.head.sha &#125;&#125;
          fetch-depth: 0
      - uses: samvallad33/proof-carrying-pr-action@v1</code></pre>
		</section>

		<section class="space-y-4">
			<h2 class="text-2xl font-bold text-white">What the signed DSSE bundle binds together</h2>
			<ul class="list-disc space-y-2 pl-5 text-sm text-[#c6deda]">
				<li>The exact git tree object identifier, so squashes or rebases that preserve the tested tree stay valid while any untested edit fails.</li>
				<li>Every command listed in <code class="text-white">.vestige/witness.toml</code>, its exit status, and the SHA-256 digest of its output, rejecting fake runners that report zero executed tests.</li>
				<li>Failure pairing edges and Operator safety stops from the same development session for complete code-review traceability.</li>
			</ul>
			<p class="text-xs text-[#8aa9a5]">
				Action repository: <a href={ACTION_REPO_URL} class="text-[#22C7DE] underline">{ACTION_REPO_URL}</a>
			</p>
		</section>
	</article>
</HubShell>
