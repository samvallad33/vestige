import { RELEASE_DATE, SITE_URL } from '$lib/marketing/data';

export const prerender = true;

const ROUTES = [
	'/',
	'/playground/',
	'/benchmarks/',
	'/vs/',
	'/vs/mem0/',
	'/vs/zep/',
	'/vs/cognee/',
	'/vs/claude-mem/',
	'/vs/supermemory/',
	'/vs/letta/',
	'/vs/mcp-security/',
	'/hooks/',
	'/proof-carrying-pr/',
	'/audit-log/'
];

export function GET() {
	const urls = ROUTES.map(
		(route) => `  <url>
    <loc>${SITE_URL}${route}</loc>
    <lastmod>${RELEASE_DATE}</lastmod>
    <changefreq>weekly</changefreq>
  </url>`
	).join('\n');

	const xml = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${urls}
</urlset>
`;

	return new Response(xml, {
		headers: {
			'Content-Type': 'application/xml; charset=utf-8'
		}
	});
}
