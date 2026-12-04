#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
let targetDir = '.';
let badgeOut = '';

for (let i = 0; i < args.length; i++) {
	if (args[i] === '--badge' && args[i + 1]) {
		badgeOut = args[i + 1];
		i++;
	} else if (!args[i].startsWith('-')) {
		targetDir = args[i];
	}
}

const root = path.resolve(targetDir);

function existsAny(candidates) {
	return candidates.some((rel) => fs.existsSync(path.join(root, rel)));
}

function workflowsContain(pattern) {
	const wfDir = path.join(root, '.github', 'workflows');
	if (!fs.existsSync(wfDir)) return false;
	for (const file of fs.readdirSync(wfDir)) {
		if (!file.endsWith('.yml') && !file.endsWith('.yaml')) continue;
		const content = fs.readFileSync(path.join(wfDir, file), 'utf8');
		if (pattern.test(content)) return true;
	}
	return false;
}

const checks = [
	{
		id: 'AGENT_RULES',
		owasp: 'ASI01',
		label: 'Explicit agent instructions (AGENTS.md / CLAUDE.md / GEMINI.md)',
		pass: existsAny(['AGENTS.md', 'CLAUDE.md', 'GEMINI.md', '.cursorrules'])
	},
	{
		id: 'PRE_COMMIT',
		owasp: 'ASI02',
		label: 'Local pre-commit or lefthook enforcement',
		pass: existsAny(['.pre-commit-hooks.yaml', '.pre-commit-config.yaml', '.lefthook.yml', 'lefthook.yml', '.lefthook/vestige.yml'])
	},
	{
		id: 'CI_TESTS',
		owasp: 'ASI09',
		label: 'Automated GitHub Actions CI workflows present',
		pass: existsAny(['.github/workflows'])
	},
	{
		id: 'PROOF_PR',
		owasp: 'ASI04',
		label: 'Offline Proof-Carrying PR or SARIF verification in CI',
		pass: workflowsContain(/proof-carrying-pr|upload-sarif|vestige-shield|vestige-causal-gate/i)
	},
	{
		id: 'SECURITY_POLICY',
		owasp: 'ASI03',
		label: 'Security reporting policy (SECURITY.md)',
		pass: existsAny(['SECURITY.md', '.github/SECURITY.md'])
	},
	{
		id: 'DEVCONTAINER',
		owasp: 'ASI05',
		label: 'Reproducible sandbox or devcontainer configuration',
		pass: existsAny(['.devcontainer/devcontainer.json', 'Dockerfile', 'Dockerfile.airgap'])
	},
	{
		id: 'SECRET_HYGIENE',
		owasp: 'ASI06',
		label: 'Gitignore excludes .env secret files',
		pass: fs.existsSync(path.join(root, '.gitignore')) && /\.env/m.test(fs.readFileSync(path.join(root, '.gitignore'), 'utf8'))
	},
	{
		id: 'MACHINE_DOCS',
		owasp: 'ASI01',
		label: 'Agent-readable discovery manifest (llms.txt / context7.json / server.json)',
		pass: existsAny(['llms.txt', 'llms-install.md', 'context7.json', 'server.json'])
	},
	{
		id: 'DEPENDENCY_LOCK',
		owasp: 'ASI04',
		label: 'Pinned dependency lockfile present',
		pass: existsAny(['Cargo.lock', 'pnpm-lock.yaml', 'package-lock.json', 'yarn.lock', 'uv.lock', 'poetry.lock'])
	},
	{
		id: 'PROVENANCE_WELL_KNOWN',
		owasp: 'ASI06',
		label: 'Machine-readable provenance or MCP card under .well-known/',
		pass: existsAny(['.well-known/ai-provenance.json', '.well-known/mcp/server-card.json', '.well-known/agent-card.json'])
	}
];

const passed = checks.filter((c) => c.pass).length;
const score = Math.round((passed / checks.length) * 100);
const grade =
	score >= 95 ? 'A+' : score >= 85 ? 'A' : score >= 75 ? 'B' : score >= 60 ? 'C' : score >= 45 ? 'D' : 'F';
const color = score >= 85 ? '#29F2A9' : score >= 65 ? '#22C7DE' : '#FF5F6D';

console.log(`\nVestige OWASP Agent-Safety Grade: ${grade} (${score}/100)`);
console.log(`Repository: ${root}\n`);
for (const c of checks) {
	console.log(`  [${c.pass ? 'PASS' : 'MISS'}] ${c.owasp} ${c.id}: ${c.label}`);
}

const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="214" height="24" role="img" aria-label="Vestige Agent-Safe: ${grade} (${score}%)">
  <rect width="142" height="24" rx="4" fill="#07100D"/>
  <rect x="138" width="76" height="24" rx="4" fill="${color}"/>
  <rect x="138" width="6" height="24" fill="${color}"/>
  <g font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11" font-weight="700">
    <text x="10" y="16" fill="#EAFFFB">VESTIGE SAFE</text>
    <text x="150" y="16" fill="#020307">${grade} ${score}%</text>
  </g>
</svg>\n`;

if (badgeOut) {
	const outPath = path.resolve(badgeOut);
	fs.mkdirSync(path.dirname(outPath), { recursive: true });
	fs.writeFileSync(outPath, svg, 'utf8');
	console.log(`\nWrote SVG badge: ${outPath}`);
}

console.log('\nHarden any missing checks in one command: npx @vestige/init');
