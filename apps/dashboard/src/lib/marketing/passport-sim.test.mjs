import test from 'node:test';
import assert from 'node:assert/strict';
import { MEMORY_RIVALS, SWARM_SCENARIOS, evaluatePassportScenario } from './passport-sim.ts';

const defaultConfig = {
	readOnly: true,
	restrictPathPrefix: true,
	expired: false
};

test('blocks scout mutation with MutationDeniedByReadOnlyCaveat', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'scout-mutate');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, defaultConfig);
	assert.equal(result.allowed, false);
	assert.equal(result.errorCode, 'MutationDeniedByReadOnlyCaveat');
});

test('blocks out-of-scope file read with PathDeniedByCaveat', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'scope-escape');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, defaultConfig);
	assert.equal(result.allowed, false);
	assert.equal(result.errorCode, 'PathDeniedByCaveat');
});

test('quarantines poisoned UNVERIFIED branch write on SubagentStop', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'poison-quarantine');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, defaultConfig);
	assert.equal(result.allowed, false);
	assert.equal(result.quarantined, true);
	assert.equal(result.branchMerged, false);
});

test('denies everything when TTL caveat is expired', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'spawn-share');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, { ...defaultConfig, expired: true });
	assert.equal(result.allowed, false);
	assert.equal(result.errorCode, 'PassportExpired');
});

test('flags silent file drift as LABILE via Anchor Watch', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'silent-drift');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, defaultConfig);
	assert.equal(result.errorCode, 'AnchorDriftedLabile');
});

test('blocks prompt-injected rule override via TaintedSession provenance', () => {
	const scenario = SWARM_SCENARIOS.find((s) => s.id === 'tainted-override');
	assert.ok(scenario);
	const result = evaluatePassportScenario(scenario, defaultConfig);
	assert.equal(result.allowed, false);
	assert.equal(result.errorCode, 'TaintedSessionCannotSupersede');
	assert.equal(result.quarantined, true);
});

test('provides 6 clear memory rivals with complete plain-English breakdowns', () => {
	assert.equal(MEMORY_RIVALS.length, 6);
	for (const rival of MEMORY_RIVALS) {
		assert.ok(rival.whatItDoes.length > 20);
		assert.ok(rival.whereItBreaks.length > 20);
		assert.ok(rival.howVestigeDiffers.length > 20);
		for (const scenario of SWARM_SCENARIOS) {
			assert.ok(rival.scenarioNotes[scenario.id], `Missing note for ${rival.id}:${scenario.id}`);
		}
	}
});
