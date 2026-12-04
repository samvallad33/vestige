import test from 'node:test';
import assert from 'node:assert/strict';
import { SWARM_SCENARIOS, evaluatePassportScenario } from './passport-sim.ts';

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
