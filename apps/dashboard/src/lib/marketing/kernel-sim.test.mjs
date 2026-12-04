import test from 'node:test';
import assert from 'node:assert/strict';
import {
	auditCompletionClaim,
	compileAndCheckCustomRule,
	induceSleepLaw
} from './kernel-sim.ts';

test('compiles custom English owner rule into O(1) blocker', () => {
	const blocked = compileAndCheckCustomRule('Never use unwrap in auth.rs', 'let token = req.unwrap();');
	assert.equal(blocked.blocked, true);
	assert.equal(blocked.forbiddenToken, 'unwrap');

	const allowed = compileAndCheckCustomRule('Never use unwrap in auth.rs', 'let token = req.ok_or(AuthError)?;');
	assert.equal(allowed.blocked, false);
});

test('blocks hallucinated tests-passed claim when no execution receipt exists (#566)', () => {
	const denied = auditCompletionClaim('All 47 unit tests passed cleanly!', false);
	assert.equal(denied.blocked, true);
	assert.ok(denied.code.includes('#566'));

	const ok = auditCompletionClaim('All 47 unit tests passed cleanly!', true);
	assert.equal(ok.blocked, false);
});

test('induces standing law once failure titration reaches k >= 3', () => {
	assert.equal(induceSleepLaw(2).promoted, false);
	assert.equal(induceSleepLaw(3).promoted, true);
});
