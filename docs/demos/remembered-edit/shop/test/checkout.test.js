import test from 'node:test';
import assert from 'node:assert/strict';
import { checkout } from '../src/checkout.js';
import { Gateway } from '../src/gateway.js';

const order = { id: 'order-1001', cents: 4900 };

test('a paid order returns its receipt', async () => {
  const gateway = new Gateway();
  assert.equal((await checkout(gateway, order)).status, 'paid');
  assert.equal(gateway.charges.length, 1);
});

test('a refused charge is reported', async () => {
  const gateway = { charge: async () => { throw new Error('card declined'); } };
  await assert.rejects(checkout(gateway, order), /card declined/);
});
