// What one customer sees when the gateway's first reply is lost.
import { checkout } from './src/checkout.js';
import { Gateway } from './src/gateway.js';

const gateway = new Gateway({ loseFirstReply: true });
let screen;
try {
  screen = (await checkout(gateway, { id: 'order-1001', cents: 4900 })).status;
} catch (error) {
  screen = `error: ${error.message}`;
}
const taken = gateway.charges.reduce((sum, c) => sum + c.cents, 0) / 100;
console.log(`Checkout says "${screen}". Order total $49. Money taken: $${taken}.`);
