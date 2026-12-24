// A payment gateway that behaves like real ones: the first reply can get lost
// after the money has already moved. Keys are remembered, so a repeat of the
// same key is answered from the first charge.
export class Gateway {
  constructor({ loseFirstReply = false } = {}) {
    this.loseFirstReply = loseFirstReply;
    this.charges = [];
    this.keys = new Map();
  }

  async charge(orderId, cents, { idempotencyKey } = {}) {
    if (idempotencyKey && this.keys.has(idempotencyKey)) return this.keys.get(idempotencyKey);
    const receipt = { orderId, cents, status: 'paid' };
    this.charges.push(receipt);
    if (idempotencyKey) this.keys.set(idempotencyKey, receipt);
    if (this.loseFirstReply) {
      this.loseFirstReply = false;
      throw new Error('gateway timeout');
    }
    return receipt;
  }
}
