export async function checkout(gateway, order) {
  return gateway.charge(order.id, order.cents);
}
