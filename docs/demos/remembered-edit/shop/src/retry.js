export async function withRetry(call, attempts = 3) {
  let last;
  for (let i = 0; i < attempts; i += 1) {
    try {
      return await call();
    } catch (error) {
      last = error;
    }
  }
  throw last;
}
