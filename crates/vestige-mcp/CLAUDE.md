<!-- vestige:projection:begin scope=user format=claude-md -->
## Vestige memory (projected)

1 durable memories from scope `user`. Change them in Vestige, not here: the next projection replaces this block. The comment at the end of each line is the memory id.

### Decisions
- # Decision: Use zero-copy slice ## Context Avoids allocation ## Decision Use zero-copy slice [DECISION-WHY] Root Cause: Owned String copies doubled heap allocations on hot path. Invariant: Parser borrows &str from caller input. Rejected Alternatives: - Return `String::from(s)` => REJECTED: Allocates on every call. Verification: full_nervous_system_liveness_e2e <!-- vestige:mem-0000000000000001 -->
<!-- vestige:projection:end -->
