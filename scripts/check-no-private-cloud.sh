#!/usr/bin/env bash
# check-no-private-cloud.sh — Fail if private Vestige Cloud *service* code leaks
# into this public repository.
set -u

cd "$(git rev-parse --show-toplevel)" || {
  echo "check-no-private-cloud: not inside a git repository" >&2
  exit 2
}

PATTERNS=(
  'name = "vestige-cloud"'
  'Vestige Cloud — hosted managed-sync blob service'
  'Sync-key store and authentication'
  'Blob storage for the managed-sync service'
  'Lemon Squeezy webhook handling'
  'Transactional email delivery via Resend'
  'LEMONSQUEEZY_WEBHOOK_SECRET'
  'lemonsqueezy'
  'vestige-stripe-test-control-plane'
  'VESTIGE_STRIPE_TEST_'
  'managed_continuity'
  'stripe_test_control_plane'
  'sync_keys SET key_hash'
)

PRIVATE_PATHS=(
  'src/stripe_test_control_plane.rs'
)

EXCLUDES=(
  ':(exclude)scripts/check-no-private-cloud.sh'
)

violations=0
report=""

for pat in "${PATTERNS[@]}"; do
  hits=$(git grep -Ini -F -e "$pat" -- "${EXCLUDES[@]}")
  rc=$?
  if [ "$rc" -eq 0 ]; then
    if [ -n "$hits" ]; then
      violations=$((violations + 1))
      report+=$'\n'"  ✗ private-service marker found: \"$pat\""$'\n'
      report+="$(printf '%s\n' "$hits" | sed 's/^/      /')"$'\n'
    fi
  elif [ "$rc" -ne 1 ]; then
    echo "check-no-private-cloud: git grep failed with exit code $rc for pattern: $pat" >&2
    exit 2
  fi
done

for path in "${PRIVATE_PATHS[@]}"; do
  if hits=$(git ls-files -- "$path"); then
    if [ -n "$hits" ]; then
      violations=$((violations + 1))
      report+=$'\n'"  ✗ private-service path found: \"$path\""$'\n'
      report+="$(printf '%s\n' "$hits" | sed 's/^/      /')"$'\n'
    fi
  fi
done

if [ "$violations" -ne 0 ]; then
  echo "════════════════════════════════════════════════════════════════════"
  echo "  PRIVATE CLOUD SERVICE CODE DETECTED IN PUBLIC REPO"
  echo "════════════════════════════════════════════════════════════════════"
  echo "$report"
  echo "════════════════════════════════════════════════════════════════════"
  echo "  The hosted Vestige Cloud service (billing, namespace mapping,"
  echo "  per-user isolation) must live ONLY in the private repo, never here."
  echo "════════════════════════════════════════════════════════════════════"
  exit 1
fi

echo "check-no-private-cloud: OK — no private Vestige Cloud service code in public repo"
exit 0
