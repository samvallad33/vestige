#!/usr/bin/env bash
# hardcode_scan_selftest.sh: prove scripts/hardcode_scan.sh actually rejects a
# hand-typed open-class list (bad fixture -> nonzero), accepts closed-class
# grammar (good fixture -> zero), rejects Check 6 observatory template/sci-fi
# violations while accepting clean observatory components, and checks the tree.
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
SCAN="$ROOT_DIR/scripts/hardcode_scan.sh"
fail=0

if HARDCODE_SCAN_ROOT="$ROOT_DIR/scripts/hardcode_scan_fixtures/bad" bash "$SCAN" >/dev/null 2>&1; then
  echo "selftest FAIL: scan accepted the fake open-class list fixture"; fail=1
else
  echo "selftest ok: bad fixture rejected (nonzero exit)"
fi

if HARDCODE_SCAN_ROOT="$ROOT_DIR/scripts/hardcode_scan_fixtures/good" bash "$SCAN" >/dev/null 2>&1; then
  echo "selftest ok: closed-class fixture accepted"
else
  echo "selftest FAIL: scan rejected the closed-class fixture"; fail=1
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

obs_good_dir="$tmpdir/good/apps/dashboard/src/lib/observatory"
mkdir -p "$obs_good_dir"
cat > "$obs_good_dir/CleanInspector.svelte" <<'EOF'
<script lang="ts">
  const body = JSON.stringify({ reason: 'superseded' });
  const verifyCmd = 'vestige verify-proof --repo . --commit HEAD';
</script>
<section class="panel" data-payload={body}>
  <code>{verifyCmd}</code>
</section>
<style>
  .panel { border-radius: 0; }
</style>
EOF

if HARDCODE_SCAN_ROOT="$tmpdir/good" bash "$SCAN" >/dev/null 2>&1; then
  echo "selftest ok: clean observatory .svelte fixture accepted"
else
  echo "selftest FAIL: scan rejected clean observatory .svelte fixture"; fail=1
fi

obs_bad_json="$tmpdir/bad_json/apps/dashboard/src/lib/observatory"
mkdir -p "$obs_bad_json"
cat > "$obs_bad_json/RawDump.svelte" <<'EOF'
<script lang="ts">
  let { node } = $props();
</script>
<pre>{JSON.stringify(node, null, 2)}</pre>
EOF

if HARDCODE_SCAN_ROOT="$tmpdir/bad_json" bash "$SCAN" >/dev/null 2>&1; then
  echo "selftest FAIL: scan accepted raw JSON.stringify( in observatory .svelte template"; fail=1
else
  echo "selftest ok: raw JSON.stringify( in observatory .svelte template rejected"
fi

obs_bad_scifi="$tmpdir/bad_scifi/apps/dashboard/src/lib/observatory"
mkdir -p "$obs_bad_scifi"
for token in \
  "ASTROLABE" \
  "KEMAR ON" \
  "DROP 0" \
  "vestige-verify-proof --digest" \
  "vestige-verify-proof --store" \
  "ROUTE PALACE" \
  "PROBE STRATA LATTICE"
do
  cat > "$obs_bad_scifi/Hallucinated.svelte" <<EOF
<div class="hud">$token</div>
EOF
  if HARDCODE_SCAN_ROOT="$tmpdir/bad_scifi" bash "$SCAN" >/dev/null 2>&1; then
    echo "selftest FAIL: scan accepted banned observatory token: $token"; fail=1
  else
    echo "selftest ok: banned observatory token rejected ($token)"
  fi
done

if [[ "${HARDCODE_SCAN_SELFTEST_SKIP_REAL_TREE:-0}" != "1" ]]; then
  if bash "$SCAN"; then
    echo "selftest ok: real tree clean"
  else
    echo "selftest FAIL: real tree has findings"; fail=1
  fi
fi

exit $fail
