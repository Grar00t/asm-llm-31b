#!/bin/sh
# Fail-fast CLI and loader bounds/magic verification for build/g4-run (no 62 GB shards needed).
set -eu

BIN="${1:-./build/g4-run}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

expect_rc() {
    want="$1"
    label="$2"
    shift 2
    rc=0
    "$@" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -ne "$want" ]; then
        printf 'FAIL %s: expected rc=%d got=%d\n' "$label" "$want" "$rc" >&2
        exit 1
    fi
}

# 1. --help returns 0
expect_rc 0 "help" "$BIN" --help

# 2. CLI validation (rc=64)
expect_rc 64 "no-args" "$BIN"
expect_rc 64 "unknown-flag" "$BIN" --bogus
expect_rc 64 "layers-0" "$BIN" --weights "$TMP" --layers 0 --tokens 2
expect_rc 64 "layers-61" "$BIN" --weights "$TMP" --layers 61 --tokens 2

# 3. Token validation (rc=65)
expect_rc 65 "token-oob" "$BIN" --weights "$TMP" --layers 1 --tokens 262144
expect_rc 65 "token-trailing-comma" "$BIN" --weights "$TMP" --layers 1 --tokens 2,
expect_rc 65 "token-non-numeric" "$BIN" --weights "$TMP" --layers 1 --tokens abc

# 4. Missing shard file (rc=74)
expect_rc 74 "missing-shard" "$BIN" --shard1 "$TMP/nope.safetensors" --layers 1 --tokens 2

# 5. Directory instead of regular file (rc=74)
expect_rc 74 "dir-as-shard" "$BIN" --shard1 "$TMP" --layers 1 --tokens 2

# 6. Truncated file (< 16 bytes) (rc=74)
printf 'short' > "$TMP/tiny.safetensors"
expect_rc 74 "tiny-file" "$BIN" --shard1 "$TMP/tiny.safetensors" --layers 1 --tokens 2

# 7. Bad magic / wrong header_len on >= 16 byte file (rc=74)
printf '\010\000\000\000\000\000\000\000NOTJSON!' > "$TMP/badhdr.safetensors"
expect_rc 74 "bad-header" "$BIN" --shard1 "$TMP/badhdr.safetensors" --layers 1 --tokens 2

# 8. Truncated weights directory with valid-looking tiny shard (rc=74)
cp "$TMP/badhdr.safetensors" "$TMP/model-00001-of-00002.safetensors"
cp "$TMP/badhdr.safetensors" "$TMP/model-00002-of-00002.safetensors"
expect_rc 74 "weights-dir-truncated" "$BIN" --weights "$TMP" --layers 1 --tokens 2

printf 'CLI_LOADER_CHECKS=PASS cases=12\n'
