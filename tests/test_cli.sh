#!/bin/sh
# CLI, sampling (--temp/--seed), --vocab (G4V1 bounds/UTF-8), --max-tokens, --bench,
# static-ELF (ldd), and safetensors loader checks for build/g4-run.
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

# 0. Verify truly static ELF via ldd ("not a dynamic executable")
ldd_out="$(ldd "$BIN" 2>&1 || true)"
case "$ldd_out" in
    *"not a dynamic executable"*) ;;
    *) printf 'FAIL ldd-static: unexpected output: %s\n' "$ldd_out" >&2; exit 1 ;;
esac

# 1. --help, --info, --version return 0
expect_rc 0 "help" "$BIN" --help
info_out="$("$BIN" --info)"
ver_out="$("$BIN" --version)"
if [ "$info_out" != "$ver_out" ]; then
    printf 'FAIL info != version\n' >&2
    exit 1
fi
case "$info_out" in
    *"elf_bytes :"*"detected  : avx2=1 fma=1 f16c=1 os_ymm=1"*"q4        : G4Q1"*"kv-cache  :"*"G4V1"*) ;;
    *) printf 'FAIL info content:\n%s\n' "$info_out" >&2; exit 1 ;;
esac

# 2. CLI validation (rc=64)
expect_rc 64 "no-args" "$BIN"
expect_rc 64 "unknown-flag" "$BIN" --bogus
expect_rc 64 "layers-0" "$BIN" --weights "$TMP" --layers 0 --tokens 2
expect_rc 64 "layers-61" "$BIN" --weights "$TMP" --layers 61 --tokens 2
expect_rc 64 "max-tokens-0" "$BIN" --weights "$TMP" --max-tokens 0 --tokens 2
expect_rc 64 "max-tokens-bad" "$BIN" --weights "$TMP" --max-tokens abc --tokens 2
expect_rc 64 "max-tokens-partial-layers" "$BIN" --weights "$TMP" --layers 1 --max-tokens 2 --tokens 2
expect_rc 64 "temp-neg" "$BIN" --weights "$TMP" --temp -0.5 --tokens 2
expect_rc 64 "temp-alpha" "$BIN" --weights "$TMP" --temp abc --tokens 2
expect_rc 64 "temp-dot-only" "$BIN" --weights "$TMP" --temp . --tokens 2
expect_rc 64 "topk-0" "$BIN" --weights "$TMP" --top-k 0 --tokens 2
expect_rc 64 "topk-65" "$BIN" --weights "$TMP" --top-k 65 --tokens 2
expect_rc 64 "topk-alpha" "$BIN" --weights "$TMP" --top-k abc --tokens 2
expect_rc 64 "threads-0" "$BIN" --weights "$TMP" --threads 0 --tokens 2
expect_rc 64 "threads-65" "$BIN" --weights "$TMP" --threads 65 --tokens 2
expect_rc 64 "threads-alpha" "$BIN" --weights "$TMP" --threads abc --tokens 2
expect_rc 64 "stop-id-oob" "$BIN" --weights "$TMP" --stop-id 262144 --tokens 2
expect_rc 64 "stop-id-alpha" "$BIN" --weights "$TMP" --stop-id abc --tokens 2
expect_rc 64 "seed-alpha" "$BIN" --weights "$TMP" --seed notnum --tokens 2

# 3. Token validation (rc=65)
expect_rc 65 "token-oob" "$BIN" --weights "$TMP" --layers 1 --tokens 262144
expect_rc 65 "token-trailing-comma" "$BIN" --weights "$TMP" --layers 1 --tokens 2,
expect_rc 65 "token-non-numeric" "$BIN" --weights "$TMP" --layers 1 --tokens abc

# 4. --max-tokens > 1 and --bench accepted by CLI parser and reach shard loader (rc=74)
expect_rc 74 "max-tokens-gt1-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --shard2 "$TMP/nope2.safetensors" --layers 60 --max-tokens 4 --tokens 2,100
expect_rc 74 "bench-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --bench --tokens 2,100
expect_rc 74 "max-tokens-and-bench-loader" "$BIN" --weights "$TMP" --layers 60 --max-tokens 3 --bench --tokens 2
expect_rc 74 "low-mem-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --low-mem --tokens 2,100
expect_rc 74 "topk-valid-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --top-k 16 --low-mem --tokens 2
expect_rc 74 "threads-valid-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --threads 4 --tokens 2
expect_rc 74 "threads-auto-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --threads auto --tokens 2
expect_rc 74 "no-kv-cache-loader" "$BIN" --shard1 "$TMP/nope1.safetensors" --layers 1 --no-kv-cache --tokens 2

# 5. Safetensors shard loader negative controls (rc=74)
expect_rc 74 "missing-shard" "$BIN" --shard1 "$TMP/nope.safetensors" --layers 1 --tokens 2
expect_rc 74 "dir-as-shard" "$BIN" --shard1 "$TMP" --layers 1 --tokens 2
printf 'short' > "$TMP/tiny.safetensors"
expect_rc 74 "tiny-file" "$BIN" --shard1 "$TMP/tiny.safetensors" --layers 1 --tokens 2
printf '\010\000\000\000\000\000\000\000NOTJSON!' > "$TMP/badhdr.safetensors"
expect_rc 74 "bad-header" "$BIN" --shard1 "$TMP/badhdr.safetensors" --layers 1 --tokens 2
cp "$TMP/badhdr.safetensors" "$TMP/model-00001-of-00002.safetensors"
cp "$TMP/badhdr.safetensors" "$TMP/model-00002-of-00002.safetensors"
expect_rc 74 "weights-dir-truncated" "$BIN" --weights "$TMP" --layers 1 --tokens 2

# 6. Build synthetic logits + valid/malformed G4V1 vocab fixtures for real execution tests
python3 - "$TMP" <<'PY'
import json, os, struct, sys

d = sys.argv[1]

# 64 float32 logits: clear argmax at 7 (5.0), close competitors at 3 (4.8), 11 (4.6), 19 (4.5)
logits = [0.0] * 64
logits[7] = 5.0
logits[3] = 4.8
logits[11] = 4.6
logits[19] = 4.5
with open(os.path.join(d, "logits.f32"), "wb") as f:
    f.write(struct.pack("<64f", *logits))

# Tiny tokenizer.json with BPE merges for tools/build_vocab.py encode/decode tests
tok = {
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
    "model": {
        "type": "BPE",
        "byte_fallback": True,
        "unk_token": "<unk>",
        "vocab": {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "a": 4,
            "l": 5,
            "p": 6,
            "\u2581\u062d\u062f\u064a\u062f": 7,
            "h": 8,
            "\u2581": 9,
            "al": 10,
            "\u2581beta": 11,
            "ph": 12,
            "alp": 13,
            "alph": 14,
            "alpha": 15,
            "\u2581alpha": 16,
            "\u062d": 17,
            "\u062f": 18,
            "<0x21>": 19,
            "\u064a": 20,
            "\u062d\u062f": 21,
            "\u062d\u062f\u064a": 22,
            "\u062d\u062f\u064a\u062f": 23,
        },
        "merges": [
            ["a", "l"],
            ["al", "p"],
            ["alp", "h"],
            ["alph", "a"],
            ["\u2581", "alpha"],
            ["\u062d", "\u062f"],
            ["\u062d\u062f", "\u064a"],
            ["\u062d\u062f\u064a", "\u062f"],
            ["\u2581", "\u062d\u062f\u064a\u062f"],
        ]
    },
    "added_tokens": [
        {"id": 2, "content": "<bos>", "special": True}
    ]
}
with open(os.path.join(d, "tok.json"), "w", encoding="utf-8") as f:
    json.dump(tok, f)
with open(os.path.join(d, "bad_tok.json"), "w", encoding="utf-8") as f:
    f.write("{not valid json")

# Malformed / truncated G4V1 vocab fixtures
with open(os.path.join(d, "v_short.g4v"), "wb") as f:
    f.write(b"G4V1\x01\x00\x00\x00")
with open(os.path.join(d, "v_badmagic.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"BAD!", 1, 1, 1) + struct.pack("<II", 0, 1) + b"a")
with open(os.path.join(d, "v_badver.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 2, 1, 1) + struct.pack("<II", 0, 1) + b"a")
with open(os.path.join(d, "v_zero.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 1, 0, 0))
with open(os.path.join(d, "v_trunc_idx.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 1, 4, 4) + b"\x00" * 8)
with open(os.path.join(d, "v_trunc_pool.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 1, 1, 10) + struct.pack("<II", 0, 5) + b"hi")
with open(os.path.join(d, "v_oob_off.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 1, 1, 4) + struct.pack("<II", 5, 1) + b"abcd")
with open(os.path.join(d, "v_oob_len.g4v"), "wb") as f:
    f.write(struct.pack("<4sIII", b"G4V1", 1, 1, 4) + struct.pack("<II", 2, 3) + b"abcd")
PY

# 7. --temp 0 determinism (always argmax = 7)
t0_a="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --max-tokens 6)"
t0_b="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0.0 --max-tokens 6)"
want_t0="$(printf 'next_token_id=7\nnext_token_id=7\nnext_token_id=7\nnext_token_id=7\nnext_token_id=7\nnext_token_id=7')"
if [ "$t0_a" != "$want_t0" ] || [ "$t0_a" != "$t0_b" ]; then
    printf 'FAIL temp0 determinism:\n%s\n' "$t0_a" >&2
    exit 1
fi

# 8. --temp 1.0 --seed 42 reproducibility & divergence from seed 99 and greedy
s42_a="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --seed 42 --max-tokens 16)"
s42_b="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --seed 42 --max-tokens 16)"
s99="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --seed 99 --max-tokens 16)"
t0_16="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --max-tokens 16)"
if [ "$s42_a" != "$s42_b" ]; then
    printf 'FAIL temp1 seed42 not reproducible\n' >&2
    exit 1
fi
if [ "$s42_a" = "$s99" ]; then
    printf 'FAIL temp1 seed42 == seed99\n' >&2
    exit 1
fi
if [ "$s42_a" = "$t0_16" ]; then
    printf 'FAIL temp1 seed42 collapsed to greedy argmax\n' >&2
    exit 1
fi

# 8b. --top-k 1 forces greedy argmax even at --temp 1.0; --top-k 2 restricts pool to {7, 3}
tk1="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --seed 42 --top-k 1 --max-tokens 16)"
if [ "$tk1" != "$t0_16" ]; then
    printf 'FAIL top-k 1 did not match greedy argmax\n' >&2
    exit 1
fi
tk2="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --seed 42 --top-k 2 --max-tokens 24)"
python3 - "$tk2" <<'PY'
import sys
ids = [int(line.split("=")[1]) for line in sys.argv[1].strip().splitlines()]
assert len(ids) == 24, f"expected 24 samples, got {len(ids)}"
bad = set(ids) - {7, 3}
assert not bad, f"top-k 2 sampled out-of-pool ids: {bad}"
assert set(ids) == {7, 3}, f"top-k 2 did not sample both top-2 candidates: {set(ids)}"
PY

# 9. --temp 1.0 without --seed exercises sys_getrandom
rand_out="$("$BIN" --logits-in "$TMP/logits.f32" --temp 1.0 --max-tokens 1)"
case "$rand_out" in
    next_token_id=*) ;;
    *) printf 'FAIL getrandom sampling output: %s\n' "$rand_out" >&2; exit 1 ;;
esac

# 10. --vocab positive test via tools/build_vocab.py (decodes Arabic UTF-8 token id 7 -> " حديد")
python3 tools/build_vocab.py "$TMP/tok.json" "$TMP/tok.g4v" >/dev/null
"$BIN" --logits-in "$TMP/logits.f32" --temp 0 --vocab "$TMP/tok.g4v" --max-tokens 2 > "$TMP/decoded.txt"
python3 - "$TMP/decoded.txt" <<'PY'
import sys
got = open(sys.argv[1], "rb").read()
want = " \u062d\u062f\u064a\u062f \u062d\u062f\u064a\u062f".encode("utf-8")
assert got == want, f"decoded mismatch: {got!r} != {want!r}"
PY

# 11. --vocab negative controls (all must fail fast with rc=74)
expect_rc 74 "vocab-missing" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/missing.g4v"
expect_rc 74 "vocab-dir" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP"
expect_rc 74 "vocab-short" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_short.g4v"
expect_rc 74 "vocab-badmagic" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_badmagic.g4v"
expect_rc 74 "vocab-badver" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_badver.g4v"
expect_rc 74 "vocab-zero" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_zero.g4v"
expect_rc 74 "vocab-trunc-idx" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_trunc_idx.g4v"
expect_rc 74 "vocab-trunc-pool" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_trunc_pool.g4v"
expect_rc 74 "vocab-oob-off" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_oob_off.g4v"
expect_rc 74 "vocab-oob-len" "$BIN" --logits-in "$TMP/logits.f32" --vocab "$TMP/v_oob_len.g4v"

# 12. tools/build_vocab.py --encode / --decode round-trip + pipe into build/g4-run (English & Arabic UTF-8)
python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos " alpha" > "$TMP/en.u32"
python3 - "$TMP/en.u32" <<'PY'
import struct, sys
raw = open(sys.argv[1], "rb").read()
assert struct.unpack("<2I", raw) == (2, 16), f"unexpected EN ids: {raw!r}"
PY
en_dec="$(python3 tools/build_vocab.py --encode "$TMP/tok.json" " alpha" | python3 tools/build_vocab.py --decode "$TMP/tok.g4v")"
if [ "$en_dec" != " alpha" ]; then
    printf 'FAIL encode/decode EN: [%s]\n' "$en_dec" >&2
    exit 1
fi

printf ' \330\255\330\257\331\212\330\257' | python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos - > "$TMP/ar.u32"
python3 - "$TMP/ar.u32" <<'PY'
import struct, sys
raw = open(sys.argv[1], "rb").read()
assert struct.unpack("<2I", raw) == (2, 7), f"unexpected AR ids: {raw!r}"
PY
printf ' \330\255\330\257\331\212\330\257' | python3 tools/build_vocab.py --encode "$TMP/tok.json" - | python3 tools/build_vocab.py --decode "$TMP/tok.g4v" > "$TMP/ar_dec.txt"
python3 - "$TMP/ar_dec.txt" <<'PY'
import sys
got = open(sys.argv[1], "rb").read()
want = " \u062d\u062f\u064a\u062f".encode("utf-8")
assert got == want, f"AR roundtrip mismatch: {got!r} != {want!r}"
PY

# Pipe uint32 LE directly into build/g4-run:
#  (a) stdin-token consumption check (reaches shard loader rc=74, NOT bad_tokens rc=65)
rc=0
python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos " alpha" \
    | "$BIN" --shard1 "$TMP/nope.safetensors" --layers 1 >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 74 ] || { printf 'FAIL pipe-stdin-en: expected rc=74 got=%d\n' "$rc" >&2; exit 1; }
rc=0
printf ' \330\255\330\257\331\212\330\257' | python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos - \
    | "$BIN" --shard1 "$TMP/nope.safetensors" --layers 1 >/dev/null 2>&1 || rc=$?
[ "$rc" -eq 74 ] || { printf 'FAIL pipe-stdin-ar: expected rc=74 got=%d\n' "$rc" >&2; exit 1; }
#  (b) --logits-in + --vocab end-to-end UTF-8 output check for both English and Arabic pipes
python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos " alpha" \
    | "$BIN" --logits-in "$TMP/logits.f32" --temp 0 --vocab "$TMP/tok.g4v" --max-tokens 2 > "$TMP/pipe_en.txt"
printf ' \330\255\330\257\331\212\330\257' | python3 tools/build_vocab.py --encode "$TMP/tok.json" --bos - \
    | "$BIN" --logits-in "$TMP/logits.f32" --temp 0 --vocab "$TMP/tok.g4v" --max-tokens 2 > "$TMP/pipe_ar.txt"
cmp "$TMP/pipe_en.txt" "$TMP/decoded.txt"
cmp "$TMP/pipe_ar.txt" "$TMP/decoded.txt"

# 13. Negative controls for build_vocab.py --encode and --decode
expect_rc 1 "encode-missing-tok" python3 tools/build_vocab.py --encode "$TMP/nope.json" "alpha"
expect_rc 1 "encode-bad-json" python3 tools/build_vocab.py --encode "$TMP/bad_tok.json" "alpha"
expect_rc 1 "encode-empty-arg" python3 tools/build_vocab.py --encode "$TMP/tok.json" ""
expect_rc 1 "encode-empty-stdin" sh -c 'printf "" | python3 tools/build_vocab.py --encode "$1" -' _ "$TMP/tok.json"
expect_rc 1 "decode-truncated-g4v" python3 tools/build_vocab.py --decode "$TMP/v_short.g4v" --ids 0
expect_rc 1 "decode-oob-id" python3 tools/build_vocab.py --decode "$TMP/tok.g4v" --ids 999

# 14. Verify --bench prints binary_bytes, mmap_bytes, peak_rss_kb, cold_start_us, threads, elapsed_ms, tok_per_sec
bench_out="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --max-tokens 2 --threads 4 --bench)"
case "$bench_out" in
    *"BENCH binary_bytes="*" mmap_bytes="*" peak_rss_kb="*" cold_start_us="*" threads=4 elapsed_ms="*" tok_per_sec="*) ;;
    *) printf 'FAIL bench output missing fields:\n%s\n' "$bench_out" >&2; exit 1 ;;
esac
rss_kb="$(printf '%s\n' "$bench_out" | sed -n 's/.*peak_rss_kb=\([0-9][0-9]*\).*/\1/p')"
cold_us="$(printf '%s\n' "$bench_out" | sed -n 's/.*cold_start_us=\([0-9][0-9]*\).*/\1/p')"
if [ -z "$rss_kb" ] || [ "$rss_kb" -le 0 ] || [ -z "$cold_us" ]; then
    printf 'FAIL bench metrics invalid: rss=[%s] cold=[%s]\n' "$rss_kb" "$cold_us" >&2
    exit 1
fi

# 15. Verify --threads auto detects online CPUs in 1..64
auto_out="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --threads auto --bench)"
auto_t="$(printf '%s\n' "$auto_out" | sed -n 's/.*threads=\([0-9][0-9]*\).*/\1/p')"
if [ -z "$auto_t" ] || [ "$auto_t" -lt 1 ] || [ "$auto_t" -gt 64 ]; then
    printf 'FAIL threads=auto invalid: [%s]\n' "$auto_t" >&2
    exit 1
fi

# 16. Verify --stop-id terminates generation immediately on matching token
stop_out="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --max-tokens 8 --stop-id 7)"
if [ -n "$stop_out" ]; then
    printf 'FAIL stop-id=7 should emit empty output, got: [%s]\n' "$stop_out" >&2
    exit 1
fi
nostop_out="$("$BIN" --logits-in "$TMP/logits.f32" --temp 0 --max-tokens 2 --stop-id 106)"
want_2="$(printf 'next_token_id=7\nnext_token_id=7')"
if [ "$nostop_out" != "$want_2" ]; then
    printf 'FAIL stop-id=106 altered non-matching output: [%s]\n' "$nostop_out" >&2
    exit 1
fi

# 17. Q4 (G4Q1) source selection and loader checks
expect_rc 64 "q4-conflict-weights" "$BIN" --q4 "$TMP/x.g4q" --weights "$TMP" --tokens 2
expect_rc 64 "q4-conflict-shard2" "$BIN" --q4 "$TMP/x.g4q" --shard2 "$TMP/y.safetensors" --tokens 2
expect_rc 74 "q4-missing" "$BIN" --q4 "$TMP/nope.g4q" --layers 1 --tokens 2
printf 'G4Q1' > "$TMP/bad.g4q"
expect_rc 74 "q4-truncated" "$BIN" --q4 "$TMP/bad.g4q" --layers 1 --tokens 2
expect_rc 74 "q4-dir" "$BIN" --q4 "$TMP" --layers 1 --tokens 2
expect_rc 64 "keep-mb-alpha" "$BIN" --q4 "$TMP/x.g4q" --keep-mb abc --tokens 2
expect_rc 64 "keep-mb-too-big" "$BIN" --q4 "$TMP/x.g4q" --keep-mb 65537 --tokens 2
expect_rc 64 "keep-mb-missing" "$BIN" --q4 "$TMP/x.g4q" --tokens 2 --keep-mb

# 18. Pure-assembly tokenizer (--prompt / --chat / --no-think / --system / --encode-only / --repl) CLI gates
expect_rc 64 "prompt-no-vocab" "$BIN" --q4 "$TMP/x.g4q" --prompt "hello"
expect_rc 64 "prompt-conflict-tokens" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --prompt "hello" --tokens 2
expect_rc 64 "encode-only-no-prompt" "$BIN" --vocab "$TMP/tok.g4v" --encode-only
expect_rc 64 "encode-only-no-vocab" "$BIN" --prompt "hello" --encode-only
expect_rc 64 "system-no-chat" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --prompt "hi" --system "sys"
expect_rc 64 "nothink-no-chat" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --prompt "hi" --no-think
expect_rc 64 "repl-no-vocab" "$BIN" --q4 "$TMP/x.g4q" --repl
expect_rc 64 "repl-with-prompt" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --repl --prompt "hi"
expect_rc 64 "repl-with-nokv" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --repl --no-kv-cache
expect_rc 64 "repl-partial-layers" "$BIN" --q4 "$TMP/x.g4q" --vocab "$TMP/tok.g4v" --repl --layers 1
expect_rc 65 "prompt-empty" "$BIN" --vocab "$TMP/tok.g4v" --prompt "" --encode-only
enc_out="$("$BIN" --vocab "$TMP/tok.g4v" --prompt " alpha" --encode-only)"
if [ "$enc_out" != "encoded_tokens=2 ids=2,16" ]; then
    printf 'FAIL asm encode-only small vocab: got=[%s]\n' "$enc_out" >&2
    exit 1
fi

printf 'CLI_LOADER_CHECKS=PASS cases=93 q4=PASS kvcache=PASS asm_tok=PASS repl_cli=PASS temp0=deterministic temp1_seed42=reproducible topk=PASS lowmem=PASS threads=PASS threads_auto=%s stopid=PASS vocab_utf8=PASS encode_pipe=PASS info_cpuid=PASS cold_start_us=%s bench_rss_kb=%s ldd=not_a_dynamic_executable\n' "$auto_t" "$cold_us" "$rss_kb"
