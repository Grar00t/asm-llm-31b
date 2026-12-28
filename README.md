# asm-llm-31b

Standalone static x86-64 ELF binaries (`build/g4-run`, `g4_layer0`, `g4_layer_full`, `g4_forward`) for 60-layer 31B BF16 transformer inference with zero dynamic library dependencies (no libc, no BLAS, no Python runtime in the inference binary; raw Linux syscalls via `open`/`fstat`/`mmap`/`read`/`write`/`clock_gettime`/`getrandom`/`exit`).

## Verified Build & Numerical Receipts (`make test`)

| Kernel / Test | Result / Metric | Size (bytes) |
| --- | --- | --- |
| `build/g4-run` | Static ELF CLI runner (60-layer dispatch, `--max-tokens`, `--temp`/`--seed` xorshift64*, `--vocab` G4V1 UTF-8 decoder, `--bench`) | 30,144 |
| `g4_layer0` | Static ELF | 12,432 |
| `g4_layer_full` | Static ELF | 12,872 |
| `g4_forward` | Static ELF | 22,152 |
| `BF16_EXHAUSTIVE_65536` | PASS (`flushed=256`, `preserved=65280`, `min_norm=0x00800000`) | — |
| `X87_POW2_THETA_1E6` | PASS (`hd512_j0=1`, `hd512_j63=0.0333762467`, `max_rel=5.474e-08`) | — |
| `CLI_LOADER_CHECKS` | PASS (`48/48` cases, `temp0=deterministic`, `temp1_seed42=reproducible`, `vocab_utf8=PASS`, `encode_pipe=PASS`, `ldd=not_a_dynamic_executable`) | — |

## Quick Start

```bash
make test
```

## End-to-End Text-In -> Text-Out Pipeline

```bash
# 1. Build the flat G4V1 binary vocab table once from tokenizer.json
python3 tools/build_vocab.py /path/to/tokenizer.json vocab.g4v

# 2. Full text-in -> text-out pipe (greedy or temperature-sampled UTF-8 stream)
python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos "The capital of Saudi Arabia is" \
  | ./build/g4-run --weights /path/to/shards --vocab vocab.g4v --max-tokens 8 --temp 0

# Reproducible sampling (top-64 softmax + xorshift64*; omit --seed for sys_getrandom)
python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos "The capital of Saudi Arabia is" \
  | ./build/g4-run --weights /path/to/shards --vocab vocab.g4v --max-tokens 8 --temp 0.8 --seed 42

# Timed benchmark pass (binary_bytes, mmap_bytes, elapsed_ms, tok_per_sec)
./build/g4-run --weights /path/to/shards --layers 1 --tokens 2,100,500,1000 --bench --quiet
```
