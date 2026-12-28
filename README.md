# asm-llm-31b

Standalone static x86-64 ELF binaries (`build/g4-run`, `g4_layer0`, `g4_layer_full`, `g4_forward`) for 60-layer 31B BF16 transformer inference with zero dynamic library dependencies (no libc, no BLAS, no Python; raw Linux syscalls via `open`/`fstat`/`mmap`/`read`/`write`/`clock_gettime`/`exit`).

## Verified Build & Numerical Receipts (`make test`)

| Kernel / Test | Result / Metric | Size (bytes) |
| --- | --- | --- |
| `build/g4-run` | Static ELF CLI runner (60-layer dispatch, `--max-tokens`, `--bench`, safetensors bounds/magic loader) | 28,936 |
| `g4_layer0` | Static ELF | 12,432 |
| `g4_layer_full` | Static ELF | 12,872 |
| `g4_forward` | Static ELF | 22,152 |
| `BF16_EXHAUSTIVE_65536` | PASS (`flushed=256`, `preserved=65280`, `min_norm=0x00800000`) | — |
| `X87_POW2_THETA_1E6` | PASS (`hd512_j0=1`, `hd512_j63=0.0333762467`, `max_rel=5.474e-08`) | — |
| `CLI_LOADER_CHECKS` | PASS (`19/19` CLI, `--max-tokens`, `--bench`, `ldd=not_a_dynamic_executable`, loader bounds/magic) | — |

## Quick Start

```bash
make test
```

## CLI Runner (`build/g4-run`)

```bash
# Single-step 60-layer pass (prints next_token_id=<id>; optional logits via --out)
./build/g4-run --weights /path/to/shards --tokens 2,100,500,1000 --out logits.f32

# Autoregressive decoding loop (feeds each argmax token back for N steps; optional uint32 LE stream via --out)
./build/g4-run --weights /path/to/shards --tokens 2,100 --max-tokens 8 --out pred.u32

# Timed benchmark pass (prints binary_bytes, mmap_bytes, elapsed_ms, tok_per_sec)
./build/g4-run --weights /path/to/shards --layers 1 --tokens 2,100,500,1000 --bench --quiet

# Raw uint32 LE tokens on stdin or explicit shard paths
./build/g4-run --shard1 s1.safetensors --shard2 s2.safetensors --layers 60 < tokens.u32
```
