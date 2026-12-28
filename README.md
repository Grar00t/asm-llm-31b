# asm-llm-31b

Standalone static x86-64 ELF binaries for 60-layer 31B transformer layer kernels (`g4_layer0`, `g4_layer_full`, `g4_forward`) with zero dynamic library dependencies.

## Verified Build & Numerical Receipts (`make test`)

| Kernel / Test | Result / Metric | Size (bytes) |
| --- | --- | --- |
| `g4_layer0` | Static ELF | 12,432 |
| `g4_layer_full` | Static ELF | 12,872 |
| `g4_forward` | Static ELF | 22,152 |
| `BF16_EXHAUSTIVE_65536` | PASS (`flushed=256`, `preserved=65280`, `min_norm=0x00800000`) | — |
| `X87_POW2_THETA_1E6` | PASS (`hd512_j0=1`, `hd512_j63=0.0333762467`, `max_rel=5.474e-08`) | — |

## Quick Start

```bash
make test
```
