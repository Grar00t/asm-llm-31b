# asm-llm-31b

Bare-metal x86-64 assembly inference kernels for a 60-layer, 31B-parameter BF16 transformer.

- **Zero runtime dependencies**: compiled with `-nostdlib -static -no-pie`. No `libc`, no `libm`, no BLAS, no OpenMP, no Python, no framework.
- **Direct `mmap` execution**: maps raw `.safetensors` shards directly via Linux syscalls (`open`, `fstat`, `mmap`, `read`, `write`, `exit`) and widens BF16 rows on the fly into FP32 registers.
- **Instruction set**: x86-64 AVX2/FMA for BF16 widening, dot products, RMSNorm, RoPE application, and residual adds; x87 for `exp`, `pow2`, `fsincos`, and GEGLU `tanh`.

## Binaries

| Target | Static ELF Size | Dynamic Deps | Scope |
| --- | ---: | --- | --- |
| `g4_layer0/g4_layer0` | 12,432 bytes | none | Embeddings + sliding-attention layer 0 (`32q/16kv`, `hd=256`, RoPE `theta=1e4`) |
| `g4_layer_full/g4_layer_full` | 12,872 bytes | none | Standalone full-attention layer 5 or 59 (`32q/4kv`, `hd=512`, `k=v`, proportional RoPE `theta=1e6`) |
| `g4_forward/g4_forward` | 22,152 bytes | none | Complete 60-layer forward pass + final RMSNorm + tied LM head + softcap `30 * tanh(x/30)` + argmax |

## Build & Self-Tests

```sh
make
make test
```

`make test` builds all three static ELF binaries and verifies:
1. `tests/test_bf16_flush`: exhaustive test over all `65,536` BF16 bit patterns confirming all `256` `exp == 0` patterns (`+0.0`, `-0.0`, and subnormals) flush to `+0.0` (`0x00000000`) and all `65,280` `exp != 0` patterns widen bit-exact (`u16 << 16`).
2. `tests/test_x87_pow2`: precision check of the x87 `freq_table` (`theta = 1e6`, `head_dim = 512`, `j = 0..63`), max relative error `5.474e-08`.
3. `readelf -d`: asserts zero `NEEDED` shared library entries on all three ELF binaries.

## Usage

Requires the two BF16 `.safetensors` shards matching the 60-layer 31B layout (`hidden=5376`, `ff=21504`, `vocab=262144`, `50` sliding + `10` full attention layers).

### Layer 0 (token IDs -> hidden state)
```sh
./g4_layer0/g4_layer0 /path/to/model-00001-of-00002.safetensors < tokens.u32 > hidden_l0.f32
```

### Standalone Full-Attention Layer 5 or 59 (hidden state -> hidden state)
```sh
./g4_layer_full/g4_layer_full /path/to/model-00002-of-00002.safetensors 5 < hidden_in.f32 > hidden_out.f32
./g4_layer_full/g4_layer_full /path/to/model-00002-of-00002.safetensors 59 < hidden_in.f32 > hidden_out.f32
```

### Full 60-Layer Forward Pass (token IDs -> logits + next token ID)
```sh
./g4_forward/g4_forward /path/to/model-00001-of-00002.safetensors /path/to/model-00002-of-00002.safetensors 60 < tokens.u32 > logits.f32
```

## Numerical Verification

All measurements against float64 reference math on Linux x86-64 (AVX2/FMA):

- **BF16 widening (`bf16_to_f32`)**: `65,536 / 65,536` exact (`flushed=256`, `preserved=65280`).
- **x87 frequency table (`theta=1e6, hd=512, j=0..63`)**: `max_rel = 5.474e-08`.
- **Layer 0 (`g4_layer0`, 4 tokens)**: `cos = 1.000000000000`, `rmse = 1.242e-07`, `max_abs = 3.185e-06`.
- **Layer 5 unit test (`g4_layer_full`, 4 tokens)**: `cos = 1.000000000000`, `rmse/rms = 9.082e-08`, `max_abs = 7.629e-06` (`2 ULP` at `+72.00613`).
- **Full 60 layers (`g4_forward`, 7 tokens)**: logits relative error `8.96e-07`, identical top-5 token IDs and logits to 4 decimal places.

## Implementation Notes

- **Pre-FMA BF16 flush**: `bf16_to_f32` masks `exp == 0` (`vpand` with `0x7F800000`, `vpcmpeqd` with `0`, `vpandn`) before FMA accumulation so subnormals and `-0.0` never leak into vector arithmetic regardless of MXCSR DAZ/FTZ state.
- **Proportional RoPE**: for full-attention layers (`head_dim = 512`, `partial_rotary_factor = 0.25`), frequencies are `1e6^(-2j / 512)` for `j = 0..63` (denominator is `512`, not `128`), rotating indices `0..63` against `256..319` (`+1024` bytes) while leaving `64..255` and `320..511` unrotated.
- **`attention_k_eq_v`**: `v` cannot alias post-norm/post-RoPE `k`. `v` is copied from raw `k_proj` output into a separate buffer and receives weightless RMSNorm with no RoPE, while `k` receives `k_norm` + RoPE.
- **Limits**: up to `32` tokens per forward pass, single prompt pass, no KV cache, causal attention only.

## License

MIT — see [LICENSE](LICENSE).
