# Safetensors Byte-Layout Autopsy: 62.5 GB BF16 31B Transformer (`Gemma 4 31B` Layout)

Everything below was measured directly from the two raw `.safetensors` shards (`49,784,788,364` B + `12,761,549,884` B = `62,546,338,248` B) and verified bit-exact or to FP32 epsilon against a `float64` reference and live 60-layer execution in `build/g4-run`.

## Five Traps Hidden in the Safetensors Bytes

### 1. 2-Byte `layer_scalar` Alignment Drift (`790 / 832` LM Tensors Off-32-Byte)
- Shard 1 starts tensor data at `data_base = 8 + 136896 = 136904` (`mod 32 == 8`).
- Shard 2 starts tensor data at `data_base = 8 + 23584 = 23592` (`mod 32 == 8`).
- Every decoder layer contains a single 2-byte scalar tensor (`layer_scalar`, `BF16`, `shape=[1]`). That `+2` byte offset shifts every subsequent tensor in the shard off 32-byte AVX2 boundaries (`mod 32` lands on `22, 24, 26, 28`).
- Consequence: in-place `mmap` execution **cannot** use aligned `vmovaps` loads; unaligned `vpmovzxwd` + `vmovups` is mandatory.

### 2. `attention_k_eq_v = true` Does **Not** Mean `V == K`
- The 60 layers alternate 5:1: `50` sliding layers (`head_dim=256`, `32` Q / `16` KV heads, `2:1` GQA) and `10` full-attention layers (`L5, L11, L17, L23, L29, L35, L41, L47, L53, L59`, `head_dim=512`, `32` Q / `4` KV heads, `8:1` GQA).
- Full-attention layers omit `v_proj` (`0` in `layer_table`).
- Trap: reusing post-`k_norm`, post-RoPE `K` as `V` corrupts attention. `V` must branch from the **raw** `k_proj` output into a separate buffer and take a **weightless** RMSNorm with **no RoPE**, while `K` receives weighted `k_norm` + RoPE.

### 3. Proportional RoPE Silent Trap (`512` vs `128`, `(0..63, 256..319)`)
- Sliding layers rotate all `128` pairs at `theta = 10000.0` (`inv_freq[j] = 1e4^(-2j / 256)`).
- Full-attention layers use `rope_type = "proportional"`, `rope_theta = 1000000.0`, `partial_rotary_factor = 0.25` (`64` rotated pairs out of `256`).
- **Two silent bugs people hit:**
  1. The frequency denominator is **`head_dim = 512`**, **not** `rot_dim = 128`: `inv_freq[j] = 1e6^(-2j / 512)` for `j = 0..63`, and `0` (`cos=1, sin=0`) for `j = 64..255`. Using `128` shifts `j=63` from `0.033376` to `1.2e-6` with zero runtime error.
  2. `rotate_half` splits across the full `512` width: indices `0..63` pair with **`256..319`** (`+1024` bytes), leaving `64..255` and `320..511` untouched — **not** `(0..63, 64..127)`.

### 4. `geglu` FP32 Rounding Boundary & `L59` Residual Drop
- To match reference rounding, `geglu` computes `gelu_tanh(g)` in x87 80-bit/double precision and rounds to FP32 (`fstp dword`) **before** multiplying by `u` (`vmulss`).
- Across the final layer, `layer_scalar` drops ~20× (`0.7539` at `L58` -> `0.0364` at `L59`).

### 5. Split-Shard Layers (Bit-60 Tagging) & Full 1,188-Tensor Census
- Because `.safetensors` shards split lexicographically, boundary layers (`L4, L10, L16, L22, L28, L34, L40, L46, L52, L58`) straddle Shard 1 and Shard 2. `g4_table.s` encodes Shard 2 offsets in bit 60 (`1 << 60`, decoded via `shr rcx, 60`).
- Full read-only bit-level sweep across all **1,188 tensors** (`832` language + `356` vision):
  - `pos0 = 0`, `neg0 = 0`, `subnormals = 0`, `inf = 0`, `nan = 0`.
- Even with clean weights, `bf16_to_f32` still flushes `exp == 0` (`-0.0` and subnormals) to `+0.0` pre-FMA, exhaustively verified across all `65,536` BF16 bit patterns (`flushed=256`, `preserved=65280`).

## Live 60-Layer End-to-End Arabic Execution Receipt (NVMe, 16 GB RAM Host)

Command:
```bash
python3 tools/build_vocab.py --encode tokenizer.json --bos "عاصمة السعودية هي" \
  | ./build/g4-run --weights /path/to/shards --layers 60 --threads auto \
      --low-mem --vocab vocab.g4v --max-tokens 4 --stop-id 106 --bench --quiet
```

Observed live output across all 60 layers (`4` autoregressive tokens before `--stop-id` was added):
- Decoded UTF-8 tokens: `" الرياض"`, `"."`, `"<turn|>"`, `"\n"` (`عاصمة السعودية هي الرياض.`)
- `mmap_bytes   = 62,546,338,248` (`62.5 GB` mapped directly from NVMe)
- `peak_rss_kb  = 3,800,704` (`3.62 GB` physical RAM peak under `--low-mem` `MADV_DONTNEED`)
- `threads      = 12` (raw `sys_clone` + `sys_futex`, zero `libpthread`)
- `elapsed_ms   = 299,170` (`~74.8 s/token`, `~836 MB/s` sustained streaming + AVX2/FMA compute)

## Zero-Download Inspection (`make xray`)

Anyone on x86-64 Linux can audit the static ELF, program headers, and exact AVX2/FMA hot kernel without downloading 62.5 GB of weights:

```bash
make verify
make xray
```
