<div align="center">

```text
   __ _ ___ _ __ ___        | | |_ __ ___        _____ _ _
  / _` / __| '_ ` _ \ _____ | | | '_ ` _ \ _____|___ / / | |__
 | (_| \__ \ | | | | |_____|| | | | | | | |_____| |_ \ | | '_ \
  \__,_|___/_| |_| |_|      |_|_|_| |_| |_|     |___/_|_|_.__/
```

**Bare-metal x86-64 assembly inference for a 60-layer 31B BF16 transformer (Gemma 4 31B layout).**

`38,120 B reproducible static ELF` · `0 libc / 0 libpthread` · `31 µs cold start` · `raw sys_clone + futex MT` · `68/68 tests` · `bit-exact MT`

</div>

---

## Why this exists

- **Zero runtime stack**: `build/g4-run` is a `38,120`-byte bit-for-bit reproducible static x86-64 ELF (`-nostdlib -static -no-pie`, verified via `make verify`). `ldd` reports `not a dynamic executable` — no `libc`, no `libm`, no `libpthread`, no BLAS, no OpenMP, no Python runtime in the inference binary.
- **Direct syscall + `mmap` + raw multi-threading**: maps `62.5 GB` of raw BF16 `.safetensors` shards in `31 µs` via Linux syscalls (`open`, `fstat`, `mmap`, `madvise`, `clone`, `futex`, `sched_getaffinity`, `read`, `write`, `clock_gettime`, `getrusage`, `getrandom`, `exit_group`), applies `MADV_SEQUENTIAL` (plus per-layer `MADV_DONTNEED` with `--low-mem`), verifies AVX2/FMA/F16C/OS-YMM via CPUID (exiting with rc `72` instead of `SIGILL`), streams each sampled token immediately via `sys_write`, and scales `prefetcht0` AVX2/FMA matmul + LM head across `--threads 1..64|auto` via `sys_clone` + `sys_futex` barriers with bit-exact parity.
- **Auditable to the last instruction**: every layer offset, RoPE frequency (`1e4/256` sliding, proportional `1e6/512` for `j < 64` full), `k=v` separate `v` norm, pre-FMA BF16 `exp == 0` flush, `--top-k <1..64>` softmax sampler (`xorshift64*`), and `G4V1` UTF-8 decoder is explicit assembly with reproducible unit and fail-fast tests.

## Pipeline Architecture

```text
  UTF-8 Text (EN / AR / ...)
        |
        v
  tools/build_vocab.py --encode   (stdlib Python BPE + byte fallback)
        |
        |  packed uint32 LE token IDs (pipe / stdin)
        v
  +-------------------------------------------------------------------+
  |  build/g4-run  (38,120 B static x86-64 ELF, zero libc / pthread)  |
  |                                                                   |
  |  CPUID (leaf 1 + leaf 7) + XGETBV guard (no SIGILL on old CPUs)   |
  |  sys_open + sys_fstat + sys_mmap + sys_madvise (SEQ / --low-mem)  |
  |    -> strict safetensors header/bounds check (fail-fast rc=74)    |
  |    -> sys_clone + sys_futex worker pool (--threads 1..64|auto)    |
  |    -> 60-layer dispatch: prefetcht0 AVX2/FMA + x87 RoPE/GeGLU     |
  |    -> greedy (--temp 0) or --top-k 1..64 + xorshift64* (--temp)   |
  |    -> optional flat G4V1 mmap table (--vocab) via sys_write       |
  +-------------------------------------------------------------------+
        |
        v
  UTF-8 Text Stream (or next_token_id=<id> fallback)
```

## Quickstart

```bash
make verify
./build/g4-run --info
```

Example `./build/g4-run --info` output:

```text
=================================================================
  asm-llm-31b :: g4-run (x86-64 static ELF, zero libc / .so)
=================================================================
  elf_bytes : 38120
  isa       : x86-64 AVX2 + FMA + F16C + x87 (raw Linux syscalls)
  detected  : avx2=1 fma=1 f16c=1 os_ymm=1
  layers    : 60 (50 sliding hd=256/16kv + 10 full hd=512/4kv)
  rope      : sliding 1e4/256 | full proportional 1e6/512 (j<64)
  bf16      : pre-FMA exp==0 flush to +0.0 (65536/65536 checked)
  threads   : 1..64 via raw sys_clone + sys_futex (zero pthread)
  sampler   : greedy (--temp 0) | --top-k 1..64 + xorshift64*
  vocab     : flat G4V1 mmap UTF-8 stream (--vocab)
=================================================================
```

## One-Liners (English & Arabic UTF-8)

```bash
# 0. Build flat G4V1 binary vocab table once from tokenizer.json
python3 tools/build_vocab.py /path/to/tokenizer.json vocab.g4v

# 1. English text-in -> text-out (auto CPU threads via sys_sched_getaffinity, greedy, --low-mem)
python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos "The capital of Saudi Arabia is" \
  | ./build/g4-run --weights /path/to/shards --vocab vocab.g4v --threads auto --max-tokens 8 --temp 0 --low-mem

# 2. Arabic UTF-8 text-in -> text-out via stdin (reproducible top-k temperature sampling)
printf '%s' 'عاصمة المملكة العربية السعودية هي' \
  | python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos - \
  | ./build/g4-run --weights /path/to/shards --vocab vocab.g4v --threads auto --max-tokens 8 --temp 0.8 --top-k 16 --seed 42 --low-mem

# 3. Timed multi-thread benchmark (binary_bytes, mmap_bytes, peak_rss_kb, cold_start_us, threads, elapsed_ms, tok_per_sec)
./build/g4-run --weights /path/to/shards --layers 1 --tokens 2,100,500,1000 --threads auto --bench --quiet
```

## Verified Build, Numerical & Benchmark Receipts

| Artifact / Check | Verified Result | Size (bytes) |
| --- | --- | ---: |
| `build/g4-run` | Static ELF (`ldd`: `not a dynamic executable`), 60-layer CLI + CPUID + `madvise` + `sys_clone`/`futex` MT + `prefetcht0` + `G4V1` | 38,120 |
| `g4_layer0/g4_layer0` | Static ELF (embeddings + sliding layer 0) | 12,432 |
| `g4_layer_full/g4_layer_full` | Static ELF (standalone full-attention layer 5 / 59, `k=v`, prop RoPE) | 12,872 |
| `g4_forward/g4_forward` | Static ELF (minimal 60-layer forward pass) | 22,152 |
| `BF16_EXHAUSTIVE_65536` | `PASS` (`flushed=256`, `preserved=65280`, `min_norm=0x00800000`) | — |
| `X87_POW2_THETA_1E6` | `PASS` (`hd512_j0=1`, `hd512_j63=0.0333762467`, `max_rel=5.474e-08`) | — |
| `CLI_LOADER_CHECKS` | `PASS` (`68/68` cases: `--threads auto`, `--temp`, `--top-k`, `--low-mem`, `--vocab`, `--encode` pipe, `--info` CPUID, `--bench`, `ldd`) | — |
| `REPRODUCIBLE_ELF` (`make verify`) | `PASS` (identical `sha256` across consecutive clean builds: `6643be6eeacfab5993f57f63ebbc8624684dc3e6a83a68e44545af9370b28054`) | — |
| Multi-thread parity (`t1 == t4 == t6`) | `BIT_EXACT_MT_PARITY=PASS` (`cmp` bit-exact across `86,016` bytes; `cos=1.000000000000`, `rmse=1.242e-07` vs float64) | — |
| Layer 5 full-attention unit check | `cos=1.000000000000`, `rmse/rms=9.082e-08`, `max_abs=7.629e-06` (`2 ULP` at `+72.00613`) | — |
| Full 60-layer pass (`g4_forward`) | Logits relative error `8.96e-07`, identical top-5 IDs & logits vs reference | — |
| Live `--bench` (L0, 4 tokens, warm cache) | `t=1`: `274 ms` (`14.59 tok/s`) · `t=6`: `53 ms` (`74.94 tok/s`, pre-prefetch `54 ms` / `72.76 tok/s`) · `t=auto(12)`: `49 ms` (`81.19 tok/s`) | — |

## License

MIT — see [LICENSE](LICENSE).
