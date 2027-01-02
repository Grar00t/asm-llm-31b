<div align="center">

```text
   __ _ ___ _ __ ___        | | |_ __ ___        _____ _ _
  / _` / __| '_ ` _ \ _____ | | | '_ ` _ \ _____|___ / / | |__
 | (_| \__ \ | | | | |_____|| | | | | | | |_____| |_ \ | | '_ \
  \__,_|___/_| |_| |_|      |_|_|_| |_| |_|     |___/_|_|_.__/
```

**Zero-libc x86-64 assembly inference on Linux for a 60-layer 31B BF16/Q4 transformer (Gemma 4 31B layout).**

`60,112 B reproducible static ELF` · `17,916 B .text` · `0 libc / 0 Python at runtime` · `512-tok KV-cache` · `native UTF-8 --prompt / --chat / --repl` · `93/93 CLI + L5 fp64 + E2E asm tests`

</div>

---

## Why this exists

- **Zero runtime stack (true end-to-end x86-64 assembly)**: `build/g4-run` is a `60,112`-byte bit-for-bit reproducible static x86-64 ELF (`17,916 B` `.text`, `-nostdlib -static -no-pie`, verified via `make verify`). `ldd` reports `not a dynamic executable` — no `libc`, no `libm`, no `libpthread`, no BLAS, no OpenMP, and **no Python required at inference time**: UTF-8 tokenization (`--prompt`, `--chat`, `--no-think`, `--system`, `--repl`, `--encode-only`), 512-token chunked prefill into a 60-layer `sys_mmap` KV-cache, AVX2/FMA/F16C/x87 compute, sampling, and UTF-8 streaming decode all execute inside the static assembly binary.
- **62.5 GB model in 3.62 GB RAM**: maps raw BF16 `.safetensors` shards in `31 µs` via Linux syscalls (`open`, `fstat`, `mmap`, `madvise`, `clone`, `futex`, `sched_getaffinity`, `read`, `write`, `clock_gettime`, `getrusage`, `getrandom`, `exit_group`), evicting each completed layer with `--low-mem` (`MADV_DONTNEED`) so all 60 layers run on a 16 GB RAM host (`peak_rss_kb=3,800,704`).
- **Q4 streaming path (`--q4`)**: `tools/convert_q4.py` packs the language model into one `17,269,264,384`-byte `G4Q1` file (group-64 asymmetric blocks: fp16 scale + fp16 min + 32 packed nibbles, norms kept raw BF16, vision tower excluded), verified tensor-by-tensor by `tools/verify_q4.py`. The runner dequantizes on the fly inside the GEMV (`x_perm` + group sums prepared once per matmul, shared by all workers); layer-1 hidden state vs BF16: `cos=0.9992..0.9995`, `rel=0.031..0.040`.
- **Zero-download inspection**: run `make xray` (no 62 GB download needed) to inspect `ldd`, ELF segments, and the exact AVX2/FMA `bf16_to_f32` + `dot` disassembly, read [AUTOPSY.md](AUTOPSY.md) for the 5 layout details found in the safetensors bytes, or inspect [RECEIPTS.md](RECEIPTS.md) for SHA-256 digests and `strace` syscall receipts (`0` network syscalls).

## Pipeline Architecture

```text
  UTF-8 Text / Interactive Terminal (EN / AR / C99 / ...)
        |  (--prompt TEXT|-  |  --repl  |  optional --tokens CSV / uint32 stdin)
        v
  +-------------------------------------------------------------------+
  |  build/g4-run  (60,112 B static x86-64 ELF, zero libc / Python)   |
  |                                                                   |
  |  CPUID (leaf 1 + leaf 7) + XGETBV guard (no SIGILL on old CPUs)   |
  |  Pure-asm UTF-8 G4V1 encoder + Gemma 4 IT chat/REPL framing       |
  |    (--chat, --no-think, --system, --repl, --encode-only)          |
  |  sys_open + sys_fstat + sys_mmap + sys_madvise (SEQ/WILLNEED/LOW) |
  |    -> strict safetensors/G4Q1 header check (fail-fast rc=74)      |
  |    -> 512-token chunked prefill -> 60-layer sys_mmap KV-cache     |
  |    -> sys_clone + sys_futex worker pool (--threads 1..64|auto)    |
  |    -> 60-layer dispatch: fused YMM Q4 + AVX2/FMA + x87 RoPE/GeGLU |
  |    -> greedy (--temp 0) or --top-k 1..64 + xorshift64* (--temp)   |
  |    -> live UTF-8 stream via G4V1 mmap + --trace-tokens on stderr  |
  +-------------------------------------------------------------------+
        |
        v
  UTF-8 Text Stream (or next_token_id=<id> fallback)
```

## Quickstart & Zero-Download X-Ray

```bash
make verify
make xray
```

Example `./build/g4-run --info` output:

```text
=================================================================
  gemma4-asm :: g4-run (x86-64 static ELF, zero libc / .so)
=================================================================
  elf_bytes : 60112
  isa       : x86-64 AVX2 + FMA + F16C + x87 (raw Linux syscalls)
  detected  : avx2=1 fma=1 f16c=1 os_ymm=1
  layers    : 60 (50 sliding hd=256/16kv + 10 full hd=512/4kv)
  rope      : sliding 1e4/256 | full proportional 1e6/512 (j<64)
  bf16      : pre-FMA exp==0 flush to +0.0 (65536/65536 checked)
  q4        : G4Q1 g64 asymmetric blocks, raw norms (--q4 FILE)
  kv-cache  : 60-layer sys_mmap 512-ctx chunked prefill (--no-kv-cache to disable)
  threads   : 1..64 via raw sys_clone + sys_futex (zero pthread)
  sampler   : greedy (--temp 0) | --top-k 1..64 + xorshift64*
  vocab     : flat G4V1 mmap UTF-8 encode+decode (--vocab --prompt --chat --repl)
=================================================================
```

## Live 60-Layer Arabic Receipt (NVMe, 16 GB RAM / 15 GiB Usable)

```bash
python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos "عاصمة السعودية هي" \
  | ./build/g4-run --weights /path/to/shards --layers 60 --threads auto \
      --low-mem --vocab vocab.g4v --max-tokens 4 --stop-id 106 --bench --quiet
```

- Output: ` الرياض.` (greedy 60-layer decode across all `62.5 GB` BF16 weights)
- Telemetry (`4` tokens before `--stop-id`): `mmap_bytes=62546338248`, **`peak_rss_kb=3800704` (`3.62 GB` RAM)**, `threads=12`, `elapsed_ms=299170` (`~836 MB/s` sustained streaming + AVX2/FMA compute).
- Full 5-point safetensors layout breakdown: [AUTOPSY.md](AUTOPSY.md).

## Q4 streaming (G4Q1)

`--q4 FILE` runs the same assembly forward pass from a `17,269,264,384`-byte `G4Q1` file: asymmetric 4-bit blocks, group 64, fp16 scale and lo per block, raw BF16 norms, `embed_tokens` last and reused as the tied head.

Measured on `16 GB` RAM (`15 GiB` usable), NVMe (`12` threads, greedy 4-token Arabic prompt `"عاصمة السعودية هي"` -> `" الرياض. هل لديك"`, `--stop-id 106 --bench --quiet`). Times are `elapsed_ms` from `--bench`:

- first run, `--low-mem`: `82.406 s`
- repeat runs, `--keep-mb 8192`: `36.171–36.254 s` (`peak_rss_kb=9382236`, safer default on this host)
- repeat runs, `--keep-mb 10240`: `34.503–34.868 s` (`peak_rss_kb=11517156`, near 11 GiB RSS)
- ELF at measurement time: `53,192` bytes (`13,260 B` `.text`); current build is `60,112` bytes (`17,916 B` `.text`), reproducible (`make verify`). Measurements above and the A/B below used the earlier build, with 60-layer `sys_mmap` KV-cache enabled by default (`--no-kv-cache` opt-out; warm 60-layer 4-token A/B: `38.883 s` with KV-cache vs `42.478 s` with `--no-kv-cache`, bit-exact output tokens, `+12.9 MiB` RSS)

## Live 60-Layer Arabic Receipt, Q4 (SATA HDD, 16 GB RAM / 15 GiB Usable)

```bash
python3 tools/build_vocab.py --encode /path/to/tokenizer.json --bos "عاصمة السعودية هي" \
  | ./build/g4-run --q4 /path/to/gemma4-31b-q4g64.g4q --layers 60 --threads auto \
      --low-mem --vocab vocab.g4v --max-tokens 4 --stop-id 106 --bench --quiet
```

- Output: ` الرياض. هل لديك` (greedy 60-layer decode across the `17.3 GB` Q4 file)
- Telemetry (`4` tokens): `mmap_bytes=17269264384`, **`peak_rss_kb=1083196` (`1.03 GB` RAM)**, `threads=12`, `elapsed_ms=404994` from a SATA HDD (`~162 MB/s` sustained, disk-bound; 4 passes x 17.3 GB).

## Full-File G4Q1 Dissection (`tools/g4_dissect.py`)

`tools/g4_dissect.py` reads all `17,269,264,384` bytes once in file order (`833` regions, `411` Q4 regions, `1,873,536` sampled Q4 blocks at stride `256`), checks all `59` inter-layer alignment gaps (`84,288 B` total, `0` nonzero bytes), decodes every BF16 `layer_scalar` (`L2=0.992188` max, `L58=0.7539` -> `L59=0.036377` = `20.7x` drop), and writes a JSONL receipt + data-driven FM WAV (`67.50 s`, Beethoven 5 score with FM ratio/sub-octave switched by each event window's dominant architecture — not an OPL2 capture). Cold sequential scan takes `80.85 s` (`213.6 MB/s`); `--play-receipt` replays the saved receipt synchronized to the `67.00 s` audio without live scan lag.

## End-to-End Pure-Assembly One-Liners (Zero Python at Runtime)

```bash
# 0. One-time vocab table build (already checked in as vocab.g4v for Gemma 4 262,144 vocab)
python3 tools/build_vocab.py /path/to/tokenizer.json vocab.g4v

# 1. Real-world English/Arabic Gemma 4 IT prompt -> live UTF-8 stream + per-token trace (zero Python)
./build/g4-run \
  --q4 /path/to/gemma4-31b-q4g64.g4q \
  --vocab vocab.g4v \
  --prompt "One bash command to list listening TCP ports?" \
  --chat --no-think \
  --threads auto --keep-mb 8192 \
  --max-tokens 32 --temp 0 --trace-tokens --bench --quiet

# 2. Interactive multi-turn pure-assembly chat REPL (maps weights once, persistent 512-tok KV-cache; /reset, /quit)
./build/g4-run \
  --q4 /path/to/gemma4-31b-q4g64.g4q \
  --vocab vocab.g4v \
  --repl --no-think --system "Answer concisely." \
  --threads auto --keep-mb 8192 \
  --max-tokens 64 --temp 0 --trace-tokens --quiet

# 3. Inspect pure-assembly UTF-8 + Gemma 4 IT chat tokenization without loading weights
./build/g4-run --vocab vocab.g4v --prompt "اشرح BGP في سطر واحد." --chat --no-think --encode-only

# 4. Timed multi-thread benchmark (binary_bytes, mmap_bytes, peak_rss_kb, cold_start_us, threads, elapsed_ms, tok_per_sec)
./build/g4-run --weights /path/to/shards --layers 1 --tokens 2,100,500,1000 --threads auto --bench --quiet
```

## Verified Build, Numerical & Benchmark Receipts

| Artifact / Check | Verified Result | Size (bytes) |
| --- | --- | ---: |
| `build/g4-run` | Static ELF (`17,916 B` `.text`, `ldd`: `not a dynamic executable`), 60-layer CLI + pure-asm UTF-8 G4V1 encoder (`--prompt`/`--chat`/`--no-think`/`--system`/`--repl`/`--encode-only`) + 512-ctx chunked prefill `sys_mmap` KV-cache + CPUID + `madvise` (`MADV_WILLNEED` prefetch, `--low-mem`, `--keep-mb`) + `sys_clone`/`futex` MT + fused YMM `G4Q1` Q4 + `--trace-tokens` | 60,112 |
| `g4_layer0/g4_layer0` | Static ELF (embeddings + sliding layer 0) | 12,432 |
| `g4_layer_full/g4_layer_full` | Static ELF (standalone full-attention layer 5 / 59, `k=v`, prop RoPE) | 12,872 |
| `g4_forward/g4_forward` | Static ELF (minimal 60-layer forward pass) | 22,152 |
| `BF16_EXHAUSTIVE_65536` | `PASS` (`flushed=256`, `preserved=65280`, `min_norm=0x00800000`) | — |
| `X87_POW2_THETA_1E6` | `PASS` (`hd512_j0=1`, `hd512_j63=0.0333762467`, `max_rel=5.474e-08`) | — |
| `CLI_LOADER_CHECKS` | `PASS` (`93/93` cases: `--prompt`/`--chat`/`--no-think`/`--system`/`--repl`/`--encode-only`/`--trace-tokens`, `--q4` loader/conflicts, `--no-kv-cache`, `--keep-mb`, `--threads auto`, `--stop-id`, `--temp`, `--top-k`, `--low-mem`, `--vocab`, `--info` CPUID, `--bench`, `ldd`) | — |
| `LAYER5_FULL_ATTN_FP64` | `PASS` (`g4_layer_full`: `cos=1.000000000000`, `rmse=7.384e-07`, `max_abs=3.296e-06`; `g4_run_l5`: `cos=1.000000000000`, `rmse=7.682e-07`, `max_abs=3.724e-06`, `mt_bit_exact=PASS`) | — |
| `E2E_ASM_PIPELINE` | `PASS` (`asm_tokenizer=roundtrip_exact`, `long_prompt_tokens=99` 4-chunk prefill into 512-ctx KV-cache, `kv_parity=bit_exact`, `chunked_prefill_mt_parity=bit_exact`, `repl_turns=3`, `net_syscalls=0`) | — |
| `REPRODUCIBLE_ELF` (`make verify`) | `PASS` (identical `sha256` across consecutive clean builds: `b88d403a9ff9bf793c479d5b53180044a6e8343f764790aa9188df46dc9eb4dd`) | — |
| Multi-thread parity (`t1 == t4 == t6`) | `BIT_EXACT_MT_PARITY=PASS` (`cmp` bit-exact across `86,016` bytes; `cos=1.000000000000`, `rmse=1.242e-07` vs float64) | — |
| Layer 5 full-attention unit check | `cos=1.000000000000`, `rmse/rms=9.082e-08`, `max_abs=7.629e-06` (`2 ULP` at `+72.00613`) | — |
| Full 60-layer live Arabic pass (`g4-run`) | `"عاصمة السعودية هي"` -> `" الرياض."` (`mmap=62.5 GB`, **`peak_rss=3.62 GB`**, `12T`, `299.2 s` for 4 tokens) | — |
| Q4 layer-1 hidden vs BF16 (`--q4`, 4 tokens) | `cos=0.999207..0.999515`, `rel=0.0311..0.0400`, t1/t12 `cmp` bit-identical | — |
| Full 60-layer live Arabic pass, Q4 (`--q4`, NVMe) | `"عاصمة السعودية هي"` -> `" الرياض. هل لديك"` (`mmap=17.3 GB`, `12T`, `4` tokens, `--bench` `elapsed_ms`: first run `--low-mem` `82.406 s`; repeat `--keep-mb 8192` `36.171–36.254 s`; repeat `--keep-mb 10240` `34.503–34.868 s`) | — |
| Full 60-layer live Arabic pass, Q4 (`--q4`, SATA HDD) | `"عاصمة السعودية هي"` -> `" الرياض. هل لديك"` (`mmap=17.3 GB`, **`peak_rss=1.02 GB`**, `12T`, `425.9 s` for 4 tokens, disk-bound) | — |
| Live `--bench` (L0, 4 tokens, warm cache) | `t=1`: `274 ms` (`14.59 tok/s`) · `t=6`: `53 ms` (`74.94 tok/s`, pre-prefetch `54 ms` / `72.76 tok/s`) · `t=auto(12)`: `49 ms` (`81.19 tok/s`) | — |

## License

MIT — see [LICENSE](LICENSE).
