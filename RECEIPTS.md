# Execution Receipts (`gemma4-asm`)

Reproducible build, hash, syscall, and fixed-prompt inference receipts for `build/g4-run` on x86-64 Linux.

## 1. Reproducible Build & Binary Identity

Command:
```sh
make verify
file build/g4-run
ldd build/g4-run
./build/g4-run --info
```

Observed output:
- `make verify`: `REPRODUCIBLE_ELF=PASS sha256=b88d403a9ff9bf793c479d5b53180044a6e8343f764790aa9188df46dc9eb4dd bytes=60112 ldd=not_a_dynamic_executable`
- `file build/g4-run`: `ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, not stripped`
- `ldd build/g4-run`: `not a dynamic executable`
- Unit, CLI, Layer-5 fp64, and E2E pure-assembly gates inside `make verify`:
  - `BF16_EXHAUSTIVE_65536=PASS flushed=256 preserved=65280 neg_zero=0x00000000 min_sub=0x00000000 min_norm=0x00800000`
  - `X87_POW2_THETA_1E6=PASS hd512_j0=1 hd512_j63=0.0333762467 max_rel=5.474e-08`
  - `CLI_LOADER_CHECKS=PASS cases=93 q4=PASS kvcache=PASS asm_tok=PASS repl_cli=PASS temp0=deterministic temp1_seed42=reproducible topk=PASS lowmem=PASS threads=PASS threads_auto=12 stopid=PASS vocab_utf8=PASS encode_pipe=PASS info_cpuid=PASS cold_start_us=58 bench_rss_kb=808 ldd=not_a_dynamic_executable`
  - `LAYER5_FULL_ATTN_FP64=PASS tokens=4 hd=512 gqa=8:1 k_eq_v=1 rope_theta=1e6 g4_layer_full(cos=1.000000000000,rmse=7.384e-07,rmse_over_rms=4.244e-07,max_abs=3.296e-06) g4_run_l5(cos=1.000000000000,rmse=7.682e-07,rmse_over_rms=4.416e-07,max_abs=3.724e-06,mt_bit_exact=PASS,vs_layer_full_max=1.907e-06)`
  - `E2E_ASM_PIPELINE=PASS asm_tokenizer=roundtrip_exact long_prompt_tokens=99 kv_parity=bit_exact(toks=[101, 101]) chunked_prefill_mt_parity=bit_exact(toks=[101, 101]) repl_turns=3 net_syscalls=0`
- Static ELF sizes:
  - `build/g4-run`: `60,112` bytes (`17,916` bytes `.text`)
  - `g4_layer0/g4_layer0`: `12,432` bytes
  - `g4_layer_full/g4_layer_full`: `12,872` bytes
  - `g4_forward/g4_forward`: `22,152` bytes
- ISA guard (`--info` CPUID check): `avx2=1 fma=1 f16c=1 os_ymm=1`
- KV-cache parity (`--q4`, 60 layers, 4 greedy tokens, warm cache, `--keep-mb 8192`): default `sys_mmap` KV-cache (`38,883 ms`) vs `--no-kv-cache` (`42,478 ms`) produces bit-identical output tokens (`+12.9 MiB` RSS).

## 2. Weight & Vocabulary Input Digests

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `gemma4-31b-q4g64.g4q` (G4Q1, 60 text layers + norms + tied head) | `17,269,264,384` | `250a61083c8d86d73417ab4ae97cb190ba2aa4b698d7d805e05cf027b2a8f59f` |
| `vocab.g4v` (flat G4V1 UTF-8 table, 262,144 entries) | `4,136,169` | `fa8a8b26eeead046b4f3a413df87e884209812b6aec153564545288bc42f18dd` |

## 3. Fixed Arabic Prompt 60-Layer Q4 Run (Under `strace -f -e trace=%network`)

Host hardware: Intel Core i5-10400F (6C/12T), 16 GB RAM (15 GiB usable), NVMe storage, Linux x86-64.

Prompt:
- UTF-8 text: `عاصمة السعودية هي`
- Encoded token IDs (`tools/build_vocab.py --encode <tokenizer.json> --bos`): `[2, 236941, 191780, 128096, 15008]`

Command (with `<Q4_FILE>` = `gemma4-31b-q4g64.g4q`, `<VOCAB>` = `vocab.g4v`):
```sh
python3 tools/build_vocab.py --encode <tokenizer.json> --bos "عاصمة السعودية هي" \
| strace -f -e trace=%network -o g4-net.strace \
  ./build/g4-run --q4 <Q4_FILE> --layers 60 --threads auto --keep-mb 8192 \
  --vocab <VOCAB> --max-tokens 4 --bench
```

Observed output:
- Generated UTF-8 text (4 greedy tokens, `--temp 0`): ` الرياض. هل لديك`
- Benchmark line (`--bench`):
  ```text
  BENCH binary_bytes=52728 mmap_bytes=17269264384 peak_rss_kb=9378884 cold_start_us=1311 threads=12 elapsed_ms=112754 tok_per_sec=0.03
  ```
- Note on timing: `elapsed_ms=112754` covers 4 autoregressive 60-layer tokens (~`28.2 s/token`, captured on the `52,728`-byte pre-KV-cache build) while running under `strace -f` with `--keep-mb 8192` (`peak_rss_kb=9378884` ≈ `8.94 GiB` RSS).
- Network syscalls recorded in `g4-net.strace` across all 12 threads: **`0`** (all 12 threads exited with status `0`; zero `socket`, `connect`, `sendto`, `recvfrom`, `bind`, `listen`, `accept`, or `setsockopt` calls).

## 4. Full Linux Syscall Inventory (`strace -f -c`)

Captured on a 1-layer 12-thread run (`--layers 1 --threads auto`):

| Syscall | Calls | Purpose |
| --- | ---: | --- |
| `futex` | 117 | Raw worker thread barrier/wake (zero `libpthread`) |
| `mmap` | 13 | Map G4Q1 weights, vocab table, and per-thread stacks |
| `clone` | 11 | Spawn worker threads (`CLONE_VM\|CLONE_FS\|CLONE_FILES\|CLONE_SIGHAND\|CLONE_THREAD`) |
| `munmap` | 11 | Release thread stacks / mappings |
| `madvise` | 3 | `MADV_SEQUENTIAL` / `MADV_NORMAL` / `MADV_DONTNEED` page-cache control |
| `open` / `fstat` / `close` | 2 / 2 / 2 | Open, size-check, and close weight and vocab files |
| `read` | 2 | Read prompt token IDs from stdin |
| `clock_gettime` | 1 | Setup & elapsed timing (`--bench` also calls `getrusage`) |
| `sched_getaffinity` | 1 | Detect online CPU count for `--threads auto` |
| `write` | 1 | Emit decoded token bytes to stdout |
| `execve` | 1 | Process startup |

Total: `168` syscalls, `0` network syscalls, `0` dynamic library loads.

## 5. Scope & License Boundaries

- **Runtime scope:** `build/g4-run` is a zero-libc, statically linked x86-64 **Linux** userspace ELF using raw Linux syscalls (`open`, `fstat`, `mmap`, `madvise`, `clone`, `futex`, `read`, `write`, `clock_gettime`, `getrusage`, `sched_getaffinity`, `exit_group`). It is not a bare-metal OS kernel and depends on the Linux kernel, CPU, and storage hardware.
- **Weight license boundary:** Executing raw BF16 safetensors or locally quantized G4Q1 bytes without a third-party runtime wrapper changes the software audit surface only. It does **not** alter, waive, or remove the upstream Gemma model weight license terms; users must comply with the upstream license applicable to the weights they supply.
- **Key & storage boundary:** `build/g4-run` performs no network I/O, no logging, and no telemetry; prompt and output data stay in process memory and stdio. Host OS page cache, swap, and disk security remain the responsibility of the machine operator.

### Live 32-token Q4 HDD receipt (`v0.2.0`, commit `15592fd`)
- Command: `./build/g4-run --q4 /run/media/user/DATA/gemma4-31b-q4g64.g4q --vocab vocab.g4v --prompt "One bash command to list listening TCP ports?" --chat --no-think --threads auto --keep-mb 8192 --max-tokens 32 --temp 0 --trace-tokens --bench --quiet`
- Output prefix: `The most modern and standard command to do this is **`ss`**:` + fenced `ss -tln` + `### Explanation of the flags:`
- Telemetry: `BENCH binary_bytes=60112 mmap_bytes=17269264384 peak_rss_kb=9469912 cold_start_us=212705 threads=12 elapsed_ms=1943403 tok_per_sec=0.01`
- Derived metrics: mean `60.73 s/tok` (`0.0165 tok/s`; `tok_per_sec` truncates to 2 decimals), `peak_rss≈9.03 GiB`, `mmap≈16.08 GiB`, warm tail tokens `29–32` at `48.48–48.66 s/tok` (periodic ~105 s spikes observed at tokens `16–17` and `27`).
