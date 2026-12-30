# g4_run.s: Standalone zero-dependency x86-64 static ELF CLI runner for 60-layer
# 31B BF16 transformer inference. AVX2/FMA + x87, raw Linux syscalls only.
#
# Usage:
#   g4-run --q4 <file.g4q> --vocab <file.g4v> --prompt <TEXT|-> [--chat] [--no-think] [--system TEXT] [--max-tokens N] [--threads auto] [--keep-mb N] [--trace-tokens] [--bench] [--quiet]
#   g4-run --q4 <file.g4q> --vocab <file.g4v> --repl [--no-think] [--system TEXT] [--max-tokens N] [--threads auto] [--keep-mb N] [--trace-tokens] [--quiet]
#   g4-run --weights <dir> | --shard1 <s1> [--shard2 <s2>] | --q4 <file.g4q> [--layers 1..60] [--tokens id1,... | --prompt TEXT|-] ...
#   g4-run --vocab <file.g4v> --prompt <TEXT|-> --encode-only [--chat] [--no-think] [--system TEXT] [--no-bos]
#   g4-run --logits-in <file> [--max-tokens N] [--stop-id ID] [--temp F] [--top-k 1..64] [--seed U64] [--vocab file] [--threads 1..64|auto] [--out file]
#
# Exit codes:
#   0  = success
#   64 = invalid CLI arguments / usage
#   65 = invalid token input (count not in 1..512, bad syntax, or id >= 262144)
#   74 = shard I/O error, non-regular file, malformed safetensors header, or truncated tensor bounds
.intel_syntax noprefix
.include "g4_table.s"
.include "g4_q4_table.s"

.equ H,             5376
.equ FF,            21504
.equ TMAX,          32              # per-batch activation buffer rows
.equ CTX_MAX,       512             # full context window (chunked prefill + KV-cache)
.equ PROMPT_CAP,    16384           # UTF-8 stdin/REPL prompt buffer bytes
.equ VOCAB,         262144
.equ QMAX,          16384           # 32 heads x 512
.equ KVMAX,         4096            # 16 x 256 or 4 x 512
.equ KV_K_BYTES,    CTX_MAX * KVMAX * 4 # 8 MiB per layer for K (8 MiB for V -> 16 MiB/layer)
.equ KV_LAYER_BYTES,2 * KV_K_BYTES  # 16,777,216 B = 1 << 24
.equ TOK_EOS,       1
.equ TOK_BOS,       2
.equ TOK_CH_OPEN,   100             # <|channel>
.equ TOK_CH_CLOSE,  101             # <channel|>
.equ TOK_TURN_OPEN, 105             # <|turn>
.equ TOK_TURN_CLOSE,106             # <turn|>
.equ TOK_NL,        107             # \n
.equ TOK_BYTE_BASE, 238             # <0x00>..<0xFF> contiguous 256-byte fallback table
.equ TOK_USER,      2364            # user
.equ TOK_MODEL,     4368            # model
.equ TOK_SYSTEM,    9731            # system
.equ TOK_THOUGHT,   45518           # thought
.equ REC,           160             # layer_table record bytes (20 qwords)
.equ LOW60,         0x0fffffffffffffff
.equ EMBED_END,     EMBED_ENC + (VOCAB * H * 2)
.equ S1_HEADER_LEN, 136896
.equ S2_HEADER_LEN, 23584
.equ PATH_CAP,      4096
.equ STAT_MODE_OFF, 24
.equ STAT_SIZE_OFF, 48
.equ S_IFMT,        0xF000
.equ S_IFREG,       0x8000
.equ O_WR_CREATE,   0x241           # O_WRONLY | O_CREAT | O_TRUNC
.equ MODE_0644,     0x1A4
.equ MAX_GEN_CAP,   1024
.equ SYS_STAT,      4
.equ SYS_MUNMAP,    11
.equ SYS_MADVISE,   28
.equ SYS_CLONE,     56
.equ SYS_EXIT,      60
.equ SYS_GETRUSAGE, 98
.equ SYS_FUTEX,     202
.equ SYS_SCHED_GAFF,204
.equ SYS_CLOCK_GET, 228
.equ SYS_EXIT_GRP,  231
.equ SYS_GETRANDOM, 318
.equ MADV_SEQ,      2
.equ MADV_NORMAL,   0
.equ MADV_WILLNEED, 3
.equ MADV_DONTNEED, 4
.equ CLONE_FLAGS,   0x10F00         # CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD
.equ FUTEX_WAIT_P,  128             # FUTEX_WAIT_PRIVATE
.equ FUTEX_WAKE_P,  129             # FUTEX_WAKE_PRIVATE
.equ MAX_THREADS,   64
.equ WORKER_BYTES,  131072          # 128 KiB per worker: [0..86015]=row_buf, [98304..131071]=32 KiB stack
.equ CLOCK_MONO,    1
.equ RUSAGE_SELF,   0
.equ RU_MAXRSS_OFF, 32
.equ ISA_AVX,       1
.equ ISA_AVX2,      2
.equ ISA_FMA,       4
.equ ISA_F16C,      8
.equ ISA_OS_YMM,    16
.equ ISA_REQUIRED,  31              # AVX | AVX2 | FMA | F16C | OS_YMM
.equ TOPK,          64
.equ VOCAB_MAGIC,   0x31563447      # "G4V1"
.equ VOCAB_VER,     1
.equ VOCAB_MAX_ENT, 1048576

.macro SAY fd, m
    mov edi, \fd
    lea rsi, [rip+\m]
    mov edx, \m\()_len
    call write_fd
.endm
.macro LOG m
    cmp qword ptr [rip+quiet], 0
    jne 99f
    SAY 2, \m
99:
.endm
.macro MSG name, text
\name: .ascii "\text"
.equ \name\()_len, . - \name
.endm
.macro FIELD reg, idx
    mov rax, [r12+\idx*8]
    call decode
    mov \reg, rax
.endm

.section .rodata
.balign 8
k_gelu_c:   .double 0.7978845608028654
k_gelu_a:   .double 0.044715
k_half:     .double 0.5
k_two:      .double 2.0
k_cap:      .double 30.0
k_inv_2p53: .double 1.1102230246251565e-16
f_one:      .float 1.0
f_eps:      .float 0.000001
f_ninf:     .long 0xFF800000
f_embscale: .float 73.32121111929359      # sqrt(5376)
i_4:        .long 4
i_6:        .long 6
i_exp_mask: .long 0x7F800000

.balign 32
q4_mask15:    .long 15,15,15,15,15,15,15,15

opt_help1:    .asciz "-h"
opt_help2:    .asciz "--help"
opt_info:     .asciz "--info"
opt_version:  .asciz "--version"
opt_weights:  .asciz "--weights"
opt_shard1:   .asciz "--shard1"
opt_shard2:   .asciz "--shard2"
opt_q4:       .asciz "--q4"
opt_layers:   .asciz "--layers"
opt_tokens:   .asciz "--tokens"
opt_prompt:   .asciz "--prompt"
opt_system:   .asciz "--system"
opt_chat:     .asciz "--chat"
opt_nothink:  .asciz "--no-think"
opt_nobos:    .asciz "--no-bos"
opt_enconly:  .asciz "--encode-only"
opt_repl:     .asciz "--repl"
opt_tracetok: .asciz "--trace-tokens"
val_dash:     .asciz "-"
cmd_quit:     .asciz "/quit"
cmd_exit:     .asciz "/exit"
cmd_reset:    .asciz "/reset"
opt_maxtok:   .asciz "--max-tokens"
opt_stopid:   .asciz "--stop-id"
opt_temp:     .asciz "--temp"
opt_topk:     .asciz "--top-k"
opt_seed:     .asciz "--seed"
opt_vocab:    .asciz "--vocab"
opt_logitsin: .asciz "--logits-in"
opt_threads:  .asciz "--threads"
val_auto:     .asciz "auto"
opt_lowmem:   .asciz "--low-mem"
opt_keep:     .asciz "--keep-mb"
opt_nokv:     .asciz "--no-kv-cache"
opt_bench:    .asciz "--bench"
opt_out:      .asciz "--out"
opt_quiet1:   .asciz "-q"
opt_quiet2:   .asciz "--quiet"
sfx_s1:       .asciz "/model-00001-of-00002.safetensors"
sfx_s2:       .asciz "/model-00002-of-00002.safetensors"
p_self_exe:   .asciz "/proc/self/exe"

MSG m_usage,  "usage: g4-run (--weights DIR | --shard1 S1 [--shard2 S2] | --q4 FILE | --logits-in FILE) [--layers 1..60] [--tokens ID,... | --prompt TEXT|-] [--chat] [--no-think] [--system TEXT] [--no-bos] [--repl] [--encode-only] [--max-tokens N] [--stop-id ID] [--temp F] [--top-k 1..64] [--seed U64] [--vocab FILE] [--threads 1..64|auto] [--low-mem] [--keep-mb N] [--no-kv-cache] [--trace-tokens] [--bench] [--out FILE] [--quiet] [--info]\n"
MSG m_info1,  "=================================================================\n  gemma4-asm :: g4-run (x86-64 static ELF, zero libc / .so)\n=================================================================\n  elf_bytes : "
MSG m_info2,  "\n  isa       : x86-64 AVX2 + FMA + F16C + x87 (raw Linux syscalls)\n  detected  : avx2="
MSG m_det_fma," fma="
MSG m_det_f16," f16c="
MSG m_det_ymm," os_ymm="
MSG m_info3,  "\n  layers    : 60 (50 sliding hd=256/16kv + 10 full hd=512/4kv)\n  rope      : sliding 1e4/256 | full proportional 1e6/512 (j<64)\n  bf16      : pre-FMA exp==0 flush to +0.0 (65536/65536 checked)\n  q4        : G4Q1 g64 asymmetric blocks, raw norms (--q4 FILE)\n  kv-cache  : 60-layer sys_mmap 512-ctx chunked prefill (--no-kv-cache to disable)\n  threads   : 1..64 via raw sys_clone + sys_futex (zero pthread)\n  sampler   : greedy (--temp 0) | --top-k 1..64 + xorshift64*\n  vocab     : flat G4V1 mmap UTF-8 encode+decode (--vocab --prompt --chat --repl)\n=================================================================\n"
MSG m_noisa,  "error: CPU missing required ISA (need AVX2 + FMA + F16C + OS YMM support)\n"
MSG m_argerr, "error: invalid or incomplete CLI arguments (use --help)\n"
MSG m_io,     "error: cannot open/map input or write output\n"
MSG m_badfmt, "error: invalid or truncated safetensors/q4/vocab/logits file (failed magic/header/bounds check)\n"
MSG m_tok,    "error: need 1..512 token ids in 0..262143 (via --prompt --vocab, --tokens, or uint32 LE stdin)\n"
MSG m_embed,  "embedding    262144 x 5376\n"
MSG m_layer,  "layer "
MSG m_slide,  "  sliding  hd=256 kv=16\n"
MSG m_full,   "  full     hd=512 kv=4 k=v\n"
MSG m_head,   "final norm + tied head (262144 x 5376, softcap 30)\n"
MSG m_next,   "next_token_id="
MSG m_enc1,   "encoded_tokens="
MSG m_enc2,   " ids="
MSG m_comma,  ","
MSG m_tr1,    "[tok "
MSG m_tr2,    " id="
MSG m_tr3,    " ms="
MSG m_tr4,    "]\n"
MSG m_rprompt,"\n> "
MSG m_rreset, "[ctx reset]\n"
MSG m_rtoobig,"[prompt exceeds 512 tokens]\n"
MSG m_bench1, "BENCH binary_bytes="
MSG m_bench2, " mmap_bytes="
MSG m_bench_r," peak_rss_kb="
MSG m_bench_c," cold_start_us="
MSG m_bench_t," threads="
MSG m_bench3, " elapsed_ms="
MSG m_bench4, " tok_per_sec="
MSG m_dot,    "."
MSG m_zero,   "0"
MSG m_nl,     "\n"

.section .bss
.balign 64
x:          .skip TMAX*H*4
hbuf:       .skip TMAX*H*4
tbuf:       .skip TMAX*H*4
q:          .skip TMAX*QMAX*4
k:          .skip TMAX*KVMAX*4
v:          .skip TMAX*KVMAX*4
att:        .skip TMAX*QMAX*4
g:          .skip TMAX*FF*4
u:          .skip TMAX*FF*4
row:        .skip FF*4
.balign 32
xperm:      .skip TMAX*FF*4
gsums:      .skip TMAX*336*4
wvec:       .skip H*4
logits:     .skip VOCAB*4
cosS:       .skip CTX_MAX*128*4
sinS:       .skip CTX_MAX*128*4
cosF:       .skip CTX_MAX*256*4
sinF:       .skip CTX_MAX*256*4
invf:       .skip 256*4
scores:     .skip CTX_MAX*4
tokens:     .skip CTX_MAX*4+4
prompt_buf: .skip PROMPT_CAP+4
path1:      .skip PATH_CAP
path2:      .skip PATH_CAP
statb:      .skip 144
rusage_buf: .skip 144
cpu_mask:   .skip 128
isa_flags:  .skip 8
numbuf:     .skip 24
ntok:       .skip 8
prompt_ntok:.skip 8
seq_len:    .skip 8
pos_base:   .skip 8
no_kv:      .skip 8
kv_base:    .skip 8
kv_len:     .skip 8
nlayers:    .skip 8
max_tokens: .skip 8
max_tok_set:.skip 8
stop_id:    .skip 8
bench_mode: .skip 8
gen_step:   .skip 8
step_t0_ns: .skip 8
out_fd:     .skip 8
p_prompt:   .skip 8
p_system:   .skip 8
chat_mode:  .skip 8
no_think:   .skip 8
no_bos:     .skip 8
encode_only:.skip 8
repl_mode:  .skip 8
trace_tok:  .skip 8
turn_count: .skip 8
t0_ns:      .skip 8
start_ns:   .skip 8
cold_us:    .skip 8
tsbuf:      .skip 16
temp_f32:   .skip 8
temp_pos:   .skip 8
top_k:      .skip 8
nthreads:   .skip 8
nworkers:   .skip 8
low_mem:    .skip 8
keep_bytes: .skip 8
seed_given: .skip 8
prng_state: .skip 8
p_vocab:    .skip 8
vocab_base: .skip 8
vocab_pool: .skip 8
vocab_cnt:  .skip 8
p_logitsin: .skip 8
logits_cnt: .skip 8
topk_id:    .skip TOPK*4
topk_val:   .skip TOPK*4
topk_w:     .skip TOPK*8
quiet:      .skip 8
# Thread pool synchronization & job descriptor (cache-line aligned)
.balign 64
job_gen:       .skip 4
job_done:      .skip 4
alive_workers: .skip 4
pool_started:  .skip 4
job_op:        .skip 8
job_W:         .skip 8
job_X:         .skip 8
job_Y:         .skip 8
job_in:        .skip 8
job_out:       .skip 8
worker_mem:    .skip MAX_THREADS*8
p_shard1:   .skip 8
p_shard2:   .skip 8
p_q4:       .skip 8
q4_mode:    .skip 8
p_table:    .skip 8
embed_enc:  .skip 8
final_norm_enc: .skip 8
p_tokens:   .skip 8
p_out:      .skip 8
need_s1:    .skip 8
need_s2:    .skip 8
base:       .skip 16
size:       .skip 16
scratch:    .skip 16
c_hd:       .skip 8
c_nkvh:     .skip 8
c_nq:       .skip 8
c_kv_k:     .skip 8
c_kv_v:     .skip 8
c_abst:     .skip 8
c_nkv:      .skip 8
c_gsh:      .skip 8
c_half:     .skip 8
c_cos:      .skip 8
c_sin:      .skip 8

.text
.global _start
_start:
    # Capture process entry timestamp immediately (pure scalar syscall, no AVX)
    call now_ns
    mov [rip+start_ns], rax
    mov qword ptr [rip+nlayers], 60
    mov qword ptr [rip+max_tokens], 1
    mov qword ptr [rip+stop_id], -1
    mov qword ptr [rip+top_k], TOPK
    mov qword ptr [rip+nthreads], 1
    mov qword ptr [rip+out_fd], -1
    lea rax, [rip + layer_table]
    mov [rip+p_table], rax
    movabs rax,  EMBED_ENC
    mov [rip+embed_enc], rax
    movabs rax,  FINAL_NORM_ENC
    mov [rip+final_norm_enc], rax
    mov r12, [rsp]                  # r12 = argc
    lea r13, [rsp+8]                # r13 = argv
    mov r14d, 1                     # i = 1
    cmp r12, 1
    je arg_fail

.Larg_loop:
    cmp r14, r12
    jae .Larg_done
    mov rbx, [r13+r14*8]            # argv[i]

    mov rdi, rbx
    lea rsi, [rip+opt_help1]
    call streq
    test eax, eax
    jnz show_help
    mov rdi, rbx
    lea rsi, [rip+opt_help2]
    call streq
    test eax, eax
    jnz show_help

    mov rdi, rbx
    lea rsi, [rip+opt_info]
    call streq
    test eax, eax
    jnz show_info
    mov rdi, rbx
    lea rsi, [rip+opt_version]
    call streq
    test eax, eax
    jnz show_info

    mov rdi, rbx
    lea rsi, [rip+opt_quiet1]
    call streq
    test eax, eax
    jnz .Lset_quiet
    mov rdi, rbx
    lea rsi, [rip+opt_quiet2]
    call streq
    test eax, eax
    jnz .Lset_quiet

    mov rdi, rbx
    lea rsi, [rip+opt_weights]
    call streq
    test eax, eax
    jnz .Lopt_weights

    mov rdi, rbx
    lea rsi, [rip+opt_shard1]
    call streq
    test eax, eax
    jnz .Lopt_shard1

    mov rdi, rbx
    lea rsi, [rip+opt_shard2]
    call streq
    test eax, eax
    jnz .Lopt_shard2

    mov rdi, rbx
    lea rsi, [rip+opt_q4]
    call streq
    test eax, eax
    jnz .Lopt_q4

    mov rdi, rbx
    lea rsi, [rip+opt_layers]
    call streq
    test eax, eax
    jnz .Lopt_layers

    mov rdi, rbx
    lea rsi, [rip+opt_tokens]
    call streq
    test eax, eax
    jnz .Lopt_tokens

    mov rdi, rbx
    lea rsi, [rip+opt_maxtok]
    call streq
    test eax, eax
    jnz .Lopt_maxtok

    mov rdi, rbx
    lea rsi, [rip+opt_stopid]
    call streq
    test eax, eax
    jnz .Lopt_stopid

    mov rdi, rbx
    lea rsi, [rip+opt_temp]
    call streq
    test eax, eax
    jnz .Lopt_temp

    mov rdi, rbx
    lea rsi, [rip+opt_topk]
    call streq
    test eax, eax
    jnz .Lopt_topk

    mov rdi, rbx
    lea rsi, [rip+opt_seed]
    call streq
    test eax, eax
    jnz .Lopt_seed

    mov rdi, rbx
    lea rsi, [rip+opt_vocab]
    call streq
    test eax, eax
    jnz .Lopt_vocab

    mov rdi, rbx
    lea rsi, [rip+opt_logitsin]
    call streq
    test eax, eax
    jnz .Lopt_logitsin

    mov rdi, rbx
    lea rsi, [rip+opt_threads]
    call streq
    test eax, eax
    jnz .Lopt_threads

    mov rdi, rbx
    lea rsi, [rip+opt_lowmem]
    call streq
    test eax, eax
    jnz .Lopt_lowmem

    mov rdi, rbx
    lea rsi, [rip+opt_keep]
    call streq
    test eax, eax
    jnz .Lopt_keep

    mov rdi, rbx
    lea rsi, [rip+opt_nokv]
    call streq
    test eax, eax
    jnz .Lopt_nokv

    mov rdi, rbx
    lea rsi, [rip+opt_bench]
    call streq
    test eax, eax
    jnz .Lopt_bench

    mov rdi, rbx
    lea rsi, [rip+opt_out]
    call streq
    test eax, eax
    jnz .Lopt_out

    mov rdi, rbx
    lea rsi, [rip+opt_prompt]
    call streq
    test eax, eax
    jnz .Lopt_prompt

    mov rdi, rbx
    lea rsi, [rip+opt_system]
    call streq
    test eax, eax
    jnz .Lopt_system

    mov rdi, rbx
    lea rsi, [rip+opt_chat]
    call streq
    test eax, eax
    jnz .Lopt_chat

    mov rdi, rbx
    lea rsi, [rip+opt_nothink]
    call streq
    test eax, eax
    jnz .Lopt_nothink

    mov rdi, rbx
    lea rsi, [rip+opt_nobos]
    call streq
    test eax, eax
    jnz .Lopt_nobos

    mov rdi, rbx
    lea rsi, [rip+opt_enconly]
    call streq
    test eax, eax
    jnz .Lopt_enconly

    mov rdi, rbx
    lea rsi, [rip+opt_repl]
    call streq
    test eax, eax
    jnz .Lopt_repl

    mov rdi, rbx
    lea rsi, [rip+opt_tracetok]
    call streq
    test eax, eax
    jnz .Lopt_tracetok

    jmp arg_fail

.Lset_quiet:
    mov qword ptr [rip+quiet], 1
    inc r14
    jmp .Larg_loop

.Lopt_weights:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    lea rsi, [rip+sfx_s1]
    lea rdx, [rip+path1]
    call join_dir_suffix
    test eax, eax
    jz arg_fail
    mov rdi, [r13+r14*8]
    lea rsi, [rip+sfx_s2]
    lea rdx, [rip+path2]
    call join_dir_suffix
    test eax, eax
    jz arg_fail
    lea rax, [rip+path1]
    mov [rip+p_shard1], rax
    lea rax, [rip+path2]
    mov [rip+p_shard2], rax
    inc r14
    jmp .Larg_loop

.Lopt_shard1:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_shard1], rax
    inc r14
    jmp .Larg_loop

.Lopt_shard2:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_shard2], rax
    inc r14
    jmp .Larg_loop

.Lopt_q4:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_q4], rax
    mov qword ptr [rip+q4_mode], 1
    inc r14
    jmp .Larg_loop

.Lopt_layers:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    test eax, eax
    jz arg_fail
    cmp eax, 60
    ja arg_fail
    mov [rip+nlayers], rax
    inc r14
    jmp .Larg_loop

.Lopt_tokens:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_tokens], rax
    inc r14
    jmp .Larg_loop

.Lopt_maxtok:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    test eax, eax
    jz arg_fail
    cmp eax, MAX_GEN_CAP
    ja arg_fail
    mov [rip+max_tokens], rax
    mov qword ptr [rip+max_tok_set], 1
    inc r14
    jmp .Larg_loop

.Lopt_stopid:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    cmp eax, VOCAB
    jae arg_fail
    mov [rip+stop_id], rax
    inc r14
    jmp .Larg_loop

.Lopt_temp:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_nonneg_f32
    test eax, eax
    jz arg_fail
    mov eax, dword ptr [rip+scratch]
    mov dword ptr [rip+temp_f32], eax
    test eax, 0x7FFFFFFF            # non-zero positive IEEE-754 float32
    setnz al
    movzx eax, al
    mov [rip+temp_pos], rax
    inc r14
    jmp .Larg_loop

.Lopt_topk:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    test eax, eax
    jz arg_fail
    cmp eax, TOPK
    ja arg_fail
    mov [rip+top_k], rax
    inc r14
    jmp .Larg_loop

.Lopt_seed:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u64
    test edx, edx
    jz arg_fail
    mov [rip+prng_state], rax
    mov qword ptr [rip+seed_given], 1
    inc r14
    jmp .Larg_loop

.Lopt_vocab:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_vocab], rax
    inc r14
    jmp .Larg_loop

.Lopt_logitsin:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_logitsin], rax
    inc r14
    jmp .Larg_loop

.Lopt_threads:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    lea rsi, [rip+val_auto]
    call streq
    test eax, eax
    jnz .Lopt_threads_auto
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    test eax, eax
    jz arg_fail
    cmp eax, MAX_THREADS
    ja arg_fail
    mov [rip+nthreads], rax
    inc r14
    jmp .Larg_loop
.Lopt_threads_auto:
    call detect_online_cpus
    mov [rip+nthreads], rax
    inc r14
    jmp .Larg_loop

.Lopt_lowmem:
    mov qword ptr [rip+low_mem], 1
    inc r14
    jmp .Larg_loop

.Lopt_keep:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rdi, [r13+r14*8]
    call parse_u32
    test edx, edx
    jz arg_fail
    cmp eax, 65536
    ja arg_fail
    shl rax, 20
    mov [rip+keep_bytes], rax
    inc r14
    jmp .Larg_loop

.Lopt_nokv:
    mov qword ptr [rip+no_kv], 1
    inc r14
    jmp .Larg_loop

.Lopt_bench:
    mov qword ptr [rip+bench_mode], 1
    inc r14
    jmp .Larg_loop

.Lopt_out:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_out], rax
    inc r14
    jmp .Larg_loop

.Lopt_prompt:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_prompt], rax
    inc r14
    jmp .Larg_loop

.Lopt_system:
    inc r14
    cmp r14, r12
    jae arg_fail
    mov rax, [r13+r14*8]
    mov [rip+p_system], rax
    inc r14
    jmp .Larg_loop

.Lopt_chat:
    mov qword ptr [rip+chat_mode], 1
    inc r14
    jmp .Larg_loop

.Lopt_nothink:
    mov qword ptr [rip+no_think], 1
    inc r14
    jmp .Larg_loop

.Lopt_nobos:
    mov qword ptr [rip+no_bos], 1
    inc r14
    jmp .Larg_loop

.Lopt_enconly:
    mov qword ptr [rip+encode_only], 1
    inc r14
    jmp .Larg_loop

.Lopt_repl:
    mov qword ptr [rip+repl_mode], 1
    mov qword ptr [rip+chat_mode], 1
    inc r14
    jmp .Larg_loop

.Lopt_tracetok:
    mov qword ptr [rip+trace_tok], 1
    inc r14
    jmp .Larg_loop

.Larg_done:
    # Startup CPUID guard: fail cleanly (rc=72) instead of SIGILL if AVX2/FMA/F16C/OS_YMM missing
    call detect_isa
    mov rax, [rip+isa_flags]
    and rax, ISA_REQUIRED
    cmp rax, ISA_REQUIRED
    jne isa_fail

    # Seed PRNG via sys_getrandom if --temp > 0 and --seed not given
    cmp qword ptr [rip+temp_pos], 0
    je .Lprng_ready
    cmp qword ptr [rip+seed_given], 0
    jne .Lprng_fix_zero
    mov eax, SYS_GETRANDOM
    lea rdi, [rip+prng_state]
    mov esi, 8
    xor edx, edx
    syscall
    cmp rax, 8
    jne io_fail
.Lprng_fix_zero:
    cmp qword ptr [rip+prng_state], 0
    jne .Lprng_ready
    movabs rax, 0x9E3779B97F4A7C15
    mov [rip+prng_state], rax
.Lprng_ready:

    # Optional --vocab G4V1 binary table validation (strict bounds check upfront)
    mov rdi, [rip+p_vocab]
    test rdi, rdi
    jz .Lno_vocab
    call map_and_validate_vocab
.Lno_vocab:

    # Validate --prompt / --chat / --no-think / --system / --repl / --encode-only combinations
    cmp qword ptr [rip+p_prompt], 0
    je .Lchk_enconly
    cmp qword ptr [rip+p_tokens], 0
    jne arg_fail
    cmp qword ptr [rip+vocab_base], 0
    je arg_fail
.Lchk_enconly:
    cmp qword ptr [rip+encode_only], 0
    je .Lchk_repl_args
    cmp qword ptr [rip+p_prompt], 0
    je arg_fail
    cmp qword ptr [rip+vocab_base], 0
    je arg_fail
    cmp qword ptr [rip+repl_mode], 0
    jne arg_fail
    call encode_cli_prompt
    call emit_encoded_tokens
    xor edi, edi
    jmp exit
.Lchk_repl_args:
    cmp qword ptr [rip+p_system], 0
    je .Lchk_nothink_arg
    cmp qword ptr [rip+chat_mode], 0
    je arg_fail
.Lchk_nothink_arg:
    cmp qword ptr [rip+no_think], 0
    je .Lchk_repl_mode
    cmp qword ptr [rip+chat_mode], 0
    je arg_fail
.Lchk_repl_mode:
    cmp qword ptr [rip+repl_mode], 0
    je .Lchk_logitsin
    cmp qword ptr [rip+vocab_base], 0
    je arg_fail
    cmp qword ptr [rip+p_prompt], 0
    jne arg_fail
    cmp qword ptr [rip+p_tokens], 0
    jne arg_fail
    cmp qword ptr [rip+no_kv], 0
    jne arg_fail
    cmp qword ptr [rip+nlayers], 60
    jne arg_fail
    cmp qword ptr [rip+max_tok_set], 0
    jne .Lchk_logitsin
    mov qword ptr [rip+max_tokens], 128
.Lchk_logitsin:
    # Standalone --logits-in mode: validate raw FP32 logits file and run sampling/vocab loop directly
    mov rdi, [rip+p_logitsin]
    test rdi, rdi
    jnz run_logits_only

    cmp qword ptr [rip+q4_mode], 0
    je .Lchk_shard_src
    cmp qword ptr [rip+p_shard1], 0
    jne arg_fail
    cmp qword ptr [rip+p_shard2], 0
    jne arg_fail
    lea rax, [rip+q4_layer_table]
    mov [rip+p_table], rax
    movabs rax, Q4_EMBED_ENC
    mov [rip+embed_enc], rax
    movabs rax, Q4_FINAL_NORM_ENC
    mov [rip+final_norm_enc], rax
    jmp .Lsrc_ok
.Lchk_shard_src:
    cmp qword ptr [rip+p_shard1], 0
    je arg_fail
.Lsrc_ok:
    cmp qword ptr [rip+max_tokens], 1
    jbe .Lchk_tok_src
    cmp qword ptr [rip+nlayers], 60
    jne arg_fail
.Lchk_tok_src:
    cmp qword ptr [rip+repl_mode], 0
    jne .Ltokens_ready

    # Parse tokens early (--prompt via asm G4V1 encoder, --tokens CSV, or uint32 LE stdin)
    cmp qword ptr [rip+p_prompt], 0
    je .Lchk_csv_tok
    call encode_cli_prompt
    jmp .Ltokens_ready
.Lchk_csv_tok:
    mov rdi, [rip+p_tokens]
    test rdi, rdi
    jz .Lread_stdin_tokens
    call parse_tokens_csv
    jmp .Ltokens_ready

.Lread_stdin_tokens:
    xor ebx, ebx
.Lrd_tok:
    xor eax, eax                    # read(0, tokens + ebx, CTX_MAX*4+4 - ebx)
    xor edi, edi
    lea rsi, [rip+tokens]
    add rsi, rbx
    mov edx, CTX_MAX*4+4
    sub edx, ebx
    jz bad_tokens
    syscall
    cmp rax, -4
    je .Lrd_tok
    test rax, rax
    js bad_tokens
    jz .Lrd_tok_done
    add rbx, rax
    jmp .Lrd_tok
.Lrd_tok_done:
    test ebx, 3
    jnz bad_tokens
    shr ebx, 2
    jz bad_tokens
    cmp ebx, CTX_MAX
    ja bad_tokens
    mov [rip+ntok], rbx
    mov [rip+seq_len], rbx
    xor ecx, ecx
.Lchk_tok:
    lea rax, [rip+tokens]
    cmp dword ptr [rax+rcx*4], VOCAB
    jae bad_tokens
    inc ecx
    cmp rcx, [rip+ntok]
    jb .Lchk_tok

.Ltokens_ready:
    cmp qword ptr [rip+repl_mode], 0
    jne .Ltok_kv_ok
    cmp qword ptr [rip+no_kv], 0
    je .Ltok_kv_ok
    cmp qword ptr [rip+seq_len], TMAX
    ja bad_tokens
.Ltok_kv_ok:
    cmp qword ptr [rip+q4_mode], 0
    jne .Lmap_q4
    # Pre-compute exact required byte extents for layers 0..nlayers-1
    movabs rax, EMBED_END
    mov [rip+need_s1], rax
    mov qword ptr [rip+need_s2], 0
    xor r15d, r15d
.Lscan_ext:
    imul r12, r15, REC
    mov rax, [rip+p_table]
    add r12, rax
    mov rax, [r12+15*8]
    cmp rax, [rip+need_s1]
    jbe .Lscan_s2
    mov [rip+need_s1], rax
.Lscan_s2:
    mov rax, [r12+16*8]
    cmp rax, [rip+need_s2]
    jbe .Lscan_next
    mov [rip+need_s2], rax
.Lscan_next:
    inc r15
    cmp r15, [rip+nlayers]
    jb .Lscan_ext
    cmp qword ptr [rip+nlayers], 60
    jne .Lmap_shards
    movabs rax, FINAL_NEED_END
    cmp rax, [rip+need_s1]
    jbe .Lmap_shards
    mov [rip+need_s1], rax

.Lmap_shards:
    mov rdi, [rip+p_shard1]
    xor esi, esi                    # shard idx 0
    mov edx, S1_HEADER_LEN
    mov rcx, [rip+need_s1]
    call map_and_validate_shard

    mov rdi, [rip+p_shard2]
    cmp qword ptr [rip+need_s2], 0
    jne .Lneed_s2_map
    test rdi, rdi
    jz .Lshards_ok
.Lneed_s2_map:
    test rdi, rdi
    jz arg_fail
    mov esi, 1                      # shard idx 1
    mov edx, S2_HEADER_LEN
    mov rcx, [rip+need_s2]
    call map_and_validate_shard

    jmp .Lshards_ok

.Lmap_q4:
    mov rdi, [rip+p_q4]
    call map_and_validate_q4

.Lshards_ok:
    # --keep-mb: prefix must not inherit MADV_SEQUENTIAL drop-behind,
    # or the kernel evicts kept layers behind the read point each pass.
    cmp qword ptr [rip+keep_bytes], 0
    je .Lkeep_advice_done
    cmp qword ptr [rip+low_mem], 0
    jne .Lkeep_advice_done
    mov rdi, [rip+base]
    test rdi, rdi
    jz .Lkeep_advice_done
    mov rsi, [rip+keep_bytes]
    cmp rsi, [rip+size]
    jbe .Lkeep_len_ok
    mov rsi, [rip+size]
.Lkeep_len_ok:
    mov edx, MADV_NORMAL
    mov eax, SYS_MADVISE
    syscall
    cmp qword ptr [rip+q4_mode], 0
    je .Lkeep_advice_done
    mov rdi, [rip+base]
    movabs rax, Q4_EMBED_ENC
    add rdi, rax
    mov esi, VOCAB*3024
    mov edx, MADV_NORMAL
    mov eax, SYS_MADVISE
    syscall
.Lkeep_advice_done:
    # Spawn worker pool if --threads > 1
    call start_worker_pool
    # Record cold_start_us = (now_ns - start_ns) / 1000 right after ELF+CPUID+mmap+pool setup
    call now_ns
    mov [rip+t0_ns], rax
    sub rax, [rip+start_ns]
    jns .Lcs_pos
    xor eax, eax
.Lcs_pos:
    xor edx, edx
    mov rcx, 1000
    div rcx
    mov [rip+cold_us], rax
    # For autoregressive mode (--max-tokens > 1) with --out, open output file once for uint32 LE stream
    cmp qword ptr [rip+max_tokens], 1
    jbe .Lgen_init
    mov rdi, [rip+p_out]
    test rdi, rdi
    jz .Lgen_init
    mov eax, 2                      # open(p_out, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov esi, O_WR_CREATE
    mov edx, MODE_0644
    syscall
    test rax, rax
    js io_fail
    mov [rip+out_fd], rax

.Lgen_init:
    mov qword ptr [rip+gen_step], 0
    mov qword ptr [rip+turn_count], 0
    mov rax, [rip+seq_len]
    mov [rip+prompt_ntok], rax
    mov qword ptr [rip+pos_base], 0
    mov qword ptr [rip+kv_base], 0
    mov qword ptr [rip+kv_len], 0
    call rope_tables
    cmp qword ptr [rip+no_kv], 0
    jne .Lkv_alloc_skip
    cmp qword ptr [rip+repl_mode], 0
    jne .Lkv_alloc_do
    cmp qword ptr [rip+max_tokens], 1
    ja .Lkv_alloc_do
    cmp qword ptr [rip+seq_len], TMAX
    jbe .Lkv_alloc_skip
.Lkv_alloc_do:
    # Allocate anonymous 60-layer 512-ctx KV-cache (nlayers * 16 MiB, demand-paged) via sys_mmap
    mov rsi, [rip+nlayers]
    shl rsi, 24
    mov [rip+kv_len], rsi
    mov eax, 9                      # sys_mmap
    xor edi, edi
    mov edx, 3                      # PROT_READ | PROT_WRITE
    mov r10d, 0x22                  # MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    syscall
    test rax, rax
    js io_fail
    mov [rip+kv_base], rax
.Lkv_alloc_skip:
    cmp qword ptr [rip+repl_mode], 0
    jne .Lrepl_turn
    call now_ns
    mov [rip+step_t0_ns], rax
    jmp .Lgen_loop

.Lrepl_turn:
    SAY 2, m_rprompt
    call read_repl_line             # -> rax = len (-1 on EOF)
    test rax, rax
    js .Lgen_close
    jz .Lrepl_turn
    mov r14, rax                    # save line len
    lea rdi, [rip+prompt_buf]
    lea rsi, [rip+cmd_quit]
    call streq
    test eax, eax
    jnz .Lgen_close
    lea rdi, [rip+prompt_buf]
    lea rsi, [rip+cmd_exit]
    call streq
    test eax, eax
    jnz .Lgen_close
    lea rdi, [rip+prompt_buf]
    lea rsi, [rip+cmd_reset]
    call streq
    test eax, eax
    jz .Lrepl_encode
    mov qword ptr [rip+seq_len], 0
    mov qword ptr [rip+pos_base], 0
    mov qword ptr [rip+turn_count], 0
    SAY 2, m_rreset
    jmp .Lrepl_turn
.Lrepl_encode:
    mov rbx, [rip+seq_len]          # save old seq_len for rollback if overflow
    lea rsi, [rip+prompt_buf]
    mov rdx, r14
    call encode_chat_turn
    test eax, eax
    jnz .Lrepl_start
    # Context full: reset KV-cache and retry fresh turn from position 0
    mov qword ptr [rip+seq_len], 0
    mov qword ptr [rip+pos_base], 0
    mov qword ptr [rip+turn_count], 0
    SAY 2, m_rreset
    lea rsi, [rip+prompt_buf]
    mov rdx, r14
    call encode_chat_turn
    test eax, eax
    jnz .Lrepl_start
    mov qword ptr [rip+seq_len], 0
    mov qword ptr [rip+pos_base], 0
    SAY 2, m_rtoobig
    jmp .Lrepl_turn
.Lrepl_start:
    mov qword ptr [rip+gen_step], 0
    call now_ns
    mov [rip+step_t0_ns], rax

.Lgen_loop:
    # Chunked prefill / incremental decode: process min(seq_len - pos_base, TMAX) tokens
    mov rax, [rip+seq_len]
    sub rax, [rip+pos_base]
    cmp rax, TMAX
    jbe .Lchunk_ok
    mov eax, TMAX
.Lchunk_ok:
    mov [rip+ntok], rax
    # ---- embeddings ----
    LOG m_embed
    xor r13d, r13d
.Lemb:
    mov rax, [rip+pos_base]
    add rax, r13
    lea rcx, [rip+tokens]
    mov eax, [rcx+rax*4]
    cmp qword ptr [rip+q4_mode], 0
    jne .Lemb_q4
    imul rax, rax, H*2
    mov r14, rax
    mov rax, [rip+embed_enc]
    call decode
    lea rsi, [rax+r14]
    imul rdi, r13, H*4
    lea rcx, [rip+x]
    add rdi, rcx
    mov ecx, H
    call bf16_to_f32
    jmp .Lemb_scale
.Lemb_q4:
    imul rax, rax, 3024
    mov r14, rax
    mov rax, [rip+embed_enc]
    call decode
    lea rsi, [rax+r14]
    imul rdi, r13, H*4
    lea rcx, [rip+x]
    add rdi, rcx
    mov ecx, 84
    call dequant_q4_row
.Lemb_scale:
    imul rdi, r13, H*4
    lea rcx, [rip+x]
    add rdi, rcx
    vbroadcastss ymm1, [rip+f_embscale]
    mov ecx, H
    call scale_vec
    inc r13
    cmp r13, [rip+ntok]
    jb .Lemb

    # ---- static 60-layer dispatch loop ----
    # Async prefetch Layer 0 before entering the loop (overlaps embedding/setup)
    cmp qword ptr [rip+nlayers], 0
    je .Llayer_loop_end
    mov rdi, [rip+p_table]
    call maybe_prefetch_layer
    xor r15d, r15d
.Llayer_loop:
    imul r12, r15, REC
    mov rax, [rip+p_table]
    add r12, rax
    # Async layer-ahead prefetch: madvise(MADV_WILLNEED) on layer L+1 while computing layer L
    lea rax, [r15+1]
    cmp rax, [rip+nlayers]
    jae .Lchk_head_prefetch
    lea rdi, [r12+REC]
    call maybe_prefetch_layer
    jmp .Lrun_layer
.Lchk_head_prefetch:
    cmp qword ptr [rip+nlayers], 60
    jne .Lrun_layer
    cmp qword ptr [rip+q4_mode], 0
    je .Lrun_layer
    cmp qword ptr [rip+gen_step], 0
    je .Ldo_head_prefetch
    cmp qword ptr [rip+low_mem], 0
    jne .Ldo_head_prefetch
    cmp qword ptr [rip+keep_bytes], 0
    jne .Lrun_layer
.Ldo_head_prefetch:
    mov rdi, [rip+base]
    mov rcx, [rip+size]
    movabs rax, Q4_EMBED_ENC
    mov rdx, rax
    add rdx, VOCAB*3024
    call madvise_willneed_span
.Lrun_layer:
    call layer
    cmp qword ptr [rip+low_mem], 0
    jne .Llayer_release
    cmp qword ptr [rip+keep_bytes], 0
    je .Llayer_next
    mov rax, [r12+15*8]             # layer end offset in source file
    cmp rax, [rip+keep_bytes]
    jbe .Llayer_next                # inside keep budget: stay resident
.Llayer_release:
    call release_layer_pages
.Llayer_next:
    inc r15
    cmp r15, [rip+nlayers]
    jb .Llayer_loop
.Llayer_loop_end:
    # Advance pos_base past this processed chunk; if more prompt tokens remain, prefill next chunk
    mov rax, [rip+pos_base]
    add rax, [rip+ntok]
    mov [rip+pos_base], rax
    cmp rax, [rip+seq_len]
    jb .Lgen_loop

    cmp qword ptr [rip+nlayers], 60
    je .Lhead

    # Partial run (< 60 layers): write hidden state to --out, or stdout when not in --bench mode
    cmp qword ptr [rip+p_out], 0
    jne .Lemit_partial
    cmp qword ptr [rip+bench_mode], 0
    jne .Lafter_run
.Lemit_partial:
    lea rsi, [rip+x]
    imul rdx, [rip+ntok], H*4
    call emit_output
    jmp .Lafter_run

.Lhead:
    LOG m_head
    imul rsi, [rip+ntok], H*4
    sub rsi, H*4
    lea rax, [rip+x]
    add rsi, rax
    lea rdi, [rip+hbuf]
    mov rax, [rip+final_norm_enc]
    call decode
    mov rdx, rax
    mov ecx, H
    mov r8d, 1
    call rmsnorm_rows
    cmp qword ptr [rip+q4_mode], 0
    je .Lhead_no_prep
    lea rsi, [rip+hbuf]
    mov ecx, H
    mov edx, 1
    call prep_q4_x
.Lhead_no_prep:
    mov rax, [rip+embed_enc]
    call decode
    cmp qword ptr [rip+nthreads], 1
    ja .Lhead_mt
    mov r12, rax
    lea r14, [rip+row]
    xor ebx, ebx
    mov r15d, VOCAB
    call head_range_compute
    jmp .Lhead_done
.Lhead_mt:
    mov [rip+job_W], rax
    mov qword ptr [rip+job_op], 2
    mov dword ptr [rip+job_done], 0
    lock add dword ptr [rip+job_gen], 1
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_gen]
    mov esi, FUTEX_WAKE_P
    mov edx, 0x7FFFFFFF
    syscall
    xor r12d, r12d                  # tid = 0
    lea r13, [rip+row]
    call head_worker_slice
    call wait_workers_done
.Lhead_done:

    # Select token: greedy argmax when --temp == 0, else top-K weighted softmax sample
    mov rcx, VOCAB
    call select_token_from_logits   # -> r13 = chosen token id

    # Stop immediately on --stop-id (and in --chat/--repl mode on <turn|>=106 or <eos>=1)
    cmp r13, [rip+stop_id]
    je .Lturn_stop_clean
    cmp qword ptr [rip+chat_mode], 0
    je .Lchk_trace
    cmp r13, TOK_TURN_CLOSE
    je .Lturn_stop_clean
    cmp r13, TOK_EOS
    je .Lturn_stop_clean
.Lchk_trace:
    cmp qword ptr [rip+trace_tok], 0
    je .Lemit_chosen
    call now_ns
    mov rbx, rax
    sub rax, [rip+step_t0_ns]
    jns .Ltr_pos
    xor eax, eax
.Ltr_pos:
    mov [rip+step_t0_ns], rbx
    xor edx, edx
    mov rcx, 1000000
    div rcx
    mov r14, rax                    # step_ms
    SAY 2, m_tr1
    mov rax, [rip+gen_step]
    inc rax
    mov edi, 2
    call write_num_fd
    SAY 2, m_tr2
    mov rax, r13
    mov edi, 2
    call write_num_fd
    SAY 2, m_tr3
    mov rax, r14
    mov edi, 2
    call write_num_fd
    SAY 2, m_tr4
.Lemit_chosen:
    # Emit decoded UTF-8 token via --vocab if loaded, else next_token_id=<id>\n
    mov rax, r13
    call emit_token_output

    cmp qword ptr [rip+max_tokens], 1
    ja .Lgen_multi
    cmp qword ptr [rip+repl_mode], 0
    jne .Lgen_multi

    # Single-step mode: optionally save full logits to --out file
    mov qword ptr [rip+gen_step], 1
    cmp qword ptr [rip+p_out], 0
    je .Lafter_run
    lea rsi, [rip+logits]
    mov edx, VOCAB*4
    call emit_output
    jmp .Lafter_run

.Lgen_multi:
    # Optional binary uint32 LE token stream to --out file
    mov rdi, [rip+out_fd]
    test rdi, rdi
    js .Lgen_advance
    mov dword ptr [rip+scratch], r13d
    lea rsi, [rip+scratch]
    mov edx, 4
    call write_fd

.Lgen_advance:
    mov rax, [rip+gen_step]
    inc rax
    mov [rip+gen_step], rax
    cmp rax, [rip+max_tokens]
    jae .Lturn_stop_emitted

    cmp qword ptr [rip+kv_base], 0
    je .Ladv_nokv
    # KV-cache path: append predicted token up to CTX_MAX (512)
    mov rcx, [rip+seq_len]
    cmp rcx, CTX_MAX
    jae .Lturn_stop_clean
    lea rax, [rip+tokens]
    mov [rax+rcx*4], r13d
    inc rcx
    mov [rip+seq_len], rcx
    jmp .Lgen_loop

.Ladv_nokv:
    # --no-kv-cache path: recompute full TMAX=32 window (slide by 1 if at TMAX)
    mov rcx, [rip+seq_len]
    cmp rcx, TMAX
    jae .Lslide_ctx
    lea rax, [rip+tokens]
    mov [rax+rcx*4], r13d
    inc rcx
    mov [rip+seq_len], rcx
    mov qword ptr [rip+pos_base], 0
    jmp .Lgen_loop

.Lslide_ctx:
    lea rdi, [rip+tokens]
    lea rsi, [rip+tokens+4]
    mov ecx, TMAX - 1
    rep movsd
    mov [rip+tokens+(TMAX-1)*4], r13d
    mov qword ptr [rip+seq_len], TMAX
    mov qword ptr [rip+pos_base], 0
    jmp .Lgen_loop

.Lturn_stop_emitted:
    # Last token r13 was emitted on max_tokens boundary; append it to REPL KV context
    cmp qword ptr [rip+repl_mode], 0
    je .Lgen_close
    mov eax, r13d
    call append_token_id
.Lturn_stop_clean:
    cmp qword ptr [rip+repl_mode], 0
    je .Lgen_close
    SAY 1, m_nl
    mov eax, TOK_TURN_CLOSE
    call append_token_id
    mov eax, TOK_NL
    call append_token_id
    inc qword ptr [rip+turn_count]
    jmp .Lrepl_turn

.Lgen_close:
    mov rdi, [rip+out_fd]
    test rdi, rdi
    js .Lafter_run
    mov eax, 3                      # close(out_fd)
    syscall

.Lafter_run:
    mov rdi, [rip+kv_base]
    test rdi, rdi
    jz .Lno_kv_unmap
    mov rsi, [rip+kv_len]
    mov eax, SYS_MUNMAP
    syscall
    mov qword ptr [rip+kv_base], 0
.Lno_kv_unmap:
    call stop_worker_pool
    cmp qword ptr [rip+bench_mode], 0
    je .Ldone_ok
    call emit_bench_report
.Ldone_ok:
    xor edi, edi
    jmp exit

show_help:
    SAY 1, m_usage
    xor edi, edi
    jmp exit
show_info:
    call detect_isa
    SAY 1, m_info1
    mov eax, SYS_STAT
    lea rdi, [rip+p_self_exe]
    lea rsi, [rip+statb]
    syscall
    xor edx, edx
    test rax, rax
    jnz .Lsi_num
    mov rdx, [rip+statb+STAT_SIZE_OFF]
.Lsi_num:
    mov edi, 1
    mov rax, rdx
    call write_num_fd
    SAY 1, m_info2
    mov rax, [rip+isa_flags]
    shr rax, 1
    and eax, 1
    mov edi, 1
    call write_num_fd
    SAY 1, m_det_fma
    mov rax, [rip+isa_flags]
    shr rax, 2
    and eax, 1
    mov edi, 1
    call write_num_fd
    SAY 1, m_det_f16
    mov rax, [rip+isa_flags]
    shr rax, 3
    and eax, 1
    mov edi, 1
    call write_num_fd
    SAY 1, m_det_ymm
    mov rax, [rip+isa_flags]
    shr rax, 4
    and eax, 1
    mov edi, 1
    call write_num_fd
    SAY 1, m_info3
    xor edi, edi
    jmp exit
isa_fail:
    SAY 2, m_noisa
    mov edi, 72
    jmp exit
arg_fail:
    SAY 2, m_argerr
    SAY 2, m_usage
    mov edi, 64
    jmp exit
bad_tokens:
    SAY 2, m_tok
    mov edi, 65
    jmp exit
bad_format:
    SAY 2, m_badfmt
    mov edi, 74
    jmp exit
io_fail:
    call stop_worker_pool
    SAY 2, m_io
    mov edi, 74
exit:
    mov eax, SYS_EXIT_GRP
    syscall

# ---- standalone --logits-in sampling & vocab driver ----
run_logits_only:
    # Open, fstat, validate (regular file, 4..VOCAB*4 bytes, multiple of 4), read into logits[]
    mov eax, 2
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js io_fail
    mov rbx, rax
    mov eax, 5
    mov rdi, rbx
    lea rsi, [rip+statb]
    syscall
    test rax, rax
    jnz .Lmap_close_io
    mov eax, dword ptr [rip+statb+STAT_MODE_OFF]
    and eax, S_IFMT
    cmp eax, S_IFREG
    jne .Lmap_close_bad
    mov r15, [rip+statb+STAT_SIZE_OFF]
    test r15, r15
    jz .Lmap_close_bad
    test r15, 3
    jnz .Lmap_close_bad
    cmp r15, VOCAB*4
    ja .Lmap_close_bad
    mov r14, r15
    shr r14, 2                      # logits_cnt
    mov [rip+logits_cnt], r14
    xor r12d, r12d
.Lrd_log:
    xor eax, eax
    mov rdi, rbx
    lea rsi, [rip+logits]
    add rsi, r12
    mov rdx, r15
    sub rdx, r12
    syscall
    cmp rax, -4
    je .Lrd_log
    test rax, rax
    jle .Lmap_close_io
    add r12, rax
    cmp r12, r15
    jb .Lrd_log
    mov eax, 3
    mov rdi, rbx
    syscall

    # Optional --out file for uint32 LE token stream when --max-tokens > 1
    cmp qword ptr [rip+max_tokens], 1
    jbe .Llo_timing
    mov rdi, [rip+p_out]
    test rdi, rdi
    jz .Llo_timing
    mov eax, 2
    mov esi, O_WR_CREATE
    mov edx, MODE_0644
    syscall
    test rax, rax
    js io_fail
    mov [rip+out_fd], rax

.Llo_timing:
    call now_ns
    mov [rip+t0_ns], rax
    sub rax, [rip+start_ns]
    jns .Llo_cs_pos
    xor eax, eax
.Llo_cs_pos:
    xor edx, edx
    mov rcx, 1000
    div rcx
    mov [rip+cold_us], rax
.Llo_loop_init:
    mov qword ptr [rip+gen_step], 0
.Llo_loop:
    mov rcx, [rip+logits_cnt]
    call select_token_from_logits   # -> r13
    cmp r13, [rip+stop_id]
    je .Lgen_close
    mov rax, r13
    call emit_token_output
    mov rdi, [rip+out_fd]
    test rdi, rdi
    js .Llo_next
    mov dword ptr [rip+scratch], r13d
    lea rsi, [rip+scratch]
    mov edx, 4
    call write_fd
.Llo_next:
    mov rax, [rip+gen_step]
    inc rax
    mov [rip+gen_step], rax
    cmp rax, [rip+max_tokens]
    jb .Llo_loop
    jmp .Lgen_close

# ---- strict G4V1 binary vocab loader: sys_open + sys_fstat + sys_mmap + full table bounds check ----
map_and_validate_vocab:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov eax, 2
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js io_fail
    mov rbx, rax
    mov eax, 5
    mov rdi, rbx
    lea rsi, [rip+statb]
    syscall
    test rax, rax
    jnz .Lmap_close_io
    mov eax, dword ptr [rip+statb+STAT_MODE_OFF]
    and eax, S_IFMT
    cmp eax, S_IFREG
    jne .Lmap_close_bad
    mov r15, [rip+statb+STAT_SIZE_OFF]
    cmp r15, 16
    jb .Lmap_close_bad
    mov eax, 9                      # mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor edi, edi
    mov rsi, r15
    mov edx, 1
    mov r10d, 2
    mov r8, rbx
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja .Lmap_close_io
    push rax
    mov eax, 3
    mov rdi, rbx
    syscall
    pop r12                         # r12 = vocab_base

    # Header: magic="G4V1", version=1, 1 <= vocab_size <= VOCAB_MAX_ENT, 16 + 8*N + string_bytes <= file_size
    cmp dword ptr [r12+0], VOCAB_MAGIC
    jne bad_format
    cmp dword ptr [r12+4], VOCAB_VER
    jne bad_format
    mov r13d, dword ptr [r12+8]     # r13 = vocab_size (zero-extended)
    test r13, r13
    jz bad_format
    cmp r13, VOCAB_MAX_ENT
    ja bad_format
    mov r14d, dword ptr [r12+12]    # r14 = string_bytes (zero-extended)
    lea rax, [r13*8+16]             # pool offset from file start
    mov rdx, rax
    add rdx, r14
    jc bad_format
    cmp rdx, r15
    ja bad_format

    # Strict bounds scan over every (off, len) index entry
    lea rsi, [r12+16]
    xor ecx, ecx
.Lv_scan:
    mov edi, dword ptr [rsi+rcx*8]      # off
    mov edx, dword ptr [rsi+rcx*8+4]    # len
    cmp rdi, r14
    ja bad_format
    mov r8, r14
    sub r8, rdi
    cmp rdx, r8
    ja bad_format
    inc rcx
    cmp rcx, r13
    jb .Lv_scan

    mov [rip+vocab_base], r12
    add rax, r12
    mov [rip+vocab_pool], rax
    mov [rip+vocab_cnt], r13
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# emit_token_output(rax=token_id): writes UTF-8 slice if --vocab loaded, else next_token_id=<id>\n
emit_token_output:
    push rbx
    mov rbx, rax
    mov rdx, [rip+vocab_base]
    test rdx, rdx
    jz .Let_fallback
    cmp rbx, [rip+vocab_cnt]
    jae .Let_fallback
    mov eax, dword ptr [rdx+16+rbx*8]       # off
    mov edx, dword ptr [rdx+16+rbx*8+4]     # len
    test rdx, rdx
    jz .Let_done
    mov rsi, [rip+vocab_pool]
    add rsi, rax
    mov edi, 1
    call write_fd
    jmp .Let_done
.Let_fallback:
    SAY 1, m_next
    mov edi, 1
    mov rax, rbx
    call write_num_fd
    SAY 1, m_nl
.Let_done:
    pop rbx
    ret

# xorshift64star() -> rax (64-bit pseudo-random)
xorshift64star:
    mov rax, [rip+prng_state]
    mov rdx, rax
    shr rdx, 12
    xor rax, rdx
    mov rdx, rax
    shl rdx, 25
    xor rax, rdx
    mov rdx, rax
    shr rdx, 27
    xor rax, rdx
    mov [rip+prng_state], rax
    movabs rdx, 0x2545F4914F6CDD1D
    mul rdx
    ret

# select_token_from_logits(rcx=count) -> r13 = selected token id
# When temp_pos == 0: exact greedy argmax over logits[0..count-1].
# When temp_pos != 0: top-K (K = min(TOPK, count)) exp((logit - max_logit)/temp) weighted sample via xorshift64*.
select_token_from_logits:
    push rbx
    push r12
    push r14
    push r15
    mov r12, rcx                    # count

    # Always find argmax (r13) and max_logit (xmm6)
    lea rsi, [rip+logits]
    xor r13d, r13d
    vmovss xmm6, [rsi]
    mov ecx, 1
.Lsm_am:
    cmp rcx, r12
    jae .Lsm_am_done
    vmovss xmm0, [rsi+rcx*4]
    vucomiss xmm0, xmm6
    jbe .Lsm_am_next
    vmovaps xmm6, xmm0
    mov r13, rcx
.Lsm_am_next:
    inc rcx
    jmp .Lsm_am
.Lsm_am_done:
    cmp qword ptr [rip+temp_pos], 0
    je .Lsm_ret

    # K = min(top_k, count) in r15
    mov r15, [rip+top_k]
    cmp r12, r15
    jae .Lsm_k_ok
    mov r15, r12
.Lsm_k_ok:
    # Initialize topk_val[0..K-1] = -inf, topk_id = 0
    vmovss xmm7, [rip+f_ninf]       # current min in top-K
    xor r14d, r14d                  # min_slot = 0
    xor ecx, ecx
.Lsm_init:
    lea rax, [rip+topk_val]
    vmovss [rax+rcx*4], xmm7
    lea rax, [rip+topk_id]
    mov dword ptr [rax+rcx*4], 0
    inc rcx
    cmp rcx, r15
    jb .Lsm_init

    # Scan logits[0..count-1] to populate top-K candidates
    xor rbx, rbx
.Lsm_scan:
    cmp rbx, r12
    jae .Lsm_exp
    vmovss xmm0, [rsi+rbx*4]
    vucomiss xmm0, xmm7
    jbe .Lsm_scan_next
    lea rax, [rip+topk_val]
    vmovss [rax+r14*4], xmm0
    lea rdx, [rip+topk_id]
    mov dword ptr [rdx+r14*4], ebx
    # Recompute min_slot (r14) and min_val (xmm7) across 0..K-1
    vmovss xmm7, [rax]
    xor r14d, r14d
    mov ecx, 1
.Lsm_remin:
    cmp rcx, r15
    jae .Lsm_scan_next
    vmovss xmm1, [rax+rcx*4]
    vucomiss xmm7, xmm1
    jbe .Lsm_remin_next
    vmovaps xmm7, xmm1
    mov r14, rcx
.Lsm_remin_next:
    inc rcx
    jmp .Lsm_remin
.Lsm_scan_next:
    inc rbx
    jmp .Lsm_scan

.Lsm_exp:
    # Compute w[i] = exp((topk_val[i] - max_logit) / temp) in x87 double and sum
    fldz                            # st0 = sum = 0.0
    xor ecx, ecx
.Lsm_ew:
    lea rax, [rip+topk_val]
    vmovss xmm0, [rax+rcx*4]
    vsubss xmm0, xmm0, xmm6
    vdivss xmm0, xmm0, [rip+temp_f32]
    vmovss [rip+scratch], xmm0
    fld dword ptr [rip+scratch]
    call x87_exp                    # st0 = w[i], st1 = sum
    lea rax, [rip+topk_w]
    fst qword ptr [rax+rcx*8]
    faddp                           # st0 = sum + w[i]
    inc rcx
    cmp rcx, r15
    jb .Lsm_ew

    # Draw uniform u in [0, sum) using xorshift64* (53-bit double precision)
    call xorshift64star
    shr rax, 11
    mov [rip+scratch], rax
    fild qword ptr [rip+scratch]
    fmul qword ptr [rip+k_inv_2p53] # st0 = u01, st1 = sum
    fmulp                           # st0 = target = u01 * sum
    fstp qword ptr [rip+scratch]

    # Cumulative walk across topk_w[0..K-1]
    fldz                            # st0 = acc = 0.0
    xor ecx, ecx
.Lsm_pick:
    lea rax, [rip+topk_w]
    fadd qword ptr [rax+rcx*8]
    fld qword ptr [rip+scratch]     # st0 = target, st1 = acc
    fcomip st(0), st(1)             # flags from target vs acc
    jbe .Lsm_picked                 # target <= acc -> pick slot rcx
    inc rcx
    cmp rcx, r15
    jb .Lsm_pick
    lea rcx, [r15-1]
.Lsm_picked:
    fstp st(0)                      # pop acc
    lea rax, [rip+topk_id]
    mov r13d, dword ptr [rax+rcx*4]
.Lsm_ret:
    pop r15
    pop r14
    pop r12
    pop rbx
    ret

# parse_u64(rdi=str) -> rax=val, edx=1 ok / 0 fail
parse_u64:
    xor eax, eax
    xor ecx, ecx
    xor edx, edx
    movzx r8d, byte ptr [rdi]
    test r8d, r8d
    jz .Lp64_ret
.Lp64_loop:
    movzx r8d, byte ptr [rdi+rcx]
    test r8d, r8d
    jz .Lp64_ok
    sub r8d, '0'
    cmp r8d, 9
    ja .Lp64_ret
    mov r9, 10
    mul r9                          # rdx:rax = rax * 10
    test rdx, rdx
    jnz .Lp64_fail
    add rax, r8
    jc .Lp64_fail
    inc ecx
    jmp .Lp64_loop
.Lp64_ok:
    mov edx, 1
    ret
.Lp64_fail:
    xor edx, edx
.Lp64_ret:
    ret

# parse_nonneg_f32(rdi=str) -> xmm0=val, eax=1 ok / 0 fail
parse_nonneg_f32:
    xor ecx, ecx                    # seen_digits
    xor r8d, r8d                    # seen_dot
    fldz                            # st0 = val = 0.0
    fld1                            # st0 = scale = 1.0, st1 = val
    mov dword ptr [rip+scratch+8], 10
.Lpf_loop:
    movzx edx, byte ptr [rdi]
    test edx, edx
    jz .Lpf_done
    cmp edx, '.'
    je .Lpf_dot
    sub edx, '0'
    cmp edx, 9
    ja .Lpf_fail
    inc ecx
    mov [rip+scratch], edx
    test r8d, r8d
    jnz .Lpf_frac
    # integer digit: val = val * 10 + d
    fxch                            # st0 = val, st1 = scale
    fimul dword ptr [rip+scratch+8]
    fiadd dword ptr [rip+scratch]
    fxch                            # st0 = scale, st1 = val
    inc rdi
    jmp .Lpf_loop
.Lpf_frac:
    # fractional digit: scale /= 10; val += d * scale
    fidiv dword ptr [rip+scratch+8]
    fild dword ptr [rip+scratch]
    fmul st(0), st(1)               # st0 = d * scale, st1 = scale, st2 = val
    faddp st(2), st(0)              # st0 = scale, st1 = val + d * scale
    inc rdi
    jmp .Lpf_loop
.Lpf_dot:
    test r8d, r8d
    jnz .Lpf_fail
    mov r8d, 1
    inc rdi
    jmp .Lpf_loop
.Lpf_done:
    fstp st(0)                      # pop scale -> st0 = val
    test ecx, ecx
    jz .Lpf_fail1
    fstp dword ptr [rip+scratch]
    mov eax, 1
    ret
.Lpf_fail:
    fstp st(0)
.Lpf_fail1:
    fstp st(0)
    xor eax, eax
    ret

# ---- strict weight-file loader: sys_open + sys_fstat + sys_mmap + safetensors header check ----
# map_and_validate_shard(rdi=path, esi=idx 0|1, edx=expected_hdr_len, rcx=min_bytes)

# ---- strict Q4 loader: sys_open + sys_fstat + sys_mmap + G4Q1 header and
# layer-record check against the compiled q4_layer_table ----
map_and_validate_q4:
    push rbx
    push r12
    push r13
    mov eax, 2                      # open(path, O_RDONLY, 0)
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js io_fail
    mov rbx, rax                    # fd
    mov eax, 5                      # fstat(fd, &statb)
    mov rdi, rbx
    lea rsi, [rip+statb]
    syscall
    test rax, rax
    jnz .Lmap_close_io
    mov eax, dword ptr [rip+statb+STAT_MODE_OFF]
    and eax, S_IFMT
    cmp eax, S_IFREG
    jne .Lmap_close_bad
    mov r12, [rip+statb+STAT_SIZE_OFF]
    movabs rax, Q4_FILE_BYTES
    cmp r12, rax
    jne .Lmap_close_bad
    mov eax, 9                      # mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    xor edi, edi
    mov rsi, r12
    mov edx, 1
    mov r10d, 2
    mov r8, rbx
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja .Lmap_close_io
    push rax
    mov eax, 3
    mov rdi, rbx
    syscall
    pop rax
    mov r13, rax                    # base
    cmp dword ptr [r13+0], 0x31513447 # "G4Q1"
    jne bad_format
    cmp dword ptr [r13+4], 1
    jne bad_format
    cmp dword ptr [r13+8], 4096
    jne bad_format
    cmp dword ptr [r13+12], 64
    jne bad_format
    cmp dword ptr [r13+16], 60
    jne bad_format
    cmp dword ptr [r13+20], H
    jne bad_format
    movabs rax, Q4_EMBED_ENC
    cmp [r13+24], rax
    jne bad_format
    cmp qword ptr [r13+32], VOCAB*3024
    jne bad_format
    movabs rax, Q4_FINAL_NORM_ENC
    cmp [r13+40], rax
    jne bad_format
    movabs rax, Q4_FILE_BYTES
    cmp [r13+48], rax
    jne bad_format
    lea r9, [r13+56]                # header layer records
    lea r10, [rip+q4_layer_table]
    xor r8d, r8d
.Lq4_chk:
    mov rax, [r9+0]
    cmp rax, [r10+17*8]
    jne bad_format
    mov rax, [r10+15*8]
    sub rax, [r10+17*8]
    cmp rax, [r9+8]
    jne bad_format
    mov rax, [r9+16]
    and eax, 1
    cmp rax, [r10+0]
    jne bad_format
    mov rax, [r9+16]
    and eax, 2
    cmp qword ptr [r10+8*8], 0
    je .Lq4_chk_nov
    cmp eax, 2
    jne bad_format
    jmp .Lq4_chk_next
.Lq4_chk_nov:
    test eax, eax
    jnz bad_format
.Lq4_chk_next:
    add r9, 24
    add r10, REC
    inc r8
    cmp r8, 60
    jb .Lq4_chk
    mov [rip+base], r13
    mov qword ptr [rip+base+8], 0
    mov [rip+size], r12
    mov qword ptr [rip+size+8], 0
    mov rdi, r13
    mov rsi, r12
    mov edx, MADV_SEQ
    mov eax, SYS_MADVISE
    syscall
    pop r13
    pop r12
    pop rbx
    ret

map_and_validate_shard:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d, esi                   # shard index
    mov r13d, edx                   # expected header_len
    mov r14, rcx                    # required min_bytes

    mov eax, 2                      # open(path, O_RDONLY, 0)
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js io_fail
    mov rbx, rax                    # fd

    mov eax, 5                      # fstat(fd, &statb)
    mov rdi, rbx
    lea rsi, [rip+statb]
    syscall
    test rax, rax
    jnz .Lmap_close_io

    # Must be a regular file
    mov eax, dword ptr [rip+statb+STAT_MODE_OFF]
    and eax, S_IFMT
    cmp eax, S_IFREG
    jne .Lmap_close_bad

    # Must be >= 16 bytes and >= required min_bytes
    mov r15, [rip+statb+STAT_SIZE_OFF]
    cmp r15, 16
    jb .Lmap_close_bad
    cmp r15, r14
    jb .Lmap_close_bad

    # mmap(0, size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov eax, 9
    xor edi, edi
    mov rsi, r15
    mov edx, 1
    mov r10d, 2
    mov r8, rbx
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja .Lmap_close_io

    # Close fd immediately after mmap
    push rax
    mov eax, 3
    mov rdi, rbx
    syscall
    pop rax

    # Validate safetensors header_len == expected, 8 + header_len <= size, JSON '{' ... '}'
    mov rdx, [rax]
    cmp rdx, r13
    jne bad_format
    lea rcx, [rdx+8]
    cmp rcx, r15
    ja bad_format
    cmp byte ptr [rax+8], '{'
    jne bad_format
    dec rcx                         # last byte index of header JSON
.Ltrim_sp:
    cmp rcx, 8
    jbe bad_format
    cmp byte ptr [rax+rcx], ' '
    jne .Lchk_rbrace
    dec rcx
    jmp .Ltrim_sp
.Lchk_rbrace:
    cmp byte ptr [rax+rcx], '}'
    jne bad_format

    lea rdx, [rip+base]
    mov [rdx+r12*8], rax
    lea rdx, [rip+size]
    mov [rdx+r12*8], r15

    # Hint kernel for sequential shard streaming: madvise(base, size, MADV_SEQUENTIAL)
    mov rdi, rax
    mov rsi, r15
    mov edx, MADV_SEQ
    mov eax, SYS_MADVISE
    syscall

    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# maybe_prefetch_layer(rdi = layer_table record): async MADV_WILLNEED unless already kept resident
maybe_prefetch_layer:
    cmp qword ptr [rip+gen_step], 0
    je .Lmpl_do
    cmp qword ptr [rip+low_mem], 0
    jne .Lmpl_do
    cmp qword ptr [rip+keep_bytes], 0
    je .Lmpl_do
    mov rax, [rdi+15*8]             # shard 0 end offset
    cmp rax, [rip+keep_bytes]
    ja .Lmpl_do
    cmp qword ptr [rdi+16*8], 0     # if shard 1 present, still prefetch shard 1
    je .Lmpl_ret
.Lmpl_do:
    push rbx
    mov rbx, rdi
    # Shard 0 span: start=[rbx+17*8], end=[rbx+15*8]
    mov rdi, [rip+base]
    mov rcx, [rip+size]
    mov rax, [rbx+17*8]
    mov rdx, [rbx+15*8]
    call madvise_willneed_span
    # Shard 1 span: start=[rbx+18*8], end=[rbx+16*8]
    mov rdi, [rip+base+8]
    mov rcx, [rip+size+8]
    mov rax, [rbx+18*8]
    mov rdx, [rbx+16*8]
    call madvise_willneed_span
    pop rbx
.Lmpl_ret:
    ret

# madvise_willneed_span(rdi=base, rcx=map_size, rax=start_off, rdx=end_off)
madvise_willneed_span:
    test rdi, rdi
    jz .Lmwn_ret
    cmp rdx, rax
    jbe .Lmwn_ret
    and rax, -4096                  # round start DOWN to 4096-byte page boundary
    add rdx, 4095                   # round end UP to 4096-byte page boundary
    and rdx, -4096
    cmp rdx, rcx
    jbe .Lmwn_len
    mov rdx, rcx
.Lmwn_len:
    cmp rdx, rax
    jbe .Lmwn_ret
    add rdi, rax                    # addr = base + page_start
    mov rsi, rdx
    sub rsi, rax                    # len  = page_end - page_start
    mov edx, MADV_WILLNEED
    mov eax, SYS_MADVISE
    syscall
.Lmwn_ret:
    ret

# release_layer_pages(r12 = layer_table record): madvise(MADV_DONTNEED) on interior full pages of layer weights
release_layer_pages:
    push rbx
    # Shard 0 span: start=[r12+17*8], end=[r12+15*8]
    mov rdi, [rip+base]
    mov rax, [r12+17*8]
    mov rdx, [r12+15*8]
    call madvise_dontneed_span
    # Shard 1 span: start=[r12+18*8], end=[r12+16*8]
    mov rdi, [rip+base+8]
    mov rax, [r12+18*8]
    mov rdx, [r12+16*8]
    call madvise_dontneed_span
    pop rbx
    ret

# madvise_dontneed_span(rdi=base, rax=start_off, rdx=end_off)
madvise_dontneed_span:
    test rdi, rdi
    jz .Lmdn_ret
    cmp rdx, rax
    jbe .Lmdn_ret
    add rax, 4095                   # round start UP to 4096-byte page boundary
    and rax, -4096
    and rdx, -4096                  # round end DOWN to 4096-byte page boundary
    cmp rdx, rax
    jbe .Lmdn_ret
    add rdi, rax                    # addr = base + page_start
    mov rsi, rdx
    sub rsi, rax                    # len  = page_end - page_start
    mov edx, MADV_DONTNEED
    mov eax, SYS_MADVISE
    syscall
.Lmdn_ret:
    ret

.Lmap_close_io:
    mov eax, 3
    mov rdi, rbx
    syscall
    jmp io_fail
.Lmap_close_bad:
    mov eax, 3
    mov rdi, rbx
    syscall
    jmp bad_format

# ---- CLI and I/O helpers ----
# streq(rdi=a, rsi=b) -> eax (1 if equal, 0 else)
streq:
    xor ecx, ecx
.Lse_loop:
    movzx eax, byte ptr [rdi+rcx]
    movzx edx, byte ptr [rsi+rcx]
    cmp eax, edx
    jne .Lse_no
    test eax, eax
    jz .Lse_yes
    inc ecx
    jmp .Lse_loop
.Lse_yes:
    mov eax, 1
    ret
.Lse_no:
    xor eax, eax
    ret

# join_dir_suffix(rdi=dir, rsi=suffix_starting_with_slash, rdx=dst) -> eax (1 ok, 0 fail)
join_dir_suffix:
    xor ecx, ecx
.Lj_dir:
    mov al, [rdi+rcx]
    test al, al
    jz .Lj_strip
    cmp ecx, PATH_CAP - 64
    jae .Lj_fail
    mov [rdx+rcx], al
    inc ecx
    jmp .Lj_dir
.Lj_strip:
    test ecx, ecx
    jz .Lj_fail
.Lj_strip_loop:
    cmp ecx, 1
    jbe .Lj_copy_sfx
    cmp byte ptr [rdx+rcx-1], '/'
    jne .Lj_copy_sfx
    dec ecx
    jmp .Lj_strip_loop
.Lj_copy_sfx:
    xor r8d, r8d
.Lj_sfx:
    mov al, [rsi+r8]
    cmp ecx, PATH_CAP - 1
    jae .Lj_fail
    mov [rdx+rcx], al
    test al, al
    jz .Lj_ok
    inc ecx
    inc r8d
    jmp .Lj_sfx
.Lj_ok:
    mov eax, 1
    ret
.Lj_fail:
    xor eax, eax
    ret

# parse_u32(rdi=str) -> rax=val, edx=1 ok / 0 fail
parse_u32:
    xor eax, eax
    xor ecx, ecx
    xor edx, edx
    movzx r8d, byte ptr [rdi]
    test r8d, r8d
    jz .Lp32_ret
.Lp32_loop:
    movzx r8d, byte ptr [rdi+rcx]
    test r8d, r8d
    jz .Lp32_ok
    sub r8d, '0'
    cmp r8d, 9
    ja .Lp32_ret
    cmp ecx, 9
    jae .Lp32_ret
    imul rax, rax, 10
    add rax, r8
    inc ecx
    jmp .Lp32_loop
.Lp32_ok:
    mov edx, 1
.Lp32_ret:
    ret

# parse_tokens_csv(rdi=str): fills tokens[], ntok, seq_len; jumps to bad_tokens on error
parse_tokens_csv:
    xor r8d, r8d                    # count
    cmp byte ptr [rdi], 0
    je bad_tokens
.Lcsv_tok:
    cmp r8d, CTX_MAX
    jae bad_tokens
    xor eax, eax
    xor ecx, ecx
.Lcsv_dig:
    movzx edx, byte ptr [rdi]
    test edx, edx
    jz .Lcsv_end_tok
    cmp edx, ','
    je .Lcsv_end_tok
    sub edx, '0'
    cmp edx, 9
    ja bad_tokens
    cmp ecx, 9
    jae bad_tokens
    imul eax, eax, 10
    add eax, edx
    inc rdi
    inc ecx
    jmp .Lcsv_dig
.Lcsv_end_tok:
    test ecx, ecx
    jz bad_tokens
    cmp eax, VOCAB
    jae bad_tokens
    lea r9, [rip+tokens]
    mov [r9+r8*4], eax
    inc r8d
    cmp byte ptr [rdi], 0
    je .Lcsv_done
    inc rdi                         # skip ','
    cmp byte ptr [rdi], 0
    je bad_tokens                   # reject trailing comma
    jmp .Lcsv_tok
.Lcsv_done:
    mov [rip+ntok], r8
    mov [rip+seq_len], r8
    ret

# ---- pure x86-64 assembly UTF-8 tokenizer over mapped G4V1 vocab ----
# cstrlen(rdi=str) -> rax=len
cstrlen:
    xor eax, eax
.Lcsl_loop:
    cmp byte ptr [rdi+rax], 0
    je .Lcsl_ret
    inc rax
    jmp .Lcsl_loop
.Lcsl_ret:
    ret

# append_token_id(eax=tid) -> eax=1 ok / 0 overflow
append_token_id:
    mov rcx, [rip+seq_len]
    cmp rcx, CTX_MAX
    jae .Lati_full
    lea rdx, [rip+tokens]
    mov [rdx+rcx*4], eax
    inc rcx
    mov [rip+seq_len], rcx
    mov eax, 1
    ret
.Lati_full:
    xor eax, eax
    ret

# encode_utf8_append(rsi=utf8_ptr, rdx=utf8_len) -> eax=1 ok / 0 overflow
# Normal-first greedy longest-match over G4V1 vocab_base/vocab_pool with exact
# 256-byte fallback (238 + byte for full 262,144 Gemma 4 vocab, unk=3 for tiny vocabs).
encode_utf8_append:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                     # [rsp]=utf8_ptr, [rsp+8]=utf8_len, [rsp+16]=pos
    mov [rsp], rsi
    mov [rsp+8], rdx
    mov qword ptr [rsp+16], 0
    mov r14, [rip+vocab_base]
    add r14, 16                     # r14 = G4V1 index table (off:u32, len:u32)
    mov r15, [rip+vocab_pool]       # r15 = G4V1 string pool
    mov rbp, [rip+vocab_cnt]        # rbp = vocab_cnt
.Leua_pos:
    mov r12, [rsp+16]               # pos
    cmp r12, [rsp+8]
    jae .Leua_ok
    mov r13, [rsp]
    add r13, r12                    # r13 = cur_ptr = utf8_ptr + pos
    mov r9, [rsp+8]
    sub r9, r12                     # r9  = rem = utf8_len - pos
    movzx r8d, byte ptr [r13]       # r8b = first_byte
    xor r10d, r10d                  # best_len = 0
    xor r11d, r11d                  # best_tid = 0
    mov ebx, 107                    # real Gemma 4 vocab starts normal pieces at 107
    cmp rbp, VOCAB
    je .Leua_scan
    mov ebx, 4                      # small test vocab: skip 0..3 (<pad>,<eos>,<bos>,<unk>)
    cmp rbp, 4
    ja .Leua_scan
    xor ebx, ebx
.Leua_scan:
    cmp rbx, rbp
    jae .Leua_emit
    cmp rbp, VOCAB
    jne .Leua_chk_ent
    cmp rbx, TOK_BYTE_BASE
    jne .Leua_chk_ent
    mov ebx, 494                    # skip 238..493 byte-fallback table during normal match
    jmp .Leua_scan
.Leua_chk_ent:
    mov eax, dword ptr [r14+rbx*8+4] # entry_len
    cmp rax, r10
    jbe .Leua_next                  # must strictly beat best_len (lowest tid wins ties)
    cmp rax, r9
    ja .Leua_next                   # longer than remaining input
    mov ecx, dword ptr [r14+rbx*8]  # entry_off
    lea rdi, [r15+rcx]              # piece_ptr
    cmp byte ptr [rdi], r8b
    jne .Leua_next                  # 1-cycle first-byte fast reject
    mov ecx, 1
.Leua_cmp:
    cmp rcx, rax
    jae .Leua_hit
    mov dl, byte ptr [rdi+rcx]
    cmp dl, byte ptr [r13+rcx]
    jne .Leua_next
    inc rcx
    jmp .Leua_cmp
.Leua_hit:
    mov r10, rax                    # best_len = entry_len
    mov r11, rbx                    # best_tid = tid
.Leua_next:
    inc rbx
    jmp .Leua_scan
.Leua_emit:
    test r10, r10
    jnz .Leua_have_match
    # Byte fallback: 100% lossless for full Gemma 4 vocab (238 + byte)
    mov r10d, 1
    cmp rbp, VOCAB
    jne .Leua_fb_small
    lea r11d, [r8+TOK_BYTE_BASE]
    jmp .Leua_have_match
.Leua_fb_small:
    mov r11d, 3
    cmp rbp, 3
    ja .Leua_have_match
    xor r11d, r11d
.Leua_have_match:
    mov eax, r11d
    call append_token_id
    test eax, eax
    jz .Leua_fail
    add [rsp+16], r10               # pos += best_len
    jmp .Leua_pos
.Leua_ok:
    mov eax, 1
    jmp .Leua_ret
.Leua_fail:
    xor eax, eax
.Leua_ret:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# encode_chat_turn(rsi=user_ptr, rdx=user_len) -> eax=1 ok / 0 overflow
# Emits Gemma 4 IT native turn framing into tokens[seq_len...].
encode_chat_turn:
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx
    cmp qword ptr [rip+vocab_cnt], VOCAB
    jne .Lect_fail
    cmp qword ptr [rip+turn_count], 0
    jne .Lect_user
    cmp qword ptr [rip+no_bos], 0
    jne .Lect_sys
    mov eax, TOK_BOS
    call append_token_id
    test eax, eax
    jz .Lect_fail
.Lect_sys:
    mov rdi, [rip+p_system]
    test rdi, rdi
    jz .Lect_user
    mov eax, TOK_TURN_OPEN
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_SYSTEM
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov rdi, [rip+p_system]
    call cstrlen
    mov rsi, [rip+p_system]
    mov rdx, rax
    call encode_utf8_append
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_TURN_CLOSE
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
.Lect_user:
    mov eax, TOK_TURN_OPEN
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_USER
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov rsi, r12
    mov rdx, r13
    call encode_utf8_append
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_TURN_CLOSE
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_TURN_OPEN
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_MODEL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    cmp qword ptr [rip+no_think], 0
    je .Lect_ok
    mov eax, TOK_CH_OPEN
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_THOUGHT
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_NL
    call append_token_id
    test eax, eax
    jz .Lect_fail
    mov eax, TOK_CH_CLOSE
    call append_token_id
    test eax, eax
    jz .Lect_fail
.Lect_ok:
    mov eax, 1
    jmp .Lect_ret
.Lect_fail:
    xor eax, eax
.Lect_ret:
    pop r13
    pop r12
    ret

# encode_cli_prompt(): reads --prompt (literal or "-" from stdin) and encodes into tokens[]
encode_cli_prompt:
    push rbx
    push r12
    mov qword ptr [rip+seq_len], 0
    mov qword ptr [rip+turn_count], 0
    mov rdi, [rip+p_prompt]
    lea rsi, [rip+val_dash]
    call streq
    test eax, eax
    jz .Lecp_arg
    # Read UTF-8 prompt from stdin into prompt_buf
    xor ebx, ebx
.Lecp_rd:
    xor eax, eax
    xor edi, edi
    lea rsi, [rip+prompt_buf]
    add rsi, rbx
    mov edx, PROMPT_CAP
    sub edx, ebx
    jz bad_tokens
    syscall
    cmp rax, -4
    je .Lecp_rd
    test rax, rax
    js bad_tokens
    jz .Lecp_rd_done
    add rbx, rax
    jmp .Lecp_rd
.Lecp_rd_done:
    test rbx, rbx
    jz bad_tokens
    lea r12, [rip+prompt_buf]
    jmp .Lecp_have
.Lecp_arg:
    mov r12, [rip+p_prompt]
    mov rdi, r12
    call cstrlen
    mov rbx, rax
    test rbx, rbx
    jz bad_tokens
.Lecp_have:
    cmp qword ptr [rip+chat_mode], 0
    je .Lecp_raw
    mov rsi, r12
    mov rdx, rbx
    call encode_chat_turn
    test eax, eax
    jz bad_tokens
    jmp .Lecp_done
.Lecp_raw:
    cmp qword ptr [rip+no_bos], 0
    jne .Lecp_raw_enc
    mov eax, TOK_BOS
    call append_token_id
    test eax, eax
    jz bad_tokens
.Lecp_raw_enc:
    mov rsi, r12
    mov rdx, rbx
    call encode_utf8_append
    test eax, eax
    jz bad_tokens
.Lecp_done:
    mov rax, [rip+seq_len]
    test rax, rax
    jz bad_tokens
    mov [rip+ntok], rax
    pop r12
    pop rbx
    ret

# emit_encoded_tokens(): prints "encoded_tokens=N ids=id1,id2,...\n" to stdout
emit_encoded_tokens:
    push rbx
    push r12
    SAY 1, m_enc1
    mov rax, [rip+seq_len]
    mov r12, rax
    mov edi, 1
    call write_num_fd
    SAY 1, m_enc2
    xor ebx, ebx
.Leet_loop:
    cmp rbx, r12
    jae .Leet_nl
    test rbx, rbx
    jz .Leet_num
    SAY 1, m_comma
.Leet_num:
    lea rax, [rip+tokens]
    mov eax, dword ptr [rax+rbx*4]
    mov edi, 1
    call write_num_fd
    inc rbx
    jmp .Leet_loop
.Leet_nl:
    SAY 1, m_nl
    pop r12
    pop rbx
    ret

# read_repl_line() -> rax = byte len (0=empty, -1=EOF); NUL-terminates prompt_buf
read_repl_line:
    push rbx
    xor ebx, ebx
.Lrrl_loop:
    xor eax, eax
    xor edi, edi
    lea rsi, [rip+prompt_buf]
    add rsi, rbx
    mov edx, 1
    syscall
    cmp rax, -4
    je .Lrrl_loop
    test rax, rax
    js .Lrrl_eof
    jz .Lrrl_eof
    lea rsi, [rip+prompt_buf]
    movzx eax, byte ptr [rsi+rbx]
    cmp al, '\n'
    je .Lrrl_done
    cmp ebx, PROMPT_CAP - 1
    jae .Lrrl_loop                  # drain excess bytes until newline
    inc rbx
    jmp .Lrrl_loop
.Lrrl_eof:
    test rbx, rbx
    jnz .Lrrl_done
    mov rax, -1
    pop rbx
    ret
.Lrrl_done:
    lea rsi, [rip+prompt_buf]
    test rbx, rbx
    jz .Lrrl_term
    cmp byte ptr [rsi+rbx-1], '\r'
    jne .Lrrl_term
    dec rbx
.Lrrl_term:
    mov byte ptr [rsi+rbx], 0
    mov rax, rbx
    pop rbx
    ret

# emit_output(rsi=buf, rdx=bytes): writes to --out file if set, else stdout
emit_output:
    push rbx
    push rsi
    push rdx
    mov rdi, [rip+p_out]
    test rdi, rdi
    jz .Leo_stdout
    mov eax, 2                      # open(p_out, O_WRONLY|O_CREAT|O_TRUNC, 0644)
    mov esi, O_WR_CREATE
    mov edx, MODE_0644
    syscall
    test rax, rax
    js io_fail
    mov rbx, rax
    pop rdx
    pop rsi
    mov edi, ebx
    call write_fd
    mov eax, 3                      # close(fd)
    mov edi, ebx
    syscall
    pop rbx
    ret
.Leo_stdout:
    pop rdx
    pop rsi
    mov edi, 1
    call write_fd
    pop rbx
    ret

# detect_online_cpus() -> rax in 1..MAX_THREADS via sys_sched_getaffinity (syscall 204)
detect_online_cpus:
    mov eax, SYS_SCHED_GAFF
    xor edi, edi                    # pid = 0 (current thread)
    mov esi, 128
    lea rdx, [rip+cpu_mask]
    syscall
    test rax, rax
    jle .Ldoc_one
    mov rcx, rax                    # bytes returned
    lea rsi, [rip+cpu_mask]
    xor eax, eax                    # bit count
    xor r8d, r8d                    # byte index
.Ldoc_byte:
    cmp r8, rcx
    jae .Ldoc_clamp
    movzx edx, byte ptr [rsi+r8]
.Ldoc_bit:
    test edx, edx
    jz .Ldoc_next
    mov r9d, edx
    dec r9d
    and edx, r9d                    # clear lowest set bit
    inc rax
    jmp .Ldoc_bit
.Ldoc_next:
    inc r8
    jmp .Ldoc_byte
.Ldoc_clamp:
    test rax, rax
    jz .Ldoc_one
    cmp rax, MAX_THREADS
    jbe .Ldoc_ret
    mov eax, MAX_THREADS
.Ldoc_ret:
    ret
.Ldoc_one:
    mov eax, 1
    ret

# detect_isa(): pure scalar CPUID (leaf 0, leaf 1, leaf 7 subleaf 0) + XGETBV(0)
# Sets isa_flags bits: 0=AVX, 1=AVX2, 2=FMA, 3=F16C, 4=OS_YMM
detect_isa:
    push rbx
    push r12
    push r13
    xor r12d, r12d                  # flags accumulator
    xor eax, eax
    cpuid
    mov r13d, eax                   # max standard leaf
    cmp r13d, 1
    jb .Ldi_done
    mov eax, 1
    xor ecx, ecx
    cpuid                           # ecx: bit 12=FMA, 27=OSXSAVE, 28=AVX, 29=F16C
    test ecx, (1 << 28)
    jz .Ldi_chk_fma
    or r12d, ISA_AVX
.Ldi_chk_fma:
    test ecx, (1 << 12)
    jz .Ldi_chk_f16c
    or r12d, ISA_FMA
.Ldi_chk_f16c:
    test ecx, (1 << 29)
    jz .Ldi_chk_osx
    or r12d, ISA_F16C
.Ldi_chk_osx:
    test ecx, (1 << 27)
    jz .Ldi_chk_leaf7
    xor ecx, ecx
    xgetbv                          # eax[2:1] == 0b11 means XMM+YMM state enabled by OS
    and eax, 6
    cmp eax, 6
    jne .Ldi_chk_leaf7
    or r12d, ISA_OS_YMM
.Ldi_chk_leaf7:
    cmp r13d, 7
    jb .Ldi_done
    mov eax, 7
    xor ecx, ecx
    cpuid                           # ebx bit 5 = AVX2
    test ebx, (1 << 5)
    jz .Ldi_done
    or r12d, ISA_AVX2
.Ldi_done:
    mov [rip+isa_flags], r12
    pop r13
    pop r12
    pop rbx
    ret

# now_ns() -> rax = CLOCK_MONOTONIC nanoseconds
now_ns:
    mov eax, SYS_CLOCK_GET
    mov edi, CLOCK_MONO
    lea rsi, [rip+tsbuf]
    syscall
    test rax, rax
    js .Lnns_zero
    mov rax, [rip+tsbuf]
    imul rax, rax, 1000000000
    add rax, [rip+tsbuf+8]
    ret
.Lnns_zero:
    xor eax, eax
    ret

# emit_bench_report(): prints binary_bytes, mmap_bytes, elapsed_ms, tok_per_sec to stdout
emit_bench_report:
    push rbx
    push r12
    push r13
    push r14
    call now_ns
    sub rax, [rip+t0_ns]
    jns .Lbr_pos
    xor eax, eax
.Lbr_pos:
    mov r12, rax                    # elapsed_ns

    # binary_bytes via stat("/proc/self/exe")
    mov eax, SYS_STAT
    lea rdi, [rip+p_self_exe]
    lea rsi, [rip+statb]
    syscall
    xor ebx, ebx
    test rax, rax
    jnz .Lbr_got_bin
    mov rbx, [rip+statb+STAT_SIZE_OFF]
.Lbr_got_bin:
    SAY 1, m_bench1
    mov edi, 1
    mov rax, rbx
    call write_num_fd

    # mmap_bytes = size[0] + size[1]
    SAY 1, m_bench2
    mov rax, [rip+size]
    add rax, [rip+size+8]
    mov edi, 1
    call write_num_fd

    # peak_rss_kb via sys_getrusage(RUSAGE_SELF, &rusage_buf) -> ru_maxrss
    SAY 1, m_bench_r
    mov eax, SYS_GETRUSAGE
    xor edi, edi                    # RUSAGE_SELF = 0
    lea rsi, [rip+rusage_buf]
    syscall
    test rax, rax
    jz .Lbr_rss_ok
    xor eax, eax
    jmp .Lbr_print_rss
.Lbr_rss_ok:
    mov rax, [rip+rusage_buf+RU_MAXRSS_OFF]
.Lbr_print_rss:
    mov edi, 1
    call write_num_fd

    # cold_start_us and threads
    SAY 1, m_bench_c
    mov edi, 1
    mov rax, [rip+cold_us]
    call write_num_fd
    SAY 1, m_bench_t
    mov edi, 1
    mov rax, [rip+nthreads]
    call write_num_fd

    # elapsed_ms = elapsed_ns / 1_000_000
    SAY 1, m_bench3
    mov rax, r12
    xor edx, edx
    mov rcx, 1000000
    div rcx
    mov edi, 1
    call write_num_fd

    # tok_per_sec = (tokens * 100_000_000) / elapsed_us -> whole.frac (2 decimals)
    SAY 1, m_bench4
    mov rax, r12
    xor edx, edx
    mov rcx, 1000
    div rcx
    mov r13, rax                    # elapsed_us
    xor r14d, r14d                  # centi_tps = 0
    test r13, r13
    jz .Lbr_print_tps
    mov rax, [rip+prompt_ntok]
    cmp qword ptr [rip+nlayers], 60
    jne .Lbr_mul_tps
    mov rax, [rip+gen_step]
    test rax, rax
    jnz .Lbr_mul_tps
    mov rax, [rip+max_tokens]
.Lbr_mul_tps:
    mov rcx, 100000000
    mul rcx                         # rdx:rax = tokens * 1e8
    div r13                         # rax = centi_tps
    mov r14, rax
.Lbr_print_tps:
    mov rax, r14
    xor edx, edx
    mov rcx, 100
    div rcx                         # rax = whole, rdx = frac (0..99)
    mov r14, rdx
    mov edi, 1
    call write_num_fd
    SAY 1, m_dot
    cmp r14, 10
    jae .Lbr_frac
    SAY 1, m_zero
.Lbr_frac:
    mov edi, 1
    mov rax, r14
    call write_num_fd
    SAY 1, m_nl
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# write_fd(edi=fd, rsi=buf, rdx=bytes)
write_fd:
    mov eax, 1
    syscall
    cmp rax, -4
    je write_fd
    test rax, rax
    jle io_fail
    add rsi, rax
    sub rdx, rax
    jnz write_fd
    ret

# write_num_fd(edi=fd, rax=val)
write_num_fd:
    push rdi
    lea rsi, [rip+numbuf+24]
    mov ecx, 10
.Lwn:
    xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz .Lwn
    lea rdx, [rip+numbuf+24]
    sub rdx, rsi
    pop rdi
    jmp write_fd

# decode(rax = (shard << 60) | offset) -> rax = mapped address
decode:
    mov rcx, rax
    shr rcx, 60
    movabs rdx, LOW60
    and rax, rdx
    lea rdx, [rip+base]
    add rax, [rdx+rcx*8]
    ret

# ---- one decoder layer; r12 = layer record, r15 = layer index ----
layer:
    push r12
    push r15
    cmp qword ptr [rip+quiet], 0
    jne .Lgeom_sel
    SAY 2, m_layer
    mov edi, 2
    mov rax, r15
    call write_num_fd
    cmp qword ptr [r12], 0
    jne .Llog_full
    SAY 2, m_slide
    jmp .Lgeom_sel
.Llog_full:
    SAY 2, m_full
.Lgeom_sel:
    cmp qword ptr [r12], 0
    jne .Lgeom_full
    mov qword ptr [rip+c_hd], 256
    mov qword ptr [rip+c_nkvh], 16
    mov qword ptr [rip+c_gsh], 1
    lea rax, [rip+cosS]
    mov [rip+c_cos], rax
    lea rax, [rip+sinS]
    mov [rip+c_sin], rax
    jmp .Lgeom_done
.Lgeom_full:
    mov qword ptr [rip+c_hd], 512
    mov qword ptr [rip+c_nkvh], 4
    mov qword ptr [rip+c_gsh], 3
    lea rax, [rip+cosF]
    mov [rip+c_cos], rax
    lea rax, [rip+sinF]
    mov [rip+c_sin], rax
.Lgeom_done:
    mov rax, [rip+c_hd]
    shr rax, 1
    mov [rip+c_half], rax
    mov rax, [rip+c_hd]
    shl rax, 5
    mov [rip+c_nq], rax
    mov rax, [rip+c_hd]
    imul rax, [rip+c_nkvh]
    mov [rip+c_nkv], rax

    lea rsi, [rip+x]
    lea rdi, [rip+hbuf]
    FIELD rdx, 1
    mov ecx, H
    mov r8, [rip+ntok]
    call rmsnorm_rows
    FIELD rdi, 6
    lea rsi, [rip+hbuf]
    lea rdx, [rip+q]
    mov ecx, H
    mov r8, [rip+c_nq]
    call matmul
    FIELD rdi, 7
    lea rsi, [rip+hbuf]
    lea rdx, [rip+k]
    mov ecx, H
    mov r8, [rip+c_nkv]
    call matmul
    cmp qword ptr [r12+8*8], 0
    je .Lv_from_k
    FIELD rdi, 8
    lea rsi, [rip+hbuf]
    lea rdx, [rip+v]
    mov ecx, H
    mov r8, [rip+c_nkv]
    call matmul
    jmp .Lv_done
.Lv_from_k:
    lea rsi, [rip+k]
    lea rdi, [rip+v]
    mov rcx, [rip+ntok]
    imul rcx, [rip+c_nkv]
    rep movsd
.Lv_done:
    lea rsi, [rip+q]
    mov rdi, rsi
    FIELD rdx, 10
    mov rcx, [rip+c_hd]
    mov r8, [rip+ntok]
    shl r8, 5
    call rmsnorm_rows
    lea rsi, [rip+k]
    mov rdi, rsi
    FIELD rdx, 11
    mov rcx, [rip+c_hd]
    mov r8, [rip+ntok]
    imul r8, [rip+c_nkvh]
    call rmsnorm_rows
    lea rsi, [rip+v]
    mov rdi, rsi
    xor edx, edx
    mov rcx, [rip+c_hd]
    mov r8, [rip+ntok]
    imul r8, [rip+c_nkvh]
    call rmsnorm_rows
    lea rdi, [rip+q]
    mov esi, 32
    call rope_apply
    lea rdi, [rip+k]
    mov rsi, [rip+c_nkvh]
    call rope_apply
    mov rax, [rip+kv_base]
    test rax, rax
    jz .Lkv_direct
    mov rdx, r15
    shl rdx, 24                     # layer * KV_LAYER_BYTES (16 MiB for CTX_MAX=512)
    add rax, rdx
    mov [rip+c_kv_k], rax
    lea rdx, [rax+KV_K_BYTES]
    mov [rip+c_kv_v], rdx
    mov r8, [rip+pos_base]
    imul r8, [rip+c_nkv]
    shl r8, 2
    lea rsi, [rip+k]
    lea rdi, [rax+r8]
    mov rcx, [rip+ntok]
    imul rcx, [rip+c_nkv]
    rep movsd
    lea rsi, [rip+v]
    mov rdi, [rip+c_kv_v]
    add rdi, r8
    mov rcx, [rip+ntok]
    imul rcx, [rip+c_nkv]
    rep movsd
    jmp .Lkv_ready
.Lkv_direct:
    lea rax, [rip+k]
    mov [rip+c_kv_k], rax
    lea rax, [rip+v]
    mov [rip+c_kv_v], rax
.Lkv_ready:
    call attention
    FIELD rdi, 9
    lea rsi, [rip+att]
    lea rdx, [rip+tbuf]
    mov rcx, [rip+c_nq]
    mov r8d, H
    call matmul
    lea rsi, [rip+tbuf]
    mov rdi, rsi
    FIELD rdx, 2
    mov ecx, H
    mov r8, [rip+ntok]
    call rmsnorm_rows
    call add_residual

    lea rsi, [rip+x]
    lea rdi, [rip+hbuf]
    FIELD rdx, 3
    mov ecx, H
    mov r8, [rip+ntok]
    call rmsnorm_rows
    FIELD rdi, 12
    lea rsi, [rip+hbuf]
    lea rdx, [rip+g]
    mov ecx, H
    mov r8d, FF
    call matmul
    FIELD rdi, 13
    lea rsi, [rip+hbuf]
    lea rdx, [rip+u]
    mov ecx, H
    mov r8d, FF
    call matmul
    call geglu
    FIELD rdi, 14
    lea rsi, [rip+g]
    lea rdx, [rip+tbuf]
    mov ecx, FF
    mov r8d, H
    call matmul
    lea rsi, [rip+tbuf]
    mov rdi, rsi
    FIELD rdx, 4
    mov ecx, H
    mov r8, [rip+ntok]
    call rmsnorm_rows
    call add_residual

    FIELD rax, 5
    movzx eax, word ptr [rax]
    shl eax, 16
    test eax, 0x7F800000
    jnz .Lscalar_ok
    xor eax, eax
.Lscalar_ok:
    vmovd xmm1, eax
    vbroadcastss ymm1, xmm1
    lea rdi, [rip+x]
    imul rcx, [rip+ntok], H
    call scale_vec
    pop r15
    pop r12
    ret

# bf16_to_f32(rsi=src, rdi=dst, rcx=n, n % 8 == 0). Flushes exp == 0 to +0.0.
bf16_to_f32:
    vpbroadcastd ymm2, dword ptr [rip+i_exp_mask]
    vpxor ymm4, ymm4, ymm4
.Lbf16:
    prefetcht0 [rsi+256]
    vpmovzxwd ymm0, [rsi]
    vpslld ymm0, ymm0, 16
    vpand ymm3, ymm0, ymm2
    vpcmpeqd ymm3, ymm3, ymm4
    vpandn ymm0, ymm3, ymm0
    vmovups [rdi], ymm0
    add rsi, 16
    add rdi, 32
    sub rcx, 8
    jnz .Lbf16
    ret

scale_vec:
    vmulps ymm0, ymm1, [rdi]
    vmovups [rdi], ymm0
    add rdi, 32
    sub rcx, 8
    jnz scale_vec
    ret

dot:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
.Ldot:
    prefetcht0 [rsi+256]
    prefetcht0 [rdi+256]
    vmovups ymm4, [rsi]
    vfmadd231ps ymm0, ymm4, [rdi]
    vmovups ymm4, [rsi+32]
    vfmadd231ps ymm1, ymm4, [rdi+32]
    vmovups ymm4, [rsi+64]
    vfmadd231ps ymm2, ymm4, [rdi+64]
    vmovups ymm4, [rsi+96]
    vfmadd231ps ymm3, ymm4, [rdi+96]
    add rsi, 128
    add rdi, 128
    sub rcx, 32
    jnz .Ldot
    vaddps ymm0, ymm0, ymm1
    vaddps ymm2, ymm2, ymm3
    vaddps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    ret

# ---- raw Linux thread pool (sys_clone + sys_futex, zero libpthread) ----

# prep_q4_x(rsi=X, rcx=in, rdx=ntokens): xperm/gsums for dot_q4_row.
# Per group of 64: xperm holds evens then odds, gsums holds the group sum
# (the min term). Scalar on purpose: O(ntok*in) against O(rows*in) GEMV.
prep_q4_x:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi                    # X cursor
    lea r13, [rip+xperm]
    lea r14, [rip+gsums]
    mov r15, rcx                    # in
    mov rbp, rcx
    shr rbp, 6                      # groups
    mov rbx, rdx                    # tokens left
.Lpq_tok:
    xor r8d, r8d                    # group index
.Lpq_group:
    mov rax, r8
    shl rax, 8                      # group * 64 floats * 4
    lea r9, [r12+rax]
    lea r10, [r13+rax]
    vxorps xmm0, xmm0, xmm0
    xor ecx, ecx
.Lpq_i:
    movss xmm1, [r9+rcx*8]
    movss [r10+rcx*4], xmm1
    addss xmm0, xmm1
    movss xmm1, [r9+rcx*8+4]
    movss [r10+rcx*4+128], xmm1
    addss xmm0, xmm1
    inc rcx
    cmp rcx, 32
    jb .Lpq_i
    movss [r14+r8*4], xmm0
    inc r8
    cmp r8, rbp
    jb .Lpq_group
    lea r12, [r12+r15*4]
    lea r13, [r13+r15*4]
    lea r14, [r14+rbp*4]
    dec rbx
    jnz .Lpq_tok
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Fused YMM 4-bit nibble unpack (vpmovzxbd directly into YMM + register mask15)
# with deferred per-group scale FMA. Exact same accumulation order as dot_q4_row2
# and dot_q4_row_4tok so --threads 1..64 are bit-identical on any odd row slice.
.macro Q4CHUNK_INIT boff, xoff
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vmulps      ymm9, ymm5, [rsi + \xoff]
    vfmadd231ps ymm9, ymm6, [rsi + \xoff + 128]
.endm

.macro Q4CHUNK_FMA boff, xoff
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm9, ymm5, [rsi + \xoff]
    vfmadd231ps ymm9, ymm6, [rsi + \xoff + 128]
.endm

# dot_q4_row(rdi=blocks, rsi=xperm, rdx=gsums, rcx=groups) -> xmm0.
# Block: fp16 scale, fp16 min, 32 packed nibbles (even low, odd high).
# Clobbers rax, rcx, rdi, rsi, rdx, ymm0-15. Preserves rbx, rbp, r8-r15.
dot_q4_row:
    vmovdqa     ymm15, [rip + q4_mask15]
    vxorps      ymm7, ymm7, ymm7
    vxorps      xmm11, xmm11, xmm11
.Lq4_group:
    prefetcht0  [rdi + 288]
    vmovd       xmm1, dword ptr [rdi]
    vcvtph2ps   xmm1, xmm1
    vbroadcastss ymm2, xmm1
    vpermilps   xmm3, xmm1, 1
    vfmadd231ss xmm11, xmm3, dword ptr [rdx]
    Q4CHUNK_INIT 4,  0
    Q4CHUNK_FMA  12, 32
    Q4CHUNK_FMA  20, 64
    Q4CHUNK_FMA  28, 96
    vfmadd231ps ymm7, ymm2, ymm9
    add         rdi, 36
    add         rsi, 256
    add         rdx, 4
    dec         rcx
    jnz         .Lq4_group
    vextractf128 xmm8, ymm7, 1
    vaddps      xmm7, xmm7, xmm8
    vhaddps     xmm7, xmm7, xmm7
    vhaddps     xmm7, xmm7, xmm7
    vaddss      xmm0, xmm7, xmm11
    ret

# 2-row tiled fused YMM Q4 dot: shares xperm and gsums loads across 2 weight rows.
.macro Q4CHUNK2_INIT boff, xoff
    vmovups     ymm0, [rsi + \xoff]
    vmovups     ymm1, [rsi + \xoff + 128]
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vmulps      ymm13, ymm5, ymm0
    vpmovzxbd   ymm4, qword ptr [r8 + \boff]
    vpand       ymm2, ymm4, ymm15
    vpsrld      ymm3, ymm4, 4
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vmulps      ymm14, ymm2, ymm0
    vfmadd231ps ymm13, ymm6, ymm1
    vfmadd231ps ymm14, ymm3, ymm1
.endm

.macro Q4CHUNK2_FMA boff, xoff
    vmovups     ymm0, [rsi + \xoff]
    vmovups     ymm1, [rsi + \xoff + 128]
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm13, ymm5, ymm0
    vpmovzxbd   ymm4, qword ptr [r8 + \boff]
    vpand       ymm2, ymm4, ymm15
    vpsrld      ymm3, ymm4, 4
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vfmadd231ps ymm14, ymm2, ymm0
    vfmadd231ps ymm13, ymm6, ymm1
    vfmadd231ps ymm14, ymm3, ymm1
.endm

# dot_q4_row2(rdi=blocks0, r8=blocks1, rsi=xperm, rdx=gsums, rcx=groups) -> xmm0=row0, xmm1=row1
# Clobbers rax, rcx, rdi, rsi, rdx, r8, ymm0-15. Preserves rbx, rbp, r9-r15.
dot_q4_row2:
    vmovdqa     ymm15, [rip + q4_mask15]
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      xmm11, xmm11, xmm11
    vxorps      xmm12, xmm12, xmm12
.Lq4r2_group:
    prefetcht0  [rdi + 288]
    prefetcht0  [r8 + 288]
    vmovss      xmm0, dword ptr [rdx]
    vmovd       xmm1, dword ptr [rdi]
    vcvtph2ps   xmm1, xmm1
    vbroadcastss ymm9, xmm1
    vpermilps   xmm2, xmm1, 1
    vfmadd231ss xmm11, xmm2, xmm0
    vmovd       xmm1, dword ptr [r8]
    vcvtph2ps   xmm1, xmm1
    vbroadcastss ymm10, xmm1
    vpermilps   xmm2, xmm1, 1
    vfmadd231ss xmm12, xmm2, xmm0
    Q4CHUNK2_INIT 4,  0
    Q4CHUNK2_FMA  12, 32
    Q4CHUNK2_FMA  20, 64
    Q4CHUNK2_FMA  28, 96
    vfmadd231ps ymm7, ymm9, ymm13
    vfmadd231ps ymm8, ymm10, ymm14
    add         rdi, 36
    add         r8, 36
    add         rsi, 256
    add         rdx, 4
    dec         rcx
    jnz         .Lq4r2_group
    vextractf128 xmm2, ymm7, 1
    vaddps      xmm7, xmm7, xmm2
    vhaddps     xmm7, xmm7, xmm7
    vhaddps     xmm7, xmm7, xmm7
    vaddss      xmm0, xmm7, xmm11
    vextractf128 xmm2, ymm8, 1
    vaddps      xmm8, xmm8, xmm2
    vhaddps     xmm8, xmm8, xmm8
    vhaddps     xmm8, xmm8, xmm8
    vaddss      xmm1, xmm8, xmm12
    ret

# 4-token fused YMM Q4 dot: unpacks each nibble group ONCE across 4 tokens.
.macro Q4CHUNK4_INIT boff, xoff
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vmulps      ymm11, ymm5, [rsi + \xoff]
    vmulps      ymm12, ymm5, [r10 + \xoff]
    vmulps      ymm13, ymm5, [r11 + \xoff]
    vmulps      ymm14, ymm5, [rax + \xoff]
    vfmadd231ps ymm11, ymm6, [rsi + \xoff + 128]
    vfmadd231ps ymm12, ymm6, [r10 + \xoff + 128]
    vfmadd231ps ymm13, ymm6, [r11 + \xoff + 128]
    vfmadd231ps ymm14, ymm6, [rax + \xoff + 128]
.endm

.macro Q4CHUNK4_FMA boff, xoff
    vpmovzxbd   ymm4, qword ptr [rdi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm11, ymm5, [rsi + \xoff]
    vfmadd231ps ymm12, ymm5, [r10 + \xoff]
    vfmadd231ps ymm13, ymm5, [r11 + \xoff]
    vfmadd231ps ymm14, ymm5, [rax + \xoff]
    vfmadd231ps ymm11, ymm6, [rsi + \xoff + 128]
    vfmadd231ps ymm12, ymm6, [r10 + \xoff + 128]
    vfmadd231ps ymm13, ymm6, [r11 + \xoff + 128]
    vfmadd231ps ymm14, ymm6, [rax + \xoff + 128]
.endm

# dot_q4_row_4tok(rdi=blocks, rsi=xperm0, rdx=gsums0, rcx=groups, r8=x_stride_bytes, r9=g_stride_bytes)
# Returns 4 token dot products in xmm0, xmm1, xmm2, xmm3.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11, ymm0-15. Preserves rbx, rbp, r12-r15.
dot_q4_row_4tok:
    sub         rsp, 16
    vxorps      xmm0, xmm0, xmm0
    vmovups     [rsp], xmm0
    lea         r10, [rsi + r8]
    lea         r11, [r10 + r8]
    lea         rax, [r11 + r8]
    vmovdqa     ymm15, [rip + q4_mask15]
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9
    vxorps      ymm10, ymm10, ymm10
.Lq4t4_group:
    prefetcht0  [rdi + 288]
    vmovd       xmm1, dword ptr [rdi]
    vcvtph2ps   xmm1, xmm1
    vbroadcastss ymm2, xmm1
    vpermilps   xmm3, xmm1, 1
    vmovss      xmm0, [rsp]
    vfmadd231ss xmm0, xmm3, dword ptr [rdx]
    vmovss      [rsp], xmm0
    vmovss      xmm0, [rsp + 4]
    vfmadd231ss xmm0, xmm3, dword ptr [rdx + r9]
    vmovss      [rsp + 4], xmm0
    lea         r8, [rdx + r9*2]
    vmovss      xmm0, [rsp + 8]
    vfmadd231ss xmm0, xmm3, dword ptr [r8]
    vmovss      [rsp + 8], xmm0
    vmovss      xmm0, [rsp + 12]
    vfmadd231ss xmm0, xmm3, dword ptr [r8 + r9]
    vmovss      [rsp + 12], xmm0
    Q4CHUNK4_INIT 4,  0
    Q4CHUNK4_FMA  12, 32
    Q4CHUNK4_FMA  20, 64
    Q4CHUNK4_FMA  28, 96
    vfmadd231ps ymm7,  ymm2, ymm11
    vfmadd231ps ymm8,  ymm2, ymm12
    vfmadd231ps ymm9,  ymm2, ymm13
    vfmadd231ps ymm10, ymm2, ymm14
    add         rdi, 36
    add         rsi, 256
    add         r10, 256
    add         r11, 256
    add         rax, 256
    add         rdx, 4
    dec         rcx
    jnz         .Lq4t4_group
    vextractf128 xmm4, ymm7, 1
    vaddps      xmm7, xmm7, xmm4
    vhaddps     xmm7, xmm7, xmm7
    vhaddps     xmm7, xmm7, xmm7
    vaddss      xmm0, xmm7, dword ptr [rsp]
    vextractf128 xmm4, ymm8, 1
    vaddps      xmm8, xmm8, xmm4
    vhaddps     xmm8, xmm8, xmm8
    vhaddps     xmm8, xmm8, xmm8
    vaddss      xmm1, xmm8, dword ptr [rsp + 4]
    vextractf128 xmm4, ymm9, 1
    vaddps      xmm9, xmm9, xmm4
    vhaddps     xmm9, xmm9, xmm9
    vhaddps     xmm9, xmm9, xmm9
    vaddss      xmm2, xmm9, dword ptr [rsp + 8]
    vextractf128 xmm4, ymm10, 1
    vaddps      xmm10, xmm10, xmm4
    vhaddps     xmm10, xmm10, xmm10
    vhaddps     xmm10, xmm10, xmm10
    vaddss      xmm3, xmm10, dword ptr [rsp + 12]
    add         rsp, 16
    ret

.macro Q4DEQ8 boff, doff
    vpmovzxbd   ymm4, qword ptr [rsi + \boff]
    vpand       ymm5, ymm4, ymm15
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd213ps ymm5, ymm2, ymm3
    vfmadd213ps ymm6, ymm2, ymm3
    vunpcklps   ymm7, ymm5, ymm6
    vunpckhps   ymm8, ymm5, ymm6
    vperm2f128  ymm9, ymm7, ymm8, 0x20
    vperm2f128  ymm10, ymm7, ymm8, 0x31
    vmovups     [rdi + \doff], ymm9
    vmovups     [rdi + \doff + 32], ymm10
.endm

# dequant_q4_row(rsi=blocks, rdi=dst, rcx=groups): natural-order floats (8-wide YMM FMA).
dequant_q4_row:
    vmovdqa     ymm15, [rip + q4_mask15]
.Ldq_group:
    vmovd       xmm1, dword ptr [rsi]
    vcvtph2ps   xmm1, xmm1
    vbroadcastss ymm2, xmm1
    vpermilps   xmm3, xmm1, 1
    vbroadcastss ymm3, xmm3
    Q4DEQ8 4,  0
    Q4DEQ8 12, 64
    Q4DEQ8 20, 128
    Q4DEQ8 28, 192
    add         rsi, 36
    add         rdi, 256
    dec         rcx
    jnz         .Ldq_group
    ret

start_worker_pool:
    push rbx
    push r12
    push r13
    push r14
    mov rax, [rip+nthreads]
    cmp rax, 1
    jbe .Lswp_ret
    cmp dword ptr [rip+pool_started], 0
    jne .Lswp_ret
    dec rax                         # nworkers = nthreads - 1
    mov [rip+nworkers], rax
    mov dword ptr [rip+alive_workers], eax
    mov dword ptr [rip+job_gen], 0
    mov dword ptr [rip+job_done], 0
    mov dword ptr [rip+pool_started], 1
    mov r12d, 1                     # tid = 1..nthreads-1
.Lswp_spawn:
    # mmap 128 KiB per worker: [0..86015]=row_buf, [98304..131071]=stack
    mov eax, 9                      # SYS_mmap
    xor edi, edi
    mov esi, WORKER_BYTES
    mov edx, 3                      # PROT_READ | PROT_WRITE
    mov r10d, 0x22                  # MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja .Lswp_fail
    lea rcx, [rip+worker_mem]
    mov [rcx+r12*8], rax
    lea rsi, [rax+WORKER_BYTES-16]  # 16-byte aligned child stack
    mov [rsi], r12                  # child tid
    mov [rsi+8], rax                # child private row_buf base
    mov eax, SYS_CLONE
    mov rdi, CLONE_FLAGS
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    syscall
    test rax, rax
    js .Lswp_fail
    jz worker_entry                 # rax == 0 -> child thread!
    inc r12
    cmp r12, [rip+nthreads]
    jb .Lswp_spawn
.Lswp_ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.Lswp_fail:
    # Mark only already-spawned workers as alive so stop_worker_pool won't hang
    dec r12
    mov dword ptr [rip+alive_workers], r12d
    mov [rip+nworkers], r12
    jmp io_fail

worker_entry:
    # Child starts here with rsp -> [tid, row_buf_base]
    pop r12                         # tid (1..nthreads-1)
    pop r13                         # private row_buf pointer
    xor r14d, r14d                  # local_gen = 0
.Lw_wait:
    mov eax, dword ptr [rip+job_gen]
    cmp eax, r14d
    jne .Lw_run
    mov edx, r14d
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_gen]
    mov esi, FUTEX_WAIT_P
    xor r10d, r10d
    syscall
    jmp .Lw_wait
.Lw_run:
    mov r14d, eax
    mov rax, [rip+job_op]
    cmp rax, 3
    je .Lw_exit
    cmp rax, 2
    je .Lw_head
    call matmul_worker_slice
    jmp .Lw_done
.Lw_head:
    call head_worker_slice
.Lw_done:
    mov eax, 1
    lock xadd dword ptr [rip+job_done], eax
    inc eax
    cmp eax, dword ptr [rip+nworkers]
    jb .Lw_wait
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_done]
    mov esi, FUTEX_WAKE_P
    mov edx, 1
    syscall
    jmp .Lw_wait
.Lw_exit:
    mov eax, -1
    lock xadd dword ptr [rip+alive_workers], eax
    dec eax
    jnz .Lw_die
    mov eax, SYS_FUTEX
    lea rdi, [rip+alive_workers]
    mov esi, FUTEX_WAKE_P
    mov edx, 1
    syscall
.Lw_die:
    mov eax, SYS_EXIT               # terminate ONLY this worker thread
    xor edi, edi
    syscall

wait_workers_done:
    mov r8d, dword ptr [rip+nworkers]
.Lwwd_loop:
    mov eax, dword ptr [rip+job_done]
    cmp eax, r8d
    jae .Lwwd_ret
    mov edx, eax
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_done]
    mov esi, FUTEX_WAIT_P
    xor r10d, r10d
    syscall
    jmp .Lwwd_loop
.Lwwd_ret:
    ret

stop_worker_pool:
    cmp dword ptr [rip+pool_started], 0
    je .Lstop_ret
    push r12
    mov dword ptr [rip+pool_started], 0
    mov qword ptr [rip+job_op], 3
    lock add dword ptr [rip+job_gen], 1
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_gen]
    mov esi, FUTEX_WAKE_P
    mov edx, 0x7FFFFFFF
    syscall
.Lstop_wait:
    mov eax, dword ptr [rip+alive_workers]
    test eax, eax
    jz .Lstop_unmap
    mov edx, eax
    mov eax, SYS_FUTEX
    lea rdi, [rip+alive_workers]
    mov esi, FUTEX_WAIT_P
    xor r10d, r10d
    syscall
    jmp .Lstop_wait
.Lstop_unmap:
    mov r12d, 1
.Lstop_free:
    cmp r12, [rip+nthreads]
    jae .Lstop_done
    lea rax, [rip+worker_mem]
    mov rdi, [rax+r12*8]
    test rdi, rdi
    jz .Lstop_next
    mov qword ptr [rax+r12*8], 0
    mov esi, WORKER_BYTES
    mov eax, SYS_MUNMAP
    syscall
.Lstop_next:
    inc r12
    jmp .Lstop_free
.Lstop_done:
    pop r12
.Lstop_ret:
    ret

# head_worker_slice(r12=tid, r13=row_buf): computes logits[v_start..v_end)
head_worker_slice:
    push rbx
    push r12
    push r14
    push r15
    mov r14, r13                    # row_buf
    mov rax, r12
    imul rax, rax, VOCAB
    xor edx, edx
    div qword ptr [rip+nthreads]
    mov rbx, rax                    # v_start
    lea rax, [r12+1]
    imul rax, rax, VOCAB
    xor edx, edx
    div qword ptr [rip+nthreads]
    mov r15, rax                    # v_end
    mov r12, [rip+job_W]
    cmp qword ptr [rip+q4_mode], 0
    jne .Lhws_off_q4
    mov rax, rbx
    imul rax, rax, H*2
    jmp .Lhws_off_done
.Lhws_off_q4:
    mov rax, rbx
    imul rax, rax, 3024
.Lhws_off_done:
    add r12, rax
    call head_range_compute
    pop r15
    pop r14
    pop r12
    pop rbx
    ret

# head_range_compute(r12=W_row, r14=row_buf, rbx=v_start, r15=v_end): thread-safe (uses stack scratch)
head_range_compute:
    sub rsp, 16
.Lhrc_loop:
    cmp rbx, r15
    jae .Lhrc_done
    cmp qword ptr [rip+q4_mode], 0
    jne .Lhrc_q4
    mov rsi, r12
    mov rdi, r14
    mov ecx, H
    call bf16_to_f32
    mov rsi, r14
    lea rdi, [rip+hbuf]
    mov ecx, H
    call dot
    jmp .Lhrc_soft
.Lhrc_q4:
    lea rax, [rbx+1]
    cmp rax, r15
    jae .Lhrc_q4_single
    mov rdi, r12
    lea r8, [r12+3024]
    lea rsi, [rip+xperm]
    lea rdx, [rip+gsums]
    mov ecx, 84
    call dot_q4_row2
    vmovss [rsp], xmm0
    vmovss [rsp+4], xmm1
    # Softcap row 0
    fld dword ptr [rsp]
    fdiv qword ptr [rip+k_cap]
    fadd st(0), st(0)
    call x87_exp
    fld1
    faddp
    fld qword ptr [rip+k_two]
    fdiv st(0), st(1)
    fstp st(1)
    fld1
    fsub st(0), st(1)
    fstp st(1)
    fmul qword ptr [rip+k_cap]
    lea rax, [rip+logits]
    fstp dword ptr [rax+rbx*4]
    # Softcap row 1
    fld dword ptr [rsp+4]
    fdiv qword ptr [rip+k_cap]
    fadd st(0), st(0)
    call x87_exp
    fld1
    faddp
    fld qword ptr [rip+k_two]
    fdiv st(0), st(1)
    fstp st(1)
    fld1
    fsub st(0), st(1)
    fstp st(1)
    fmul qword ptr [rip+k_cap]
    lea rax, [rip+logits]
    fstp dword ptr [rax+rbx*4+4]
    add r12, 6048
    add rbx, 2
    jmp .Lhrc_loop
.Lhrc_q4_single:
    mov rdi, r12
    lea rsi, [rip+xperm]
    lea rdx, [rip+gsums]
    mov ecx, 84
    call dot_q4_row
.Lhrc_soft:
    vmovss [rsp], xmm0              # thread-local stack scratch: 30 * tanh(logit / 30)
    fld dword ptr [rsp]
    fdiv qword ptr [rip+k_cap]
    fadd st(0), st(0)
    call x87_exp
    fld1
    faddp
    fld qword ptr [rip+k_two]
    fdiv st(0), st(1)
    fstp st(1)
    fld1
    fsub st(0), st(1)
    fstp st(1)
    fmul qword ptr [rip+k_cap]
    lea rax, [rip+logits]
    fstp dword ptr [rax+rbx*4]
    cmp qword ptr [rip+q4_mode], 0
    jne .Lhrc_stride_q4
    add r12, H*2
    jmp .Lhrc_next
.Lhrc_stride_q4:
    add r12, 3024
.Lhrc_next:
    inc rbx
    jmp .Lhrc_loop
.Lhrc_done:
    add rsp, 16
    ret

# matmul_worker_slice(r12=tid, r13=row_buf): computes rows [r_start..r_end) of job_*
matmul_worker_slice:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 16                     # [rsp]=row_buf, [rsp+8]=r_end
    mov [rsp], r13
    mov rax, r12
    mul qword ptr [rip+job_out]
    div qword ptr [rip+nthreads]
    mov rbx, rax                    # r_start
    lea rax, [r12+1]
    mul qword ptr [rip+job_out]
    div qword ptr [rip+nthreads]
    mov [rsp+8], rax                # r_end
    mov r15, [rip+job_in]
    mov rbp, [rip+job_out]
    mov r13, [rip+job_X]
    mov r14, [rip+job_Y]
    cmp qword ptr [rip+q4_mode], 0
    jne .Lmws_off_q4
    mov rax, rbx
    imul rax, r15
    shl rax, 1                      # r_start * in * 2 bytes
    jmp .Lmws_off_done
.Lmws_off_q4:
    mov rax, r15
    shr rax, 6
    imul rax, 36
    imul rax, rbx                   # r_start * (in/64) * 36 bytes
.Lmws_off_done:
    mov r12, [rip+job_W]
    add r12, rax
.Lmws_row:
    cmp rbx, [rsp+8]
    jae .Lmws_done
    cmp qword ptr [rip+q4_mode], 0
    jne .Lmws_row_q4
    mov rsi, r12
    mov rdi, [rsp]
    mov rcx, r15
    call bf16_to_f32
    xor r9d, r9d
    mov r10, r13
    lea r11, [r14+rbx*4]
.Lmws_tok:
    mov rsi, [rsp]
    mov rdi, r10
    mov rcx, r15
    call dot
    vmovss [r11], xmm0
    lea r10, [r10+r15*4]
    lea r11, [r11+rbp*4]
    inc r9
    cmp r9, [rip+ntok]
    jb .Lmws_tok
    lea r12, [r12+r15*2]
    jmp .Lmws_row_done
.Lmws_row_q4:
    # Fast 2-row tiled path when ntok == 1 and >= 2 rows remain
    cmp qword ptr [rip+ntok], 1
    jne .Lmws_row_q4_mtok
    lea rax, [rbx+1]
    cmp rax, [rsp+8]
    jae .Lmws_row_q4_mtok
    mov rax, r15
    shr rax, 6
    imul rax, 36
    mov rdi, r12
    lea r8, [r12+rax]
    lea rsi, [rip+xperm]
    lea rdx, [rip+gsums]
    mov rcx, r15
    shr rcx, 6
    push rax
    call dot_q4_row2
    pop rax
    vmovss [r14+rbx*4], xmm0
    vmovss [r14+rbx*4+4], xmm1
    lea r12, [r12+rax*2]
    add rbx, 2
    jmp .Lmws_row
.Lmws_row_q4_mtok:
    xor r9d, r9d
    lea r10, [rip+xperm]
    lea r11, [r14+rbx*4]
.Lmws_tok_q4_4:
    lea rax, [r9+4]
    cmp rax, [rip+ntok]
    ja .Lmws_tok_q4
    push r9
    push r10
    push r11
    mov rdi, r12
    mov rsi, r10
    mov rax, r15
    shr rax, 6
    mov rcx, rax                    # groups
    imul rax, r9
    lea rdx, [rip+gsums]
    lea rdx, [rdx+rax*4]
    lea r8, [r15*4]                 # x_stride_bytes = in * 4
    lea r9, [rcx*4]                 # g_stride_bytes = groups * 4
    call dot_q4_row_4tok
    pop r11
    pop r10
    pop r9
    vmovss [r11], xmm0
    lea rax, [r11+rbp*4]
    vmovss [rax], xmm1
    lea rax, [rax+rbp*4]
    vmovss [rax], xmm2
    lea rax, [rax+rbp*4]
    vmovss [rax], xmm3
    lea rax, [r15*4]
    lea r10, [r10+rax*4]
    lea rax, [rbp*4]
    lea r11, [r11+rax*4]
    add r9, 4
    jmp .Lmws_tok_q4_4
.Lmws_tok_q4:
    cmp r9, [rip+ntok]
    jae .Lmws_tok_q4_done
    mov rdi, r12
    mov rsi, r10
    mov rax, r15
    shr rax, 6
    imul rax, r9
    lea rdx, [rip+gsums]
    lea rdx, [rdx+rax*4]
    mov rcx, r15
    shr rcx, 6
    call dot_q4_row
    vmovss [r11], xmm0
    lea r10, [r10+r15*4]
    lea r11, [r11+rbp*4]
    inc r9
    jmp .Lmws_tok_q4
.Lmws_tok_q4_done:
    mov rax, r15
    shr rax, 6
    imul rax, 36
    add r12, rax
.Lmws_row_done:
    inc rbx
    jmp .Lmws_row
.Lmws_done:
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

matmul:
    cmp qword ptr [rip+q4_mode], 0
    je .Lmm_no_prep
    push rdi
    push rsi
    push rdx
    push rcx
    push r8
    mov rdx, [rip+ntok]
    call prep_q4_x
    pop r8
    pop rcx
    pop rdx
    pop rsi
    pop rdi
.Lmm_no_prep:
    cmp qword ptr [rip+nthreads], 1
    ja .Lmm_mt
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov r15, rcx
    mov rbp, r8
    xor ebx, ebx
.Lmm_row:
    cmp qword ptr [rip+q4_mode], 0
    jne .Lmm_row_q4
    mov rsi, r12
    lea rdi, [rip+row]
    mov rcx, r15
    call bf16_to_f32
    xor r9d, r9d
    mov r10, r13
    lea r11, [r14+rbx*4]
.Lmm_tok:
    lea rsi, [rip+row]
    mov rdi, r10
    mov rcx, r15
    call dot
    vmovss [r11], xmm0
    lea r10, [r10+r15*4]
    lea r11, [r11+rbp*4]
    inc r9
    cmp r9, [rip+ntok]
    jb .Lmm_tok
    lea r12, [r12+r15*2]
    jmp .Lmm_row_done
.Lmm_row_q4:
    cmp qword ptr [rip+ntok], 1
    jne .Lmm_row_q4_mtok
    lea rax, [rbx+1]
    cmp rax, rbp
    jae .Lmm_row_q4_mtok
    mov rax, r15
    shr rax, 6
    imul rax, 36
    mov rdi, r12
    lea r8, [r12+rax]
    lea rsi, [rip+xperm]
    lea rdx, [rip+gsums]
    mov rcx, r15
    shr rcx, 6
    push rax
    call dot_q4_row2
    pop rax
    vmovss [r14+rbx*4], xmm0
    vmovss [r14+rbx*4+4], xmm1
    lea r12, [r12+rax*2]
    add rbx, 2
    cmp rbx, rbp
    jb .Lmm_row
    jmp .Lmm_epilogue
.Lmm_row_q4_mtok:
    xor r9d, r9d
    lea r10, [rip+xperm]
    lea r11, [r14+rbx*4]
.Lmm_tok_q4_4:
    lea rax, [r9+4]
    cmp rax, [rip+ntok]
    ja .Lmm_tok_q4
    push r9
    push r10
    push r11
    mov rdi, r12
    mov rsi, r10
    mov rax, r15
    shr rax, 6
    mov rcx, rax
    imul rax, r9
    lea rdx, [rip+gsums]
    lea rdx, [rdx+rax*4]
    lea r8, [r15*4]
    lea r9, [rcx*4]
    call dot_q4_row_4tok
    pop r11
    pop r10
    pop r9
    vmovss [r11], xmm0
    lea rax, [r11+rbp*4]
    vmovss [rax], xmm1
    lea rax, [rax+rbp*4]
    vmovss [rax], xmm2
    lea rax, [rax+rbp*4]
    vmovss [rax], xmm3
    lea rax, [r15*4]
    lea r10, [r10+rax*4]
    lea rax, [rbp*4]
    lea r11, [r11+rax*4]
    add r9, 4
    jmp .Lmm_tok_q4_4
.Lmm_tok_q4:
    cmp r9, [rip+ntok]
    jae .Lmm_tok_q4_done
    mov rdi, r12
    mov rsi, r10
    mov rax, r15
    shr rax, 6
    imul rax, r9
    lea rdx, [rip+gsums]
    lea rdx, [rdx+rax*4]
    mov rcx, r15
    shr rcx, 6
    call dot_q4_row
    vmovss [r11], xmm0
    lea r10, [r10+r15*4]
    lea r11, [r11+rbp*4]
    inc r9
    jmp .Lmm_tok_q4
.Lmm_tok_q4_done:
    mov rax, r15
    shr rax, 6
    imul rax, 36
    add r12, rax
.Lmm_row_done:
    inc rbx
    cmp rbx, rbp
    jb .Lmm_row
.Lmm_epilogue:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lmm_mt:
    push r12
    push r13
    mov [rip+job_W], rdi
    mov [rip+job_X], rsi
    mov [rip+job_Y], rdx
    mov [rip+job_in], rcx
    mov [rip+job_out], r8
    mov qword ptr [rip+job_op], 1
    mov dword ptr [rip+job_done], 0
    lock add dword ptr [rip+job_gen], 1
    mov eax, SYS_FUTEX
    lea rdi, [rip+job_gen]
    mov esi, FUTEX_WAKE_P
    mov edx, 0x7FFFFFFF
    syscall
    xor r12d, r12d                  # tid = 0
    lea r13, [rip+row]
    call matmul_worker_slice
    call wait_workers_done
    pop r13
    pop r12
    ret

rmsnorm_rows:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdi
    mov r14, rcx
    mov r15, r8
    mov rbx, rdx
    test rdx, rdx
    jz .Lrn_row
    mov rsi, rdx
    lea rdi, [rip+wvec]
    call bf16_to_f32
.Lrn_row:
    mov rsi, r12
    mov rdi, r12
    mov rcx, r14
    call dot
    vcvtsi2ss xmm1, xmm1, r14
    vdivss xmm0, xmm0, xmm1
    vaddss xmm0, xmm0, [rip+f_eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm1, [rip+f_one]
    vdivss xmm1, xmm1, xmm0
    vbroadcastss ymm1, xmm1
    xor ecx, ecx
    lea rdx, [rip+wvec]
.Lrn_col:
    vmulps ymm0, ymm1, [r12+rcx*4]
    test rbx, rbx
    jz .Lrn_store
    vmulps ymm0, ymm0, [rdx+rcx*4]
.Lrn_store:
    vmovups [r13+rcx*4], ymm0
    add rcx, 8
    cmp rcx, r14
    jb .Lrn_col
    lea r12, [r12+r14*4]
    lea r13, [r13+r14*4]
    dec r15
    jnz .Lrn_row
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

x87_pow2:
    fld st(0)
    frndint
    fxch
    fsub st(0), st(1)
    f2xm1
    fld1
    faddp
    fscale
    fstp st(1)
    ret

x87_exp:
    fldl2e
    fmulp
    jmp x87_pow2

freq_table:
    xor r10d, r10d
.Lft:
    lea eax, [r10+r10]
    mov [rip+scratch], eax
    mov [rip+scratch+4], r8d
    mov [rip+scratch+8], r9d
    fild dword ptr [rip+scratch]
    fidiv dword ptr [rip+scratch+4]
    fldl2t
    fmulp
    fimul dword ptr [rip+scratch+8]
    fchs
    call x87_pow2
    lea rax, [rip+invf]
    fstp dword ptr [rax+r10*4]
    inc r10d
    cmp r10d, ecx
    jb .Lft
    ret

angle_table:
    xor r8d, r8d
.Lat_pos:
    xor r9d, r9d
.Lat_j:
    cmp r9d, ecx
    jae .Lat_nope
    vcvtsi2ss xmm0, xmm0, r8d
    lea rax, [rip+invf]
    vmulss xmm0, xmm0, [rax+r9*4]
    vmovss [rip+scratch], xmm0
    fld dword ptr [rip+scratch]
    fsincos
    fstp dword ptr [rdi+r9*4]
    fstp dword ptr [rsi+r9*4]
    jmp .Lat_next
.Lat_nope:
    mov dword ptr [rdi+r9*4], 0x3f800000
    mov dword ptr [rsi+r9*4], 0
.Lat_next:
    inc r9d
    cmp r9d, edx
    jb .Lat_j
    lea rdi, [rdi+rdx*4]
    lea rsi, [rsi+rdx*4]
    inc r8
    cmp r8, CTX_MAX
    jb .Lat_pos
    ret

rope_tables:
    mov ecx, 128
    mov r8d, 256
    mov r9d, 4
    call freq_table
    lea rdi, [rip+cosS]
    lea rsi, [rip+sinS]
    mov ecx, 128
    mov edx, 128
    call angle_table
    mov ecx, 64
    mov r8d, 512
    mov r9d, 6
    call freq_table
    lea rdi, [rip+cosF]
    lea rsi, [rip+sinF]
    mov ecx, 64
    mov edx, 256
    call angle_table
    ret

rope_apply:
    push rbx
    mov rbx, [rip+c_half]
    xor r8d, r8d
.Lra_pos:
    mov rax, [rip+pos_base]
    add rax, r8
    imul rax, rbx
    shl rax, 2
    mov r10, [rip+c_cos]
    add r10, rax
    mov r11, [rip+c_sin]
    add r11, rax
    mov r9, rsi
.Lra_head:
    xor ecx, ecx
    lea rdx, [rdi+rbx*4]
.Lra_j:
    vmovups ymm0, [rdi+rcx*4]
    vmovups ymm1, [rdx+rcx*4]
    vmovups ymm2, [r10+rcx*4]
    vmovups ymm3, [r11+rcx*4]
    vmulps ymm4, ymm0, ymm2
    vmulps ymm5, ymm1, ymm3
    vsubps ymm4, ymm4, ymm5
    vmulps ymm5, ymm1, ymm2
    vmulps ymm6, ymm0, ymm3
    vaddps ymm5, ymm5, ymm6
    vmovups [rdi+rcx*4], ymm4
    vmovups [rdx+rcx*4], ymm5
    add ecx, 8
    cmp rcx, rbx
    jb .Lra_j
    lea rdi, [rdi+rbx*8]
    dec r9
    jnz .Lra_head
    inc r8
    cmp r8, [rip+ntok]
    jb .Lra_pos
    pop rbx
    ret

attention:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbp, [rip+c_hd]
    shl rbp, 2
    xor r12d, r12d
.Lat_t:
    mov rax, [rip+pos_base]
    add rax, r12
    mov [rip+c_abst], rax
    xor r13d, r13d
.Lat_h:
    mov rax, r12
    shl rax, 5
    add rax, r13
    imul rax, rbp
    lea rbx, [rip+q]
    add rbx, rax
    mov r14, r13
    mov rcx, [rip+c_gsh]
    shr r14, cl
    imul r14, rbp
    xor r15d, r15d
.Lat_score:
    mov rax, r15
    imul rax, [rip+c_nkv]
    shl rax, 2
    mov rdi, [rip+c_kv_k]
    add rdi, rax
    add rdi, r14
    mov rsi, rbx
    mov rcx, [rip+c_hd]
    call dot
    lea rax, [rip+scores]
    vmovss [rax+r15*4], xmm0
    inc r15
    cmp r15, [rip+c_abst]
    jbe .Lat_score
    lea rax, [rip+scores]
    vmovss xmm1, [rax]
    xor ecx, ecx
.Lat_max:
    vmaxss xmm1, xmm1, [rax+rcx*4]
    inc rcx
    cmp rcx, [rip+c_abst]
    jbe .Lat_max
    vxorps xmm2, xmm2, xmm2
    xor ecx, ecx
.Lat_exp:
    vmovss xmm0, [rax+rcx*4]
    vsubss xmm0, xmm0, xmm1
    vmovss [rip+scratch], xmm0
    fld dword ptr [rip+scratch]
    call x87_exp
    fstp dword ptr [rax+rcx*4]
    vaddss xmm2, xmm2, [rax+rcx*4]
    inc rcx
    cmp rcx, [rip+c_abst]
    jbe .Lat_exp
    mov rax, r12
    shl rax, 5
    add rax, r13
    imul rax, rbp
    lea rdi, [rip+att]
    add rdi, rax
    vxorps ymm0, ymm0, ymm0
    xor ecx, ecx
.Lat_zero:
    vmovups [rdi+rcx*4], ymm0
    add ecx, 8
    cmp ecx, [rip+c_hd]
    jb .Lat_zero
    xor r15d, r15d
.Lat_v:
    lea rax, [rip+scores]
    vmovss xmm0, [rax+r15*4]
    vdivss xmm0, xmm0, xmm2
    vbroadcastss ymm0, xmm0
    mov rax, r15
    imul rax, [rip+c_nkv]
    shl rax, 2
    mov rsi, [rip+c_kv_v]
    add rsi, rax
    add rsi, r14
    xor ecx, ecx
.Lat_acc:
    vmovups ymm1, [rdi+rcx*4]
    vfmadd231ps ymm1, ymm0, [rsi+rcx*4]
    vmovups [rdi+rcx*4], ymm1
    add ecx, 8
    cmp ecx, [rip+c_hd]
    jb .Lat_acc
    inc r15
    cmp r15, [rip+c_abst]
    jbe .Lat_v
    inc r13
    cmp r13, 32
    jb .Lat_h
    inc r12
    cmp r12, [rip+ntok]
    jb .Lat_t
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

geglu:
    lea rdi, [rip+g]
    lea rsi, [rip+u]
    imul rcx, [rip+ntok], FF
.Lgg:
    fld dword ptr [rdi]
    fld st(0)
    fmul st(0), st(0)
    fmul st(0), st(1)
    fmul qword ptr [rip+k_gelu_a]
    fadd st(0), st(1)
    fmul qword ptr [rip+k_gelu_c]
    fadd st(0), st(0)
    call x87_exp
    fld1
    faddp
    fld qword ptr [rip+k_two]
    fdiv st(0), st(1)
    fstp st(1)
    fld1
    fsub st(0), st(1)
    fstp st(1)
    fld1
    faddp
    fmulp
    fmul qword ptr [rip+k_half]
    fstp dword ptr [rdi]
    vmovss xmm0, [rdi]
    vmulss xmm0, xmm0, [rsi]
    vmovss [rdi], xmm0
    add rdi, 4
    add rsi, 4
    dec rcx
    jnz .Lgg
    ret

add_residual:
    lea rdi, [rip+x]
    lea rsi, [rip+tbuf]
    imul rcx, [rip+ntok], H
.Lres:
    vmovups ymm0, [rdi]
    vaddps ymm0, ymm0, [rsi]
    vmovups [rdi], ymm0
    add rdi, 32
    add rsi, 32
    sub rcx, 8
    jnz .Lres
    ret

.section .note.GNU-stack,"",@progbits
