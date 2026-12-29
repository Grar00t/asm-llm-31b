    .intel_syntax noprefix
    .include "tests/q4_bench_data.inc"
    .text
    .globl _start

.macro CHUNK boff, xoff, acce, acco
    vmovq       xmm4, [rdi + \boff]
    vpmovzxbd   ymm4, xmm4
    vpand       ymm5, ymm4, [rip + mask15]
    vpsrld      ymm6, ymm4, 4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vmulps      ymm5, ymm5, ymm2
    vmulps      ymm6, ymm6, ymm2
    vfmadd231ps \acce, ymm5, [rsi + \xoff]
    vfmadd231ps \acco, ymm6, [rsi + \xoff + 128]
.endm

dot_q4_row:
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9
    vxorps      ymm10, ymm10, ymm10
    vxorps      xmm11, xmm11, xmm11
.Lgroup:
    mov         eax, [rdi]
    vmovd       xmm1, eax
    vcvtph2ps   ymm1, xmm1
    vbroadcastss ymm2, xmm1
    vpermilps   xmm3, xmm1, 1
    vbroadcastss ymm3, xmm3
    movss       xmm12, [rdx]
    vfmadd231ss xmm11, xmm3, xmm12
    CHUNK 4, 0, ymm7, ymm8
    CHUNK 12, 32, ymm9, ymm10
    CHUNK 20, 64, ymm7, ymm8
    CHUNK 28, 96, ymm9, ymm10
    add         rdi, 36
    add         rsi, 256
    add         rdx, 4
    dec         rcx
    jnz         .Lgroup
    vaddps      ymm7, ymm7, ymm8
    vaddps      ymm9, ymm9, ymm10
    vaddps      ymm7, ymm7, ymm9
    vextractf128 xmm8, ymm7, 1
    vaddps      xmm7, xmm7, xmm8
    vhaddps     xmm7, xmm7, xmm7
    vhaddps     xmm7, xmm7, xmm7
    addss       xmm7, xmm11
    vmovaps     xmm0, xmm7
    ret

# gemv_q4(rdi=blocks, rsi=x_perm, rdx=group_sums, rcx=groups,
#         r8=rows, r9=out)
gemv_q4:
    push        rbx
    push        r12
    push        r13
    push        r14
    push        r15
    push        rbp
    mov         rbx, rdi
    mov         r12, rsi
    mov         r13, rdx
    mov         r14, rcx
    mov         r15, r8
    mov         rbp, r9
.Lrow:
    mov         rdi, rbx
    mov         rsi, r12
    mov         rdx, r13
    mov         rcx, r14
    call        dot_q4_row
    movss       [rbp], xmm0
    add         rbp, 4
    mov         rax, r14
    imul        rax, 36
    add         rbx, rax
    dec         r15
    jnz         .Lrow
    pop         rbp
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbx
    ret

run_gemv:
    mov         rdi, rbx
    lea         rsi, [rip + x_perm]
    lea         rdx, [rip + group_sums]
    mov         ecx, 84
    mov         r8d, 21504
    lea         r9, [rip + out]
    jmp         gemv_q4

_start:
    lea         rdi, [rip + path]
    cmp         qword ptr [rsp], 2
    jb          .Lopen_q4
    mov         rdi, [rsp + 16]
.Lopen_q4:
    mov         eax, 2
    xor         esi, esi
    xor         edx, edx
    syscall
    test        rax, rax
    js          .Lfail
    mov         r12, rax
    mov         eax, 9
    xor         edi, edi
    mov         rsi, 17269264384
    mov         edx, 1
    mov         r10d, 2
    mov         r8, r12
    xor         r9d, r9d
    syscall
    test        rax, rax
    js          .Lfail
    lea         rbx, [rax + GATE_OFF]
    call        run_gemv
    mov         eax, 228
    mov         edi, 1
    lea         rsi, [rip + start_ts]
    syscall
    mov         r14d, 20
.Lrep:
    call        run_gemv
    dec         r14d
    jnz         .Lrep
    mov         eax, 228
    mov         edi, 1
    lea         rsi, [rip + end_ts]
    syscall
    mov         rax, [rip + end_ts]
    sub         rax, [rip + start_ts]
    imul        rax, 1000000000
    mov         rcx, [rip + end_ts + 8]
    sub         rcx, [rip + start_ts + 8]
    add         rax, rcx
    mov         [rip + outbuf + 16], rax
    movss       xmm0, [rip + out]
    movss       [rip + outbuf], xmm0
    movss       xmm0, [rip + out + 43008]
    movss       [rip + outbuf + 4], xmm0
    movss       xmm0, [rip + out + 86012]
    movss       [rip + outbuf + 8], xmm0
    mov         eax, 1
    mov         edi, 1
    lea         rsi, [rip + outbuf]
    mov         edx, 24
    syscall
    mov         eax, 60
    xor         edi, edi
    syscall
.Lfail:
    mov         eax, 60
    mov         edi, 1
    syscall

    .section .rodata
    .balign 32
mask15:
    .long 15,15,15,15,15,15,15,15
path:
    .asciz "gemma4-31b-q4g64.g4q"

    .section .bss
    .balign 32
out:
    .skip 86016
start_ts:
    .skip 16
end_ts:
    .skip 16
outbuf:
    .skip 24
