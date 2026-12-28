    .intel_syntax noprefix
    .text
    .globl _start

# dot_q4_row(rdi=blocks, rsi=x_perm, rdx=group_sums, rcx=groups)
# x_perm per group: 32 evens then 32 odds. Returns xmm0.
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

_start:
    lea         rdi, [rip + row_blocks]
    lea         rsi, [rip + x_perm]
    lea         rdx, [rip + group_sums]
    mov         ecx, 84
    call        dot_q4_row
    movss       [rip + outbuf], xmm0
    mov         eax, 1
    mov         edi, 1
    lea         rsi, [rip + outbuf]
    mov         edx, 4
    syscall
    mov         eax, 60
    xor         edi, edi
    syscall

    .section .bss
outbuf:
    .skip 4

    .section .rodata
    .balign 32
mask15:
    .long 15,15,15,15,15,15,15,15

    .include "tests/q4_row_data.inc"
