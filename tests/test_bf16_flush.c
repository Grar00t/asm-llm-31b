/* Exhaustive 65,536-value AVX2 check for bf16_to_f32 exp==0 flush. */
#include <stdint.h>
#include <stdio.h>

static void run_bf16_to_f32(const uint16_t *src, uint32_t *dst, uint64_t n)
{
    static const uint32_t exp_mask = 0x7F800000U;
    __asm__ volatile (
        ".intel_syntax noprefix\n\t"
        "vpbroadcastd ymm2, dword ptr [%3]\n\t"
        "vpxor ymm4, ymm4, ymm4\n\t"
        "1:\n\t"
        "vpmovzxwd ymm0, [rsi]\n\t"
        "vpslld ymm0, ymm0, 16\n\t"
        "vpand ymm3, ymm0, ymm2\n\t"
        "vpcmpeqd ymm3, ymm3, ymm4\n\t"
        "vpandn ymm0, ymm3, ymm0\n\t"
        "vmovups [rdi], ymm0\n\t"
        "add rsi, 16\n\t"
        "add rdi, 32\n\t"
        "sub rcx, 8\n\t"
        "jnz 1b\n\t"
        "vzeroupper\n\t"
        ".att_syntax prefix\n\t"
        : "+S"(src), "+D"(dst), "+c"(n)
        : "r"(&exp_mask)
        : "ymm0", "ymm2", "ymm3", "ymm4", "memory", "cc"
    );
}

int main(void)
{
    static uint16_t in[65536];
    static uint32_t out[65536];
    uint32_t flushed = 0U, preserved = 0U;

    for (uint32_t i = 0U; i < 65536U; ++i) {
        in[i] = (uint16_t)i;
    }
    run_bf16_to_f32(in, out, 65536U);

    for (uint32_t i = 0U; i < 65536U; ++i) {
        const uint32_t exp = (i >> 7) & 0xFFU;
        const uint32_t want = (exp == 0U) ? 0U : (i << 16);
        if (out[i] != want) {
            fprintf(stderr, "FAIL bf16=0x%04x got=0x%08x want=0x%08x\n", i, out[i], want);
            return 1;
        }
        if (exp == 0U) {
            flushed++;
        } else {
            preserved++;
        }
    }
    printf("BF16_EXHAUSTIVE_65536=PASS flushed=%u preserved=%u neg_zero=0x%08x min_sub=0x%08x min_norm=0x%08x\n",
           flushed, preserved, out[0x8000], out[0x0001], out[0x0080]);
    return 0;
}
