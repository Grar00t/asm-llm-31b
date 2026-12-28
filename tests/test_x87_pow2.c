/* Precision check for x87_pow2 frequency table with theta=1e6 and head_dim=512. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>

static float x87_inv_freq(int j, int hd, int log10_theta)
{
    int two_j = 2 * j;
    float out = 0.0f;
    __asm__ volatile (
        ".intel_syntax noprefix\n\t"
        "fild dword ptr [%1]\n\t"
        "fidiv dword ptr [%2]\n\t"
        "fldl2t\n\t"
        "fmulp\n\t"
        "fimul dword ptr [%3]\n\t"
        "fchs\n\t"
        "fld st(0)\n\t"
        "frndint\n\t"
        "fxch\n\t"
        "fsub st(0), st(1)\n\t"
        "f2xm1\n\t"
        "fld1\n\t"
        "faddp\n\t"
        "fscale\n\t"
        "fstp st(1)\n\t"
        "fstp dword ptr [%0]\n\t"
        ".att_syntax prefix\n\t"
        :
        : "r"(&out), "r"(&two_j), "r"(&hd), "r"(&log10_theta)
        : "st", "st(1)", "st(2)", "memory", "cc"
    );
    return out;
}

int main(void)
{
    double max_rel = 0.0;
    for (int j = 0; j < 64; ++j) {
        const float got = x87_inv_freq(j, 512, 6);
        const double ref = pow(1e6, -2.0 * (double)j / 512.0);
        const double rel = fabs((double)got - ref) / ref;
        if (!isfinite(got) || rel > 1e-6) {
            fprintf(stderr, "FAIL j=%d got=%.9g ref=%.9g rel=%.3e\n", j, (double)got, ref, rel);
            return 1;
        }
        if (rel > max_rel) {
            max_rel = rel;
        }
    }
    printf("X87_POW2_THETA_1E6=PASS hd512_j0=%.9g hd512_j63=%.9g max_rel=%.3e\n",
           (double)x87_inv_freq(0, 512, 6), (double)x87_inv_freq(63, 512, 6), max_rel);
    return 0;
}
