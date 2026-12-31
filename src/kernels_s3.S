/* ESP32-S3 PIE (128-bit SIMD) kernels. C equivalents live in rnnoise.c. */

#include "sdkconfig.h"
#ifdef CONFIG_IDF_TARGET_ESP32S3

    .text
    .align 4

/* int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24)
 * sum(x[i]*y[i]) >> 6 over 24*n24 samples. x 16-byte aligned, y any.
 * Reads up to 48 bytes past the end of x and y.
 * q0-q2 rotate through (aligned y, y pair for the next shift). */
    .global rnn_dot16
    .type rnn_dot16, @function
rnn_dot16:
    entry   a1, 16
    movi.n  a5, 6
    ee.zero.accx
    ee.ld.128.usar.ip q0, a3, 16
    ee.vld.128.ip   q1, a3, 16
    ee.src.q.ld.ip  q2, a3, 16, q0, q1
    ee.vld.128.ip   q3, a2, 16
    ee.vld.128.ip   q4, a2, 16
    ee.vld.128.ip   q5, a2, 16
    loopnez a4, 1f
    ee.vmulas.s16.accx.ld.ip.qup q0, a3, 16, q0, q3, q1, q2
    ee.vld.128.ip   q3, a2, 16
    ee.vmulas.s16.accx.ld.ip.qup q1, a3, 16, q1, q4, q2, q0
    ee.vld.128.ip   q4, a2, 16
    ee.vmulas.s16.accx.ld.ip.qup q2, a3, 16, q2, q5, q0, q1
    ee.vld.128.ip   q5, a2, 16
1:
    ee.srs.accx a2, a5, 0
    retw.n
    .size rnn_dot16, . - rnn_dot16

/* void rnn_matvec8(int32_t *out, const int8_t *w, const int8_t *x,
 *                  int rows, int n32)
 * out[r] = sum(w[r][i] * x[i]) over 32*n32 columns.
 * All inputs 16-byte aligned. Reads up to 32 bytes past x, 16 past w. */
    .align 4
    .global rnn_matvec8
    .type rnn_matvec8, @function
rnn_matvec8:
    entry   a1, 16
    movi.n  a11, 0
    ee.vld.128.ip   q0, a3, 16
2:
    ee.zero.accx
    mov.n   a8, a4
    ee.vld.128.ip   q1, a8, 16
    ee.vld.128.ip   q3, a8, 16
    loopnez a6, 1f
    ee.vmulas.s8.accx.ld.ip q2, a3, 16, q0, q1
    ee.vld.128.ip   q1, a8, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q2, q3
    ee.vld.128.ip   q3, a8, 16
1:
    ee.srs.accx a10, a11, 0
    addi.n  a5, a5, -1
    s32i.n  a10, a2, 0
    addi.n  a2, a2, 4
    bnez    a5, 2b
    retw.n
    .size rnn_matvec8, . - rnn_matvec8

/* void rnn_matvec4(int32_t *out, const int8_t *w, const int8_t *x,
 *                  int rows, int n32)
 * 4-bit weights, two to a byte, so 16 bytes of w for each 32 of x:
 * out[r] = 16 * sum(high * x[i] + low * x[i + 16]), for each half of w[r][i].
 * All inputs 16-byte aligned. Reads up to 16 bytes past w and x.
 * ee.andq drops the low weight of each byte. ee.vmul by 16 keeps the low 8 bits,
 * which drops the high one.
 * Loads are fused into the multiplies, so 32 columns take 4 instructions. */
    .macro mac4 next=a8, step=16
    ee.andq                 q4, q0, q6
    ee.vmul.s8.ld.incp      q2, a8, q3, q0, q7
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q4, q1
    ee.vmulas.s8.accx.ld.ip q1, \next, \step, q3, q2
    .endm

    .align 4
    .global rnn_matvec4
    .type rnn_matvec4, @function
rnn_matvec4:
    entry   a1, 16
    movi    a8, 0x10101010
    ee.movi.32.q    q7, a8, 0
    ee.movi.32.q    q7, a8, 1
    ee.movi.32.q    q7, a8, 2
    ee.movi.32.q    q7, a8, 3
    movi            a8, 0xf0f0f0f0
    ee.movi.32.q    q6, a8, 0
    ee.movi.32.q    q6, a8, 1
    ee.movi.32.q    q6, a8, 2
    ee.movi.32.q    q6, a8, 3
    ssai    0                   /* ee.vmul shifts by this */
    movi.n  a11, 0
    ee.vld.128.ip   q0, a3, 16
    bnei    a6, 4, 2f

    /* 128 columns, as in every GRU: the loop is over rows, and the last load
     * is already the start of x again. */
    addi    a8, a4, 16
    ee.vld.128.ip   q1, a4, 0
    loopnez a5, 3f
    ee.zero.accx
    mac4
    mac4
    mac4
    mac4    a4, 0
    ee.srs.accx a10, a11, 0
    addi    a8, a8, -112
    s32i.n  a10, a2, 0
    addi.n  a2, a2, 4
3:
    retw.n

2:
    ee.zero.accx
    mov.n   a8, a4
    ee.vld.128.ip   q1, a8, 16
    loopnez a6, 1f
    mac4
1:
    ee.srs.accx a10, a11, 0
    addi.n  a5, a5, -1
    s32i.n  a10, a2, 0
    addi.n  a2, a2, 4
    bnez    a5, 2b
    retw.n
    .size rnn_matvec4, . - rnn_matvec4

#endif
