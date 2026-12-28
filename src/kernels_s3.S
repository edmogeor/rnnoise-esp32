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

/* One row times one activation byte plane, result in \res. a9 = weights. */
    .macro row_pass plane, res
    ee.zero.accx
    mov.n   a8, \plane
    ee.vld.128.ip   q0, a9, 16
    ee.vld.128.ip   q1, a8, 16
    ee.vld.128.ip   q3, a8, 16
    loopnez a7, 1f
    ee.vmulas.s8.accx.ld.ip q2, a9, 16, q0, q1
    ee.vld.128.ip   q1, a8, 16
    ee.vmulas.s8.accx.ld.ip q0, a9, 16, q2, q3
    ee.vld.128.ip   q3, a8, 16
1:
    ee.srs.accx \res, a11, 0
    .endm

/* void rnn_matvec(int32_t *out, const int8_t *w, const int8_t *hi,
 *                 const int8_t *lo, int rows, int n32)
 * out[r] = sum(w[r][i] * (256*hi[i] + lo[i])) over 32*n32 columns.
 * All inputs 16-byte aligned. Reads up to 32 bytes past hi/lo, 16 past w. */
    .align 4
    .global rnn_matvec
    .type rnn_matvec, @function
rnn_matvec:
    entry   a1, 16
    movi.n  a11, 0
2:
    mov.n   a9, a3
    row_pass a4, a10
    mov.n   a9, a3
    row_pass a5, a12
    addi    a3, a9, -16
    slli    a10, a10, 8
    add.n   a10, a10, a12
    s32i.n  a10, a2, 0
    addi.n  a2, a2, 4
    addi.n  a6, a6, -1
    bnez    a6, 2b
    retw.n
    .size rnn_matvec, . - rnn_matvec

#endif
