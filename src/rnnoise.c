/* RNNoise for ESP32-S3, derived from xiph/rnnoise v0.1.1 and v0.2.
 *
 * Copyright (c) 2024 Jean-Marc Valin, 2017 Mozilla, 2007-2017 Jean-Marc Valin,
 * 2005-2017 Xiph.Org Foundation, 2003-2004 Mark Borgerding,
 * 2018 Gregor Richards. BSD 3-clause, see LICENSE.
 */

/* Set here so that ESP-IDF and Arduino builds come out the same. sched-pressure
 * keeps the FFT from running out of registers. */
#ifdef __XTENSA__
#pragma GCC optimize("O2", "sched-pressure", "no-math-errno", "no-trapping-math")
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rnnoise.h"
#include "weights.h"

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "sdkconfig.h"
#endif

#define FRAME 480
#define WIN (2 * FRAME)
#define NB 32             /* bands */
#define TOP_BIN 400       /* 20 kHz, bins from here up are always muted */
#define N_FEAT (2 * NB + 1)
#define N_CONV 96         /* network layer sizes */
#define N_GRU 128
#define N_CAT (4 * N_GRU)
#define HIST (4 * FRAME)  /* ring of whole frames, needs >= WIN + 768 */
#define DEC (HIST / 2)    /* same ring at 24 kHz */
#define MAXP 384          /* max pitch period at 24 kHz */
#define MINP 30
#define CORR 480          /* correlation length at 24 kHz */
#define PBUF (MAXP + CORR)
#define COARSE_LAGS 147
#define FINE_LAGS 294
#define AC_BLOCK 48
#define PAD 32            /* SIMD kernels read a little past the end */

/* Spectra carry this extra power, it lets one window table hold the FFT
 * scaling for both directions: 2 * WIN * WIN_SCALE^2 == 1. */
#define SPEC_POWER (2 * WIN)

/* The paired load ignores the low address bits, so 8-byte alignment is vital. */
typedef struct { float r, i; } __attribute__((aligned(8))) cpx;

/* Working memory, always internal RAM. Members of a union are never needed at
 * the same time. */
typedef union {
    struct {                        /* audio */
        cpx X[FRAME] __attribute__((aligned(16)));
        union {
            cpx P[FRAME];
            struct {                /* until the pitch is known */
                int16_t pb[PBUF + PAD] __attribute__((aligned(16)));
                int16_t pb2[PBUF / 2 + PAD] __attribute__((aligned(16)));
            };
        } __attribute__((aligned(16)));
        union {
            cpx tmp[FRAME];         /* FFT, pitch_prepare */
            struct {                /* find_pitch, after pitch_prepare */
                float yy[MAXP + 1], xc[FINE_LAGS];
            };
        } __attribute__((aligned(16)));
    };
    struct {                        /* neural net */
        int8_t in[3 * N_CONV + PAD] __attribute__((aligned(16)));
        int8_t cat[2][N_CAT + PAD] __attribute__((aligned(16)));
                                    /* conv2 and GRU outputs, see pack() */
        int32_t acc[2][3 * N_GRU], rec[3 * N_GRU];
        float x[N_GRU];
    };
} scratch;

/* An analysed frame. The net looks one frame ahead, so these wait their turn, in
 * 16 bits with a scale for each band. */
typedef struct {
    int16_t X[TOP_BIN][2], P[TOP_BIN][2];
    float x_scale[NB + 1], p_scale[NB + 1];
    float Ex[NB], Ep[NB], Exp[NB];
} spectrum;

/* Kept between calls, in PSRAM if there is any. */
struct DenoiseState {
    scratch *w;
    float hist[HIST + 2]; /* high-passed input at 48 kHz, [HIST] mirrors [0] */
    float dec[DEC];       /* and at 24 kHz */
    float synth[FRAME];
    spectrum spec[3];     /* ring, [cur] is the oldest */
    float feat[4][N_FEAT];                              /* conv inputs, 2 old */
    int8_t mid[4][N_CONV] __attribute__((aligned(16))); /* and 2 new frames */
    float gru[3][N_GRU];
    int8_t gru8[3][N_GRU] __attribute__((aligned(16))); /* the same, packed */
    float ac[DEC / AC_BLOCK][5]; /* autocorrelation of each block of dec */
    float lastg[NB];
    float hp[2], last_x, last_gain;
    int last_period, frame, cur;
};

/* A PSRAM copy shared by all states, or the original in flash. */
static const weights_t *weights = &flash_weights;
static int users;

static const uint16_t band[NB + 2] = {
    0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47, 53, 60, 68, 77,
    87, 98, 110, 124, 140, 157, 176, 198, 223, 251, 282, 317, 356, 400
};

#define TANH_MAX 8     /* +-1 beyond this */
#define TANH_STEPS 16  /* per unit */

/* Built once by init_tables(). */
static float window[FRAME], dct_tab[NB][NB / 2], band_inv[NB + 1];
static float tanh_tab[2 * TANH_MAX * TANH_STEPS + 1];
static cpx tw1[120][3], tw2[30][3], tw3[6][4], tw_real[FRAME / 2 + 1];
static int tables_ready;

/* ---------- SIMD kernels, see kernels_s3.S for the contracts ---------- */

int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24);
void rnn_matvec8(int32_t *out, const int8_t *w, const int8_t *x, int rows, int n32);
void rnn_matvec4(int32_t *out, const int8_t *w, const int8_t *x, int rows, int n32);

#ifndef CONFIG_IDF_TARGET_ESP32S3
int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24)
{
    int64_t s = 0;
    for (int i = 0; i < 24 * n24; i++) s += x[i] * y[i];
    return s >> 6;
}

void rnn_matvec8(int32_t *out, const int8_t *w, const int8_t *x, int rows, int n32)
{
    for (; rows--; w += 32 * n32) {
        int32_t s = 0;
        for (int i = 0; i < 32 * n32; i++) s += w[i] * x[i];
        *out++ = s;
    }
}

void rnn_matvec4(int32_t *out, const int8_t *w, const int8_t *x, int rows, int n32)
{
    for (; rows--; w += 16 * n32) {
        int32_t s = 0;
        for (int i = 0; i < 16 * n32; i++) {
            int j = i + (i & ~15);  /* skips the second half of each 32 */
            s += w[i] * x[j] + (int8_t)(16 * w[i]) * x[j + 16];
        }
        *out++ = s;
    }
}
#endif

/* ---------- FFT ---------- */

/* Complex load/store with post-increment (in elements). On the S3 this is one
 * instruction for both floats. Volatile keeps them ordered, FENCE keeps them
 * ordered against plain C accesses. */
#ifdef CONFIG_IDF_TARGET_ESP32S3
#define LD(c, p, step) __asm__ volatile("ee.ldf.64.ip %1, %0, %2, %3" \
    : "=f"((c).r), "=f"((c).i), "+r"(p) : "i"((step) * 8))
#define ST(c, p, step) __asm__ volatile("ee.stf.64.ip %2, %1, %0, %3" \
    : "+r"(p) : "f"((c).r), "f"((c).i), "i"((step) * 8))
#define FENCE() __asm__ volatile("" ::: "memory")
#else
#define LD(c, p, step) ((c) = *(p), (p) += (step))
#define ST(c, p, step) (*(p) = (c), (p) += (step))
#define FENCE()
#endif

#define INLINE static inline __attribute__((always_inline))

/* fmaxf and fminf are library calls on this target */
INLINE float maxf(float a, float b) { return a > b ? a : b; }
INLINE float minf(float a, float b) { return a < b ? a : b; }

INLINE cpx add(cpx a, cpx b) { return (cpx){a.r + b.r, a.i + b.i}; }
INLINE cpx sub(cpx a, cpx b) { return (cpx){a.r - b.r, a.i - b.i}; }
INLINE cpx mul(cpx a, cpx b)
{
    return (cpx){a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
/* a - i*b and a + i*b */
INLINE cpx sub_i(cpx a, cpx b) { return (cpx){a.r + b.i, a.i - b.r}; }
INLINE cpx add_i(cpx a, cpx b) { return (cpx){a.r - b.i, a.i + b.r}; }

/* Stockham radix-4 pass, s = stride, m = number of twiddle sets. */
INLINE void pass4(cpx *restrict out, const cpx *in, const cpx *w,
                  const int s, const int m)
{
    for (int p = 0; p < m; p++, out += 3 * s) {
        cpx w1, w2, w3;
        LD(w1, w, 1); LD(w2, w, 1); LD(w3, w, 1);
        for (int q = 0; q < s; q++) {
            cpx a, b, c, d;
            LD(a, in, 120); LD(b, in, 120); LD(c, in, 120); LD(d, in, 0);
            in -= 359;
            cpx e = add(a, c), f = sub(a, c), g = add(b, d), h = sub(b, d);
            a = add(e, g);
            b = mul(sub_i(f, h), w1);
            c = mul(sub(e, g), w2);
            d = mul(add_i(f, h), w3);
            ST(a, out, s); ST(b, out, s); ST(c, out, s); ST(d, out, 0);
            out -= 3 * s - 1;
        }
    }
}

INLINE void pass5(cpx *restrict out, const cpx *in, const cpx *w,
                  const int s, const int m)
{
    const float c1 = .309016994f, c2 = -.809016994f;
    const float s1 = .951056516f, s2 = .587785252f;
    for (int p = 0; p < m; p++, out += 4 * s, w += 4) {
        for (int q = 0; q < s; q++) {
            cpx a, b, c, d, e;
            LD(a, in, 96); LD(b, in, 96); LD(c, in, 96); LD(d, in, 96);
            LD(e, in, 0);
            in -= 383;
            cpx t1 = add(b, e), t3 = sub(b, e), t2 = add(c, d), t4 = sub(c, d);
            cpx m1 = {a.r + c1 * t1.r + c2 * t2.r, a.i + c1 * t1.i + c2 * t2.i};
            cpx m2 = {a.r + c2 * t1.r + c1 * t2.r, a.i + c2 * t1.i + c1 * t2.i};
            a = add(a, add(t1, t2));
            ST(a, out, s);
            cpx n1 = {s1 * t3.r + s2 * t4.r, s1 * t3.i + s2 * t4.i};
            cpx n2 = {s2 * t3.r - s1 * t4.r, s2 * t3.i - s1 * t4.i};
            b = mul(sub_i(m1, n1), w[0]);
            c = mul(sub_i(m2, n2), w[1]);
            d = mul(add_i(m2, n2), w[2]);
            e = mul(add_i(m1, n1), w[3]);
            ST(b, out, s); ST(c, out, s); ST(d, out, s); ST(e, out, 0);
            out -= 4 * s - 1;
        }
    }
}

INLINE void dft3(cpx *a, cpx *b, cpx *c)
{
    const float h = .866025404f;
    cpx t = add(*b, *c), d = sub(*b, *c);
    cpx m = {a->r - .5f * t.r, a->i - .5f * t.i};
    *a = add(*a, t);
    *b = (cpx){m.r + h * d.i, m.i - h * d.r};
    *c = (cpx){m.r - h * d.i, m.i + h * d.r};
}

/* Last pass, no twiddles: radix 6 as 2x3 prime-factor. */
INLINE void pass6(cpx *restrict out, const cpx *in)
{
    for (int q = 0; q < 80; q++) {
        cpx a, b, c, d, e, f;
        LD(a, in, 80); LD(b, in, 80); LD(c, in, 80);
        LD(d, in, 80); LD(e, in, 80); LD(f, in, 0);
        in -= 399;
        dft3(&a, &c, &e);
        dft3(&d, &f, &b);
        cpx y0 = add(a, d), y1 = sub(c, f), y2 = add(e, b);
        cpx y3 = sub(a, d), y4 = add(c, f), y5 = sub(e, b);
        ST(y0, out, 80); ST(y1, out, 80); ST(y2, out, 80);
        ST(y3, out, 80); ST(y4, out, 80); ST(y5, out, 0);
        out -= 399;
    }
}

/* In-place forward complex FFT, unnormalised. */
static __attribute__((noinline)) void fft480(cpx *a, cpx *tmp)
{
    FENCE();
    pass4(tmp, a, tw1[0], 1, 120);
    pass4(a, tmp, tw2[0], 4, 30);
    pass5(tmp, a, tw3[0], 16, 6);
    pass6(a, tmp);
    FENCE();
}

/* n is even, inc is the window direction */
INLINE void window_run(cpx *z, const float *x, const float *w, int n, const int inc)
{
    for (const float *e = x + n; x < e; x += 2, w += 2 * inc) {
        cpx c = {x[0] * w[0], x[1] * w[inc]};
        ST(c, z, 1);
    }
}

/* Windowed real FFT of WIN samples from the ring, starting at ring index s.
 * Bins from TOP_BIN up are not valid. */
static void forward(DenoiseState *st, cpx *Z, int s)
{
    FENCE();
    for (int i = 0; i < WIN;) {
        int n = (i < FRAME ? FRAME : WIN) - i;
        /* An odd run up to the wrap takes one more sample from the mirror. */
        if (n > HIST - s) n = (HIST - s + 1) & ~1;
        if (i < FRAME) window_run(Z + i / 2, st->hist + s, window + i, n, 1);
        else window_run(Z + i / 2, st->hist + s, window + WIN - 1 - i, n, -1);
        i += n;
        s += n;
        if (s >= HIST) s -= HIST;
    }
    FENCE();
    fft480(Z, st->w->tmp);

    cpx z0 = Z[0];
    Z[0] = (cpx){2 * (z0.r + z0.i), 0};
    cpx *lo = Z + 1, *hi = Z + FRAME - 1;
    const cpx *tw = tw_real + 1;
    FENCE();
    for (int k = 0; k < FRAME - TOP_BIN; k++) { /* the same without the muted bin */
        cpx a, b, w;
        LD(a, lo, 0); LD(b, hi, -1); LD(w, tw, 1);
        cpx e = {a.r + b.r, a.i - b.i};
        a = add(e, mul((cpx){a.i + b.i, b.r - a.r}, w));
        ST(a, lo, 1);
    }
    for (int k = FRAME - TOP_BIN; k < FRAME / 2; k++) {
        cpx a, b, w;
        LD(a, lo, 0); LD(b, hi, 0); LD(w, tw, 1);
        cpx e = {a.r + b.r, a.i - b.i};
        cpx o = mul((cpx){a.i + b.i, b.r - a.r}, w);
        b = (cpx){e.r - o.r, o.i - e.i};
        a = add(e, o);
        ST(b, hi, -1); ST(a, lo, 1);
    }
    FENCE();
}

/* Rounds, and limits what goes past the int16 range. */
INLINE int16_t to_pcm(float x)
{
    int v = (int)(x + 32768.5f) - 32768;
    return v > 32767 ? 32767 : v < -32768 ? -32768 : v;
}

/* Inverse real FFT, window and overlap-add. Destroys X, and takes it as zero
 * from TOP_BIN up. Swapping re/im on both sides turns the forward FFT into an
 * inverse one. */
static void synthesis(DenoiseState *st, int16_t *out, cpx *X)
{
    X[0].i = X[0].r;
    cpx *lo = X + 1, *hi = X + FRAME - 1;
    const cpx *tw = tw_real + 1;
    FENCE();
    for (int k = 0; k < FRAME - TOP_BIN; k++) { /* the same with b = 0 */
        cpx a, b, w;
        LD(a, lo, 0); LD(w, tw, 1);
        cpx t = {a.r * w.i - a.i * w.r, a.r * w.r + a.i * w.i};
        b = (cpx){t.i - a.i, a.r - t.r};
        a = (cpx){a.i + t.i, a.r + t.r};
        ST(b, hi, -1); ST(a, lo, 1);
    }
    for (int k = FRAME - TOP_BIN; k < FRAME / 2; k++) {
        cpx a, b, w;
        LD(a, lo, 0); LD(b, hi, 0); LD(w, tw, 1);
        cpx s = {a.r + b.r, a.i - b.i}, d = {a.r - b.r, a.i + b.i};
        cpx t = {d.r * w.i - d.i * w.r, d.r * w.r + d.i * w.i};
        b = (cpx){t.i - s.i, s.r - t.r};
        a = (cpx){s.i + t.i, s.r + t.r};
        ST(b, hi, -1); ST(a, lo, 1);
    }
    FENCE();
    fft480(X, st->w->tmp);
    const cpx *x = X;
    for (int i = 0; i < FRAME; i += 2, x++) {
        out[i] = to_pcm(x->i * window[i] + st->synth[i]);
        out[i + 1] = to_pcm(x->r * window[i + 1] + st->synth[i + 1]);
    }
    for (int i = 0; i < FRAME; i += 2, x++) {
        st->synth[i] = x->i * window[FRAME - 1 - i];
        st->synth[i + 1] = x->r * window[FRAME - 2 - i];
    }
}

/* ---------- band helpers ---------- */

/* Triangular bands, plus half of one at each end that band_finish() merges into
 * its neighbour. s = plain sum over band i, f = sum weighted by bin index */
INLINE void band_add(float *e, int i, float s, float f)
{
    f *= band_inv[i];
    e[i] += s - f;
    e[i + 1] = f;
}

INLINE void band_finish(float *out, float *e)
{
    e[1] = (e[0] + e[1]) * (2.f / 3);
    e[NB] = (e[NB] + e[NB + 1]) * (2.f / 3);
    for (int i = 0; i < NB; i++) out[i] = e[i + 1] * (1.f / SPEC_POWER);
}

/* Stores a band with the given power sum in 16 bits. Returns its scale, a power of
 * two so that nothing needs a root or a division. */
INLINE float store(int16_t (*to)[2], const cpx *x, int n, float power)
{
    union { float f; int32_t i; } p = {power}, up, down;
    int e = (((p.i >> 23) - 125) >> 1) - 15;   /* |x| < 2^(e + 15) */
    up.i = (127 - e) << 23;
    down.i = (127 + e) << 23;
    for (int k = 0; k < n; k++, to++) {
        cpx v;
        LD(v, x, 1);
        (*to)[0] = (int)(v.r * up.f);
        (*to)[1] = (int)(v.i * up.f);
    }
    return down.f;
}

static void energy(spectrum *d, const cpx *X)
{
    float e[NB + 2] = {0};
    for (int i = 0; i <= NB; i++) {
        float s = 0, f = 0, j = 0;
        for (int k = band[i]; k < band[i + 1]; k++, j += 1) {
            cpx x;
            LD(x, X, 1);
            float t = x.r * x.r + x.i * x.i;
            s += t;
            f += t * j;
        }
        band_add(e, i, s, f);
        int n = band[i + 1] - band[i];
        d->x_scale[i] = store(d->X + band[i], X - n, n, s);
    }
    band_finish(d->Ex, e);
}

/* Energy of P and its correlation with X. */
static void energy_corr(spectrum *d, const cpx *X, const cpx *P)
{
    float e[NB + 2] = {0}, ec[NB + 2] = {0};
    for (int i = 0; i <= NB; i++) {
        float s = 0, f = 0, sc = 0, fc = 0, j = 0;
        for (int k = band[i]; k < band[i + 1]; k++, j += 1) {
            cpx x, p;
            LD(x, X, 1); LD(p, P, 1);
            float t = p.r * p.r + p.i * p.i;
            float c = x.r * p.r + x.i * p.i;
            s += t;
            f += t * j;
            sc += c;
            fc += c * j;
        }
        band_add(e, i, s, f);
        band_add(ec, i, sc, fc);
        int n = band[i + 1] - band[i];
        d->p_scale[i] = store(d->P + band[i], P - n, n, s);
    }
    band_finish(d->Ep, e);
    band_finish(d->Exp, ec);
}

/* Rows of a DCT are even or odd, which halves the work and the table. */
static void dct(float *out, const float *in)
{
    float half[2][NB / 2];
    for (int j = 0; j < NB / 2; j++) {
        half[0][j] = in[j] + in[NB - 1 - j];
        half[1][j] = in[j] - in[NB - 1 - j];
    }
    for (int i = 0; i < NB; i++) {
        float s = 0;
        #pragma GCC unroll 16
        for (int j = 0; j < NB / 2; j++) s += half[i & 1][j] * dct_tab[i][j];
        out[i] = s;
    }
}

/* Accurate to float rounding for normal positive x. */
static float fast_log10(float x)
{
    union { float f; int32_t i; } u = {x};
    int e = (u.i - 0x3f3504f3) >> 23;   /* mantissa into [sqrt(.5), sqrt(2)) */
    u.i -= e * (1 << 23);
    float t = (u.f - 1) / (u.f + 1), t2 = t * t;
    float ln = 2 * t * (1 + t2 * (1.f / 3 + t2 * (1.f / 5 + t2 * (1.f / 7))));
    return e * .301029996f + ln * .434294482f;
}

/* ---------- pitch ---------- */

/* Lags 0 to 4 over a block of x, p1 to p4 are the samples before it. */
static void autocorr(float *ac, const float *x, float p1, float p2, float p3, float p4)
{
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    for (const float *e = x + AC_BLOCK; x < e; x += 4) {
        float n0 = x[0], n1 = x[1], n2 = x[2], n3 = x[3];
        a0 += n0 * n0; a1 += n0 * p1; a2 += n0 * p2; a3 += n0 * p3; a4 += n0 * p4;
        a0 += n1 * n1; a1 += n1 * n0; a2 += n1 * p1; a3 += n1 * p2; a4 += n1 * p3;
        a0 += n2 * n2; a1 += n2 * n1; a2 += n2 * n0; a3 += n2 * p1; a4 += n2 * p2;
        a0 += n3 * n3; a1 += n3 * n2; a2 += n3 * n1; a3 += n3 * n0; a4 += n3 * p1;
        p4 = n0; p3 = n1; p2 = n2; p1 = n3;
    }
    ac[0] = a0; ac[1] = a1; ac[2] = a2; ac[3] = a3; ac[4] = a4;
}

/* LPC-whiten the last PBUF decimated samples into st->w->pb as int16.
 * Returns the factor that takes rnn_dot16() results back to signal units. */
static float pitch_prepare(DenoiseState *st, int end)
{
    float ac[5], lpc[4] = {0};
    int start = (end - PBUF + DEC) % DEC;
    int seg = DEC - start < PBUF ? DEC - start : PBUF;
    /* Upstream's downsampler sees zero before its window. The LPC fit is
     * sensitive enough to notice, so match it. This entry is not used again. */
    st->dec[start] -= .25f * st->hist[(2 * start + HIST - 1) % HIST];
    int first = start / AC_BLOCK;
    autocorr(ac, st->dec + start, 0, 0, 0, 0);
    for (int i = 1; i < PBUF / AC_BLOCK; i++)
        for (int k = 0; k < 5; k++) ac[k] += st->ac[(first + i) % (DEC / AC_BLOCK)][k];
    ac[0] *= 1.0001f;
    for (int i = 1; i <= 4; i++) ac[i] -= ac[i] * (.008f * i) * (.008f * i);

    if (ac[0] != 0) {
        float err = ac[0];
        for (int i = 0; i < 4; i++) {
            float rr = ac[i + 1];
            for (int j = 0; j < i; j++) rr += lpc[j] * ac[i - j];
            float r = -rr / err;
            lpc[i] = r;
            for (int j = 0; j < (i + 1) >> 1; j++) {
                float t1 = lpc[j], t2 = lpc[i - 1 - j];
                lpc[j] = t1 + r * t2;
                lpc[i - 1 - j] = t2 + r * t1;
            }
            err -= r * r * err;
            if (err < .001f * ac[0]) break;
        }
    }
    lpc[0] *= .9f; lpc[1] *= .81f; lpc[2] *= .729f; lpc[3] *= .6561f;

    float peak = 0;
    float *y = &st->w->tmp[0].r;
    {
        float c0 = lpc[0] + .8f, c1 = lpc[1] + .8f * lpc[0];
        float c2 = lpc[2] + .8f * lpc[1], c3 = lpc[3] + .8f * lpc[2];
        float c4 = .8f * lpc[3];
        float p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
        const float *x = st->dec + start;
        for (int part = 0, n = seg; part < 2; part++, n = PBUF - seg, x = st->dec)
            for (const float *e = x + n; x < e; x += 2, y += 2) {
                float n0 = x[0], n1 = x[1];
                float s0 = n0 + c0 * p1, s1 = n1 + c0 * n0;
                s0 += c1 * p2; s1 += c1 * p1;
                s0 += c2 * p3; s1 += c2 * p2;
                s0 += c3 * p4; s1 += c3 * p3;
                s0 += c4 * p5; s1 += c4 * p4;
                p5 = p3; p4 = p2; p3 = p1; p2 = n0; p1 = n1;
                y[0] = s0; y[1] = s1;
                s0 = fabsf(s0); s1 = fabsf(s1);
                if (s0 > peak) peak = s0;
                if (s1 > peak) peak = s1;
            }
    }

    /* 480 * 16000^2 >> 6 just fits int32 */
    float scale = peak > 1e-9f ? 16000.f / peak : 1;
    y = &st->w->tmp[0].r;
    for (int i = 0; i < PBUF; i += 2) {
        int a = (int)(y[i] * scale), b = (int)(y[i + 1] * scale);
        st->w->pb[i] = a;
        st->w->pb[i + 1] = b;
        st->w->pb2[i >> 1] = a;
    }
    return 64.f / (scale * scale);
}

typedef struct { int idx; float num, den; } peak_t;

INLINE void best_two(peak_t b[2], int i, float xc, float den)
{
    if (!(xc > 0)) return;
    if (den < 1) den = 1;
    float num = xc * xc;
    if (num * b[1].den > b[1].num * den) {
        if (num * b[0].den > b[0].num * den) {
            b[1] = b[0];
            b[0] = (peak_t){i, num, den};
        } else {
            b[1] = (peak_t){i, num, den};
        }
    }
}

INLINE int interp_offset(float a, float b, float c)
{
    if (c - a > .7f * (b - a)) return 1;
    if (a - c > .7f * (b - c)) return -1;
    return 0;
}

/* Correlations already done by the fine search, by lag index (MAXP - T). */
typedef struct {
    const int16_t *x;
    float k, *xc;
    int c0, c1;           /* centres, everything within +-2 is valid */
} corr_cache;

static float corr_at(const corr_cache *c, int T)
{
    int i = MAXP - T;
    if (i < FINE_LAGS && (abs(i - c->c0) <= 2 || abs(i - c->c1) <= 2))
        return c->xc[i];
    return rnn_dot16(c->x, c->x - T, CORR / 24) * c->k;
}

INLINE float pitch_gain(float xy, float xx, float yy)
{
    return xy / sqrtf(1 + xx * yy);
}

static int find_pitch(DenoiseState *st, int dec_end)
{
    corr_cache c;
    c.k = pitch_prepare(st, dec_end);
    c.x = st->w->pb + MAXP;
    c.xc = st->w->xc;
    memset(c.xc, 0, sizeof(st->w->xc));

    /* yy[T] = energy of the window T samples back */
    const int16_t *x = c.x;
    float *yy = st->w->yy;
    int32_t e = rnn_dot16(x, x, CORR / 24);
    yy[0] = e * c.k;
    for (int i = 1; i <= MAXP; i++) {
        e += ((x[-i] * x[-i]) >> 6) - ((x[CORR - i] * x[CORR - i]) >> 6);
        yy[i] = (e > 0 ? e : 0) * c.k;
    }
    float xx = yy[0];

    /* Coarse search at 12 kHz */
    const int16_t *y2 = st->w->pb2;
    peak_t b[2] = {{0, -1, 0}, {1, -1, 0}};
    e = rnn_dot16(y2, y2, CORR / 48);
    for (int i = 0; i < COARSE_LAGS; i++) {
        int32_t s = rnn_dot16(y2 + MAXP / 2, y2 + i, CORR / 48);
        best_two(b, i, s, e);
        e += ((y2[i + CORR / 2] * y2[i + CORR / 2]) >> 6) - ((y2[i] * y2[i]) >> 6);
    }

    /* Fine search at 24 kHz around the two best, in ascending order */
    c.c0 = 2 * b[0].idx;
    c.c1 = 2 * b[1].idx;
    int lo = c.c0 < c.c1 ? c.c0 : c.c1, hi = c.c0 + c.c1 - lo;
    b[0] = (peak_t){0, -1, 0};
    b[1] = (peak_t){1, -1, 0};
    for (int i = lo > 2 ? lo - 2 : 0; i <= hi + 2 && i < FINE_LAGS; i++) {
        if (i == lo + 3 && i < hi - 2) i = hi - 2;
        c.xc[i] = rnn_dot16(x, st->w->pb + i, CORR / 24) * c.k;
        best_two(b, i, c.xc[i], yy[MAXP - i]);
    }
    int i0 = b[0].idx, off = 0;
    if (i0 > 0 && i0 < FINE_LAGS - 1)
        off = interp_offset(maxf(-1, c.xc[i0 - 1]), maxf(-1, c.xc[i0]),
                            maxf(-1, c.xc[i0 + 1]));

    /* Reject period multiples */
    static const int8_t second[16] = {0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2};
    int T0 = (2 * MAXP - (2 * i0 - off)) / 2;
    if (T0 >= MAXP) T0 = MAXP - 1;
    int T = T0, prev = st->last_period / 2;
    float best_xy = corr_at(&c, T0), best_yy = yy[T0];
    float g0 = pitch_gain(best_xy, xx, best_yy), g = g0;
    for (int k = 2; k <= 15; k++) {
        int T1 = (2 * T0 + k) / (2 * k), T1b;
        if (T1 < MINP) break;
        if (k == 2) T1b = T1 + T0 > MAXP ? T0 : T0 + T1;
        else T1b = (2 * second[k] * T0 + k) / (2 * k);
        float xy = .5f * (corr_at(&c, T1) + corr_at(&c, T1b));
        float y = .5f * (yy[T1] + yy[T1b]);
        float g1 = pitch_gain(xy, xx, y), cont = 0;
        int d = abs(T1 - prev);
        if (d <= 1) cont = st->last_gain;
        else if (d <= 2 && 5 * k * k < T0) cont = .5f * st->last_gain;
        /* Upstream's stricter branch for T1 < 2*MINP is unreachable there, so
         * it is left out to keep the behaviour the model was trained with. */
        float thresh = T1 < 3 * MINP ? maxf(.4f, .85f * g0 - cont)
                                     : maxf(.3f, .7f * g0 - cont);
        if (g1 > thresh) {
            best_xy = xy;
            best_yy = y;
            T = T1;
            g = g1;
        }
    }
    best_xy = maxf(0, best_xy);
    float pg = best_yy <= best_xy ? 1 : best_xy / (best_yy + 1);
    off = interp_offset(corr_at(&c, T - 1), corr_at(&c, T), corr_at(&c, T + 1));
    st->last_gain = minf(pg, g);
    T = 2 * T + off;
    return st->last_period = T < 2 * MINP ? 2 * MINP : T;
}

/* ---------- neural net ---------- */

/* tanh(v / TANH_STEPS), and safe for any v */
INLINE float tanh_lookup(float v)
{
    v = minf(maxf(v + TANH_MAX * TANH_STEPS, 0), 2 * TANH_MAX * TANH_STEPS - .01f);
    int i = (int)v;
    return tanh_tab[i] + (v - i) * (tanh_tab[i + 1] - tanh_tab[i]);
}
INLINE float tansig(float x) { return tanh_lookup(x * TANH_STEPS); }
INLINE float sigmoid(float x) { return .5f + .5f * tanh_lookup(x * (.5f * TANH_STEPS)); }

/* First layer. Its inputs can be any size, so they get 16 bits, in two halves. */
static void conv1(scratch *w, float *out, const float *x)
{
    enum { N = 3 * N_FEAT, N32 = (N + 31) / 32 };
    const weights_t *W = weights;
    int8_t *hi = w->cat[0], *lo = w->cat[1]; /* not in use yet */
    float peak = 1e-9f;
    for (int i = 0; i < N; i++) peak = maxf(peak, fabsf(x[i]));
    float k = 32600.f / peak, inv = peak * (1.f / 32600.f);
    for (int i = 0; i < N; i++) {
        int v = (int)(x[i] * k + 32768.5f) - 32768; /* 256 * hi + lo, both signed */
        hi[i] = (v + 128) >> 8;
        lo[i] = v;
    }
    memset(hi + N, 0, 32 * N32 - N);
    memset(lo + N, 0, 32 * N32 - N);
    rnn_matvec8(w->acc[0], W->conv1.w, hi, N_CONV, N32);
    rnn_matvec8(w->acc[1], W->conv1.w, lo, N_CONV, N32);
    for (int i = 0; i < N_CONV; i++)
        out[i] = tansig((256 * w->acc[0][i] + w->acc[1][i]) * inv * W->conv1.scale[i] +
                        W->conv1.bias[i]);
}

/* Layer outputs, all within +-1, to 8 bits for the next ones. Two 4-bit weights
 * share a byte, 16*a + b, which the kernel uses whole in place of 16*a. So take
 * that extra b*x[i] off beforehand. gen_weights.py allows for it in 8-bit ones. */
#define SCALE 119.f   /* leaves room for that */
static void pack(int8_t *out, const float *x, int n)
{
    for (int i = 0; i < n; i += 32)
        for (int j = i; j < i + 16; j++) {
            int a = (int)(x[j] * SCALE + 128.5f) - 128;
            out[j] = a;
            out[j + 16] = (int)(x[j + 16] * SCALE - a * (1.f / 16) + 128.5f) - 128;
        }
}

/* Runs 1 or 2 frames from st->feat[2]. Each matrix is used for both before
 * moving on, so that it is only read from PSRAM once. g[f][NB] is the voice
 * probability. */
static void run_net(DenoiseState *st, float (*g)[NB + 1], int frames)
{
    const weights_t *W = weights;
    scratch *w = st->w;
    const float inv4 = 1.f / (16 * SCALE);
    for (int f = 0; f < frames; f++) {
        conv1(w, w->x, st->feat[f]);
        pack(st->mid[2 + f], w->x, N_CONV);
    }
    for (int f = 0; f < frames; f++) {
        memcpy(w->in, st->mid[f], 3 * N_CONV);
        rnn_matvec4(w->rec, W->conv2.w, w->in, N_GRU, 3 * N_CONV / 32);
        for (int i = 0; i < N_GRU; i++)
            w->x[i] = tansig(w->rec[i] * inv4 * W->conv2.scale[i] + W->conv2.bias[i]);
        pack(w->cat[f], w->x, N_GRU);
    }
    memmove(st->feat, st->feat[frames], sizeof(st->feat) / 2);
    memmove(st->mid, st->mid[frames], sizeof(st->mid) / 2);

    for (int l = 0; l < 3; l++) {
        float *s = st->gru[l];
        const int8_t *last = memcpy(w->in, st->gru8[l], N_GRU);
        for (int f = 0; f < frames; f++)
            rnn_matvec4(w->acc[f], W->gru[l].w_in, w->cat[f] + l * N_GRU, 3 * N_GRU, N_GRU / 32);
        for (int f = 0; f < frames; f++) {
            const int32_t *in = w->acc[f], *rec = w->rec;
            const float *k = W->gru[l].k;
            rnn_matvec4(w->rec, W->gru[l].w_rec, last, 3 * N_GRU, N_GRU / 32);
            for (int i = 0; i < N_GRU; i++, in += 3, rec += 3, k += 10) {
                float z = sigmoid((in[0] * k[0] + rec[0] * k[1]) * inv4 + k[2]);
                float r = sigmoid((in[1] * k[3] + rec[1] * k[4]) * inv4 + k[5]);
                float h = tansig(in[2] * k[6] * inv4 + k[7] + r * (rec[2] * k[8] * inv4 + k[9]));
                s[i] = h + z * (s[i] - h);
            }
            last = w->cat[f] + (l + 1) * N_GRU;
            pack((int8_t *)last, s, N_GRU);
        }
        memcpy(st->gru8[l], last, N_GRU);
    }
    for (int f = 0; f < frames; f++) {
        rnn_matvec8(w->rec, W->out.w, w->cat[f], NB + 1, N_CAT / 32);
        for (int i = 0; i <= NB; i++)
            g[f][i] = sigmoid(w->rec[i] * (1.f / SCALE) * W->out.scale[i] + W->out.bias[i]);
    }
}

/* ---------- features and gains ---------- */

/* Returns 0 on digital silence, which the net should not see. */
static int features(float *f, const float *Ex, const float *Exp, int pitch)
{
    float Ly[NB], E = 0, log_max = -2, follow = -2;
    for (int i = 0; i < NB; i++) {
        float l = maxf(log_max - 7, maxf(follow - 1.5f, fast_log10(1e-2f + Ex[i])));
        log_max = maxf(log_max, l);
        follow = maxf(follow - 1.5f, l);
        Ly[i] = l;
        E += Ex[i];
    }
    if (E < .04f) return 0;
    dct(f, Ly);
    f[0] -= 12;
    f[1] -= 4;
    dct(f + NB, Exp);
    f[2 * NB] = .01f * (pitch - 300);
    return 1;
}

/* Pitch comb filter, energy normalisation and band gains, from d to X. next_Ex is
 * the energy of the frame after it. */
static void apply_gains(DenoiseState *st, cpx *X, const spectrum *d,
                        const float *next_Ex, float *g)
{
    /* Gains go from one band centre to the next, flat before the first and
     * after the last. [i] and [i + 1] are the ends of band i. */
    float r[NB + 2], gain[NB + 2], e[NB + 2] = {0}, newE[NB];
    const int16_t (*in)[2] = d->X, (*P)[2] = d->P;
    cpx *out = X;
    for (int i = 0; i < NB; i++) {
        float q = 1, c = d->Exp[i];
        if (!(c > g[i])) {
            float e2 = c * c, g2 = g[i] * g[i];
            q = minf(1, maxf(0, e2 * (1 - g2) / (.001f + g2 * (1 - e2))));
        }
        r[i + 1] = sqrtf(q * d->Ex[i] / (1e-8f + d->Ep[i]));
    }
    r[0] = r[1];
    r[NB + 1] = r[NB];
    for (int i = 0; i <= NB; i++) {
        float s = 0, f = 0, j = 0, xs = d->x_scale[i], ps = d->p_scale[i];
        float a = r[i] * ps, da = (r[i + 1] - r[i]) * band_inv[i] * ps;
        for (int k = band[i]; k < band[i + 1]; k++, j += 1, in++, P++) {
            cpx x = {(*in)[0] * xs + a * (*P)[0], (*in)[1] * xs + a * (*P)[1]};
            ST(x, out, 1);
            a += da;
            float t = x.r * x.r + x.i * x.i;
            s += t;
            f += t * j;
        }
        band_add(e, i, s, f);
    }
    FENCE();
    band_finish(newE, e);
    out = X;
    for (int i = 0; i < NB; i++) {
        r[i + 1] = sqrtf(d->Ex[i] / (1e-8f + newE[i]));
        gain[i + 1] = maxf(g[i], .6f * st->lastg[i]);
        /* Less carries over when the level rises, so sudden noise stays out. */
        st->lastg[i] = minf(1, gain[i + 1] * (d->Ex[i] + 1e-3f) / (next_Ex[i] + 1e-3f));
    }
    r[0] = r[1];
    r[NB + 1] = r[NB];
    gain[0] = gain[1];
    gain[NB + 1] = gain[NB];
    for (int i = 0; i <= NB; i++) {
        float a = r[i], da = (r[i + 1] - a) * band_inv[i];
        float b = gain[i], db = (gain[i + 1] - b) * band_inv[i];
        for (int k = band[i]; k < band[i + 1]; k++) {
            cpx x;
            float t = a * b;
            LD(x, out, 0);
            x.r *= t;
            x.i *= t;
            ST(x, out, 1);
            a += da;
            b += db;
        }
    }
    FENCE();
}

/* ---------- API ---------- */

static void init_tables(void)
{
    if (tables_ready) return;
    for (int i = 0; i < FRAME; i++) {
        double s = sin(.5 * M_PI * (i + .5) / FRAME);
        window[i] = sin(.5 * M_PI * s * s) / sqrt(SPEC_POWER);
    }
    for (int i = 0; i < NB; i++)
        for (int j = 0; j < NB / 2; j++) /* 22 is upstream's, from when NB was */
            dct_tab[i][j] = cos((j + .5) * i * M_PI / NB) * sqrt((i ? 2. : 1.) / 22);
    for (int i = 0; i <= NB; i++) band_inv[i] = 1.f / (band[i + 1] - band[i]);
    for (int i = 0; i <= 2 * TANH_MAX * TANH_STEPS; i++)
        tanh_tab[i] = tanh((double)i / TANH_STEPS - TANH_MAX);
#define TWIDDLE(num, den) \
    (cpx){cos(2 * M_PI * (num) / (den)), -sin(2 * M_PI * (num) / (den))}
    for (int p = 0; p < 120; p++)
        for (int j = 0; j < 3; j++) tw1[p][j] = TWIDDLE(p * (j + 1), 480);
    for (int p = 0; p < 30; p++)
        for (int j = 0; j < 3; j++) tw2[p][j] = TWIDDLE(p * (j + 1), 120);
    for (int p = 0; p < 6; p++)
        for (int j = 0; j < 4; j++) tw3[p][j] = TWIDDLE(p * (j + 1), 30);
    for (int k = 0; k <= FRAME / 2; k++) tw_real[k] = TWIDDLE(k, WIN);
    tables_ready = 1;
}

int rnnoise_get_frame_size(void) { return 2 * FRAME; }

/* Aligned for SIMD. External falls back to internal RAM if must is set. */
static void *alloc(size_t size, int external, int must)
{
    size = (size + 15) & ~(size_t)15;
#ifdef ESP_PLATFORM
    void *p = NULL;
    if (external) p = heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p && must) p = heap_caps_aligned_alloc(16, size, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    return p;
#else
    return external && !must ? NULL : aligned_alloc(16, size);
#endif
}

DenoiseState *rnnoise_create(RNNModel *model)
{
    if (model) return NULL;
    DenoiseState *st = alloc(sizeof(*st), 1, 1);
    if (!st) return NULL;
    memset(st, 0, sizeof(*st));
    st->w = alloc(sizeof(scratch), 0, 1);
    if (!st->w) {
        free(st);
        return NULL;
    }
    init_tables();
    if (!users++) {
        weights_t *copy = alloc(sizeof(*copy), 1, 0);
        if (copy) weights = memcpy(copy, &flash_weights, sizeof(*copy));
    }
    return st;
}

void rnnoise_destroy(DenoiseState *st)
{
    if (!st) return;
    free(st->w);
    free(st);
    if (!--users && weights != &flash_weights) {
        free((void *)weights);
        weights = &flash_weights;
    }
}

/* Takes in 480 samples. Returns 0 on digital silence, without features. */
static int analyse(DenoiseState *st, const int16_t *in, spectrum *s, float *feat)
{
    int pos = st->frame * FRAME;
    float *h = st->hist + pos, *d = st->dec + pos / 2;
    st->frame = (st->frame + 1) & 3;

    /* High-pass. Same filter as upstream (b = 1,-2,1  a = 1,-1.99599,.996),
     * rearranged so float does not cancel and doubles are not needed. */
    float m0 = st->hp[0], m1 = st->hp[1];
    for (int i = 0; i < FRAME; i++) {
        float x = in[i];
        h[i] = x + m0;
        float t = m1 - .00401f * x + 1.99599f * m0;
        m1 = .004f * x - .996f * m0;
        m0 = t;
    }
    if (!pos) st->hist[HIST] = h[0];
    st->hp[0] = m0;
    st->hp[1] = m1;

    float prev = st->last_x;
    for (int i = 0; i < FRAME; i += 2) {
        float next = h[i + 1];
        *d++ = .25f * (prev + next) + .5f * h[i];
        prev = next;
    }
    st->last_x = prev;
    /* Most blocks stay in the pitch window for another frame or two. */
    for (int i = pos / 2; i < (pos + FRAME) / 2; i += AC_BLOCK) {
        const float *x = st->dec + i, *p = i ? x : st->dec + DEC;
        autocorr(st->ac[i / AC_BLOCK], x, p[-1], p[-2], p[-3], p[-4]);
    }

    cpx *X = st->w->X, *P = st->w->P;
    int end = pos + FRAME;
    forward(st, X, (end + HIST - WIN) % HIST);
    int pitch = find_pitch(st, end / 2);
    forward(st, P, (end + 2 * HIST - WIN - pitch) % HIST);
    energy(s, X);
    energy_corr(s, X, P);
    for (int i = 0; i < NB; i++) s->Exp[i] /= sqrtf(.001f + s->Ex[i] * s->Ep[i]);
    return features(feat, s->Ex, s->Exp, pitch);
}

float rnnoise_process_frame(DenoiseState *st, int16_t *out, const int16_t *in)
{
    spectrum *s[3];
    int heard[2], n = 0;
    float g[2][NB + 1], vad = 0;
    for (int i = 0; i < 3; i++) s[i] = &st->spec[(st->cur + i) % 3];
    st->cur = (st->cur + 2) % 3;

    for (int f = 0; f < 2; f++)
        n += heard[f] = analyse(st, in + f * FRAME, s[f + 1], st->feat[2 + n]);
    if (n) run_net(st, g, n);
    n = 0;
    for (int f = 0; f < 2; f++) {
        cpx *X = st->w->X;
        if (heard[f]) {
            vad = maxf(vad, g[n][NB]);
            apply_gains(st, X, s[f], s[f + 1]->Ex, g[n++]);
        } else {
            for (int i = 0; i <= NB; i++)
                for (int k = band[i]; k < band[i + 1]; k++) {
                    X[k].r = s[f]->X[k][0] * s[f]->x_scale[i];
                    X[k].i = s[f]->X[k][1] * s[f]->x_scale[i];
                }
        }
        synthesis(st, out + f * FRAME, X);
    }
    return vad;
}
