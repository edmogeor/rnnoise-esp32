/* RNNoise for ESP32-S3, derived from xiph/rnnoise v0.1.1.
 *
 * Copyright (c) 2017 Mozilla, 2007-2017 Jean-Marc Valin,
 * 2005-2017 Xiph.Org Foundation, 2003-2004 Mark Borgerding,
 * 2018 Gregor Richards. BSD 3-clause, see LICENSE.
 */

/* Set here so that ESP-IDF and Arduino builds come out the same. */
#ifdef __XTENSA__
#pragma GCC optimize("O2", "no-math-errno", "no-trapping-math")
#endif

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rnnoise.h"
#include "tansig_table.h"
#include "weights.h"

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "sdkconfig.h"
#endif

#define FRAME 480
#define WIN (2 * FRAME)
#define NB 22             /* bands */
#define TOP_BIN 400       /* 20 kHz, bins from here up are always muted */
#define N_DELTA 6
#define N_FEAT 42
#define CEPS_MEM 8
#define HIST (4 * FRAME)  /* ring of whole frames, needs >= WIN + 768 */
#define DEC (HIST / 2)    /* same ring at 24 kHz */
#define MAXP 384          /* max pitch period at 24 kHz */
#define MINP 30
#define CORR 480          /* correlation length at 24 kHz */
#define PBUF (MAXP + CORR)
#define COARSE_LAGS 147
#define FINE_LAGS 294
#define PAD 32            /* SIMD kernels read a little past the end */
#define NN_MAX 224        /* widest padded weight row */

/* Spectra carry this extra power, it lets one window table hold the FFT
 * scaling for both directions: 2 * WIN * WIN_SCALE^2 == 1. */
#define SPEC_POWER (2 * WIN)

/* The paired load ignores the low address bits, so 8-byte alignment is vital. */
typedef struct { float r, i; } __attribute__((aligned(8))) cpx;

/* Per-frame working memory, always internal RAM. Members of a union are never
 * needed at the same time. */
typedef struct {
    cpx X[FRAME + 1] __attribute__((aligned(16)));
    union {
        cpx P[FRAME + 1];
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
        struct {                /* neural net */
            int8_t hi[NN_MAX + PAD] __attribute__((aligned(16)));
            int8_t lo[NN_MAX + PAD] __attribute__((aligned(16)));
            int32_t acc[2 * 96];
            float z[96], x[NN_MAX];
        };
    } __attribute__((aligned(16)));
} scratch;

/* Kept between frames, in PSRAM if there is any. */
struct DenoiseState {
    scratch *w;
    float hist[HIST + 2]; /* high-passed input at 48 kHz, [HIST] mirrors [0] */
    float dec[DEC];       /* and at 24 kHz */
    float synth[FRAME];
    float ceps[CEPS_MEM][NB];
    float ceps_dist[CEPS_MEM][CEPS_MEM];
    float vad_s[24], noise_s[48], denoise_s[96];
    float lastg[NB];
    float hp[2], last_x, last_gain;
    int last_period, frame, memid;
};

/* A PSRAM copy shared by all states, or the original in flash. */
static const weights_t *weights = &flash_weights;
static int users;

static const uint16_t band[NB] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 136, 160,
    192, 240, 312, 400
};

/* Built once by init_tables(). */
static float window[FRAME], dct_tab[NB][NB], band_inv[NB];
static cpx tw1[120][3], tw2[30][3], tw3[6][4], tw_real[FRAME / 2 + 1];
static int tables_ready;

/* ---------- SIMD kernels, see kernels_s3.S for the contracts ---------- */

int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24);
void rnn_matvec(int32_t *out, const int8_t *w, const int8_t *hi,
                const int8_t *lo, int rows, int n32);

#ifndef CONFIG_IDF_TARGET_ESP32S3
int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24)
{
    int64_t s = 0;
    for (int i = 0; i < 24 * n24; i++) s += x[i] * y[i];
    return s >> 6;
}

void rnn_matvec(int32_t *out, const int8_t *w, const int8_t *hi,
                const int8_t *lo, int rows, int n32)
{
    for (; rows--; w += 32 * n32) {
        int32_t s = 0;
        for (int i = 0; i < 32 * n32; i++) s += w[i] * (256 * hi[i] + lo[i]);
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

/* Windowed real FFT of WIN samples from the ring, starting at ring index s. */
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
    Z[FRAME] = (cpx){2 * (z0.r - z0.i), 0};
    cpx *lo = Z + 1, *hi = Z + FRAME - 1;
    const cpx *tw = tw_real + 1;
    FENCE();
    for (int k = 0; k < FRAME / 2; k++) {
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

/* Inverse real FFT, window and overlap-add. Destroys X. Swapping re/im on
 * both sides turns the forward FFT into an inverse one. */
static void synthesis(DenoiseState *st, float *out, cpx *X)
{
    float x0 = X[0].r, xn = X[FRAME].r;
    X[0] = (cpx){x0 - xn, x0 + xn};
    cpx *lo = X + 1, *hi = X + FRAME - 1;
    const cpx *tw = tw_real + 1;
    FENCE();
    for (int k = 0; k < FRAME / 2; k++) {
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
        out[i] = x->i * window[i] + st->synth[i];
        out[i + 1] = x->r * window[i + 1] + st->synth[i + 1];
    }
    for (int i = 0; i < FRAME; i += 2, x++) {
        st->synth[i] = x->i * window[FRAME - 1 - i];
        st->synth[i + 1] = x->r * window[FRAME - 2 - i];
    }
}

/* ---------- band helpers ---------- */

/* Triangular bands: s = plain sum over band i, f = sum weighted by bin index */
INLINE void band_add(float *e, int i, float s, float f)
{
    f *= band_inv[i];
    e[i] += s - f;
    e[i + 1] = f;
}

INLINE void band_finish(float *e)
{
    e[0] *= 2;
    e[NB - 1] *= 2;
    for (int i = 0; i < NB; i++) e[i] *= 1.f / SPEC_POWER;
}

static void energy(float *E, const cpx *X)
{
    E[0] = 0;
    for (int i = 0; i < NB - 1; i++) {
        float s = 0, f = 0, j = 0;
        for (int k = band[i]; k < band[i + 1]; k++, j += 1) {
            float t = X[k].r * X[k].r + X[k].i * X[k].i;
            s += t;
            f += t * j;
        }
        band_add(E, i, s, f);
    }
    band_finish(E);
}

/* Energy of P and its correlation with X. */
static void energy_corr(float *Ep, float *Exp, const cpx *X, const cpx *P)
{
    Ep[0] = Exp[0] = 0;
    for (int i = 0; i < NB - 1; i++) {
        float s = 0, f = 0, sc = 0, fc = 0, j = 0;
        for (int k = band[i]; k < band[i + 1]; k++, j += 1) {
            cpx p = P[k];
            float t = p.r * p.r + p.i * p.i;
            float c = X[k].r * p.r + X[k].i * p.i;
            s += t;
            f += t * j;
            sc += c;
            fc += c * j;
        }
        band_add(Ep, i, s, f);
        band_add(Exp, i, sc, fc);
    }
    band_finish(Ep);
    band_finish(Exp);
}

static void dct(float *out, const float *in, int n)
{
    for (int i = 0; i < n; i++) {
        float s = 0;
        for (int j = 0; j < NB; j++) s += in[j] * dct_tab[i][j];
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
    /* Segment lengths are always multiples of 48, so unrolling by 4 is safe. */
    {
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        float p1 = 0, p2 = 0, p3 = 0, p4 = 0;
        const float *x = st->dec + start;
        for (int part = 0, n = seg; part < 2; part++, n = PBUF - seg, x = st->dec)
            for (const float *e = x + n; x < e; x += 4) {
                float n0 = x[0], n1 = x[1], n2 = x[2], n3 = x[3];
                a0 += n0 * n0; a1 += n0 * p1; a2 += n0 * p2; a3 += n0 * p3; a4 += n0 * p4;
                a0 += n1 * n1; a1 += n1 * n0; a2 += n1 * p1; a3 += n1 * p2; a4 += n1 * p3;
                a0 += n2 * n2; a1 += n2 * n1; a2 += n2 * n0; a3 += n2 * p1; a4 += n2 * p2;
                a0 += n3 * n3; a1 += n3 * n2; a2 += n3 * n1; a3 += n3 * n0; a4 += n3 * p1;
                p4 = n0; p3 = n1; p2 = n2; p1 = n3;
            }
        ac[0] = a0 * 1.0001f;
        ac[1] = a1; ac[2] = a2; ac[3] = a3; ac[4] = a4;
    }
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

INLINE float tansig(float x)
{
    float a = fabsf(x);
    if (!(a < 8)) return x < 0 ? -1 : 1;
    int i = (int)(.5f + 25 * a);
    a -= .04f * i;
    float y = tansig_table[i];
    y += a * (1 - y * y) * (1 - y * a);
    return x < 0 ? -y : y;
}

INLINE float sigmoid(float x) { return .5f + .5f * tansig(.5f * x); }

/* x*scale as int16, split so that x = 256*hi + lo with both signed */
static void split16(DenoiseState *st, const float *x, int from, int to, float scale)
{
    for (int i = from; i < to; i++) {
        int v = (int)(x[i] * scale + 32768.5f) - 32768;
        st->w->hi[i] = (v + 128) >> 8;
        st->w->lo[i] = v;
    }
}

/* Returns the factor from matvec output back to weight units */
static float quantize(DenoiseState *st, const float *x, int n, int n32, float *scale)
{
    float peak = 1e-9f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > peak) peak = a;
    }
    *scale = 32600.f / peak;
    split16(st, x, 0, n, *scale);
    memset(st->w->hi + n, 0, 32 * n32 - n);
    memset(st->w->lo + n, 0, 32 * n32 - n);
    return peak * (1.f / 32600.f);
}

INLINE void dense(DenoiseState *st, float *out, const float *x, int n_in, int n_out,
                  const int8_t *w, const int8_t *b, float (*act)(float))
{
    int32_t *acc = st->w->acc;
    float scale;
    int n32 = (n_in + 31) / 32;
    float inv = quantize(st, x, n_in, n32, &scale);
    rnn_matvec(acc, w, st->w->hi, st->w->lo, n_out, n32);
    for (int i = 0; i < n_out; i++) out[i] = act((acc[i] * inv + b[i]) * (1.f / 256));
}

/* x holds n_in inputs and has room for n state values after them */
static void gru(DenoiseState *st, float *s, float *x, int n_in, int n,
                const int8_t *w, const int8_t *b)
{
    int32_t *acc = st->w->acc;
    float scale;
    int n32 = (n_in + n + 31) / 32;
    memcpy(x + n_in, s, n * sizeof(float));
    float inv = quantize(st, x, n_in + n, n32, &scale);
    rnn_matvec(acc, w, st->w->hi, st->w->lo, 2 * n, n32);
    float *z = st->w->z;
    for (int i = 0; i < n; i++) {
        z[i] = sigmoid((acc[i] * inv + b[i]) * (1.f / 256));
        x[n_in + i] *= sigmoid((acc[n + i] * inv + b[n + i]) * (1.f / 256));
    }
    /* Reset gates only shrink the state, so the same scale still fits. */
    split16(st, x, n_in, n_in + n, scale);
    rnn_matvec(acc, w + 2 * n * 32 * n32, st->w->hi, st->w->lo, n, n32);
    for (int i = 0; i < n; i++) {
        float h = (acc[i] * inv + b[2 * n + i]) * (1.f / 256);
        if (h < 0) h = 0;
        s[i] = h + z[i] * (s[i] - h);
    }
}

static float run_net(DenoiseState *st, float *gains, const float *feat)
{
    const weights_t *W = weights;
    float *x = st->w->x, d[24], vad;
    dense(st, d, feat, N_FEAT, 24, W->input_dense_w, W->input_dense_b, tansig);

    memcpy(x, d, sizeof(d));
    gru(st, st->vad_s, x, 24, 24, W->vad_gru_w, W->vad_gru_b);
    dense(st, &vad, st->vad_s, 24, 1, W->vad_output_w, W->vad_output_b, sigmoid);

    memcpy(x, d, sizeof(d));
    memcpy(x + 24, st->vad_s, sizeof(st->vad_s));
    memcpy(x + 48, feat, N_FEAT * sizeof(float));
    gru(st, st->noise_s, x, 90, 48, W->noise_gru_w, W->noise_gru_b);

    memcpy(x, st->vad_s, sizeof(st->vad_s));
    memcpy(x + 24, st->noise_s, sizeof(st->noise_s));
    memcpy(x + 72, feat, N_FEAT * sizeof(float));
    gru(st, st->denoise_s, x, 114, 96, W->denoise_gru_w, W->denoise_gru_b);
    dense(st, gains, st->denoise_s, 96, NB, W->denoise_output_w, W->denoise_output_b, sigmoid);
    return vad;
}

/* ---------- features and gains ---------- */

/* Returns 0 on digital silence, leaving the feature state untouched. */
static int features(DenoiseState *st, float *f, const float *Ex, const float *Exp, int pitch)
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

    int m = st->memid;
    float *c0 = st->ceps[m];
    const float *c1 = st->ceps[(m - 1) & (CEPS_MEM - 1)];
    const float *c2 = st->ceps[(m - 2) & (CEPS_MEM - 1)];
    st->memid = (m + 1) & (CEPS_MEM - 1);
    dct(c0, Ly, NB);
    c0[0] -= 12;
    c0[1] -= 4;
    memcpy(f, c0, NB * sizeof(float));
    for (int i = 0; i < N_DELTA; i++) {
        f[i] = c0[i] + c1[i] + c2[i];
        f[NB + i] = c0[i] - c2[i];
        f[NB + N_DELTA + i] = c0[i] - 2 * c1[i] + c2[i];
    }
    f += NB + 2 * N_DELTA;
    dct(f, Exp, N_DELTA);
    f[0] -= 1.3f;
    f[1] -= .9f;
    f[N_DELTA] = .01f * (pitch - 300);

    /* Spectral variability: only distances to the newest frame changed. */
    float var = 0;
    for (int i = 0; i < CEPS_MEM; i++) {
        if (i == m) continue;
        float d = 0;
        for (int k = 0; k < NB; k++) {
            float t = st->ceps[i][k] - c0[k];
            d += t * t;
        }
        st->ceps_dist[i][m] = st->ceps_dist[m][i] = d;
    }
    for (int i = 0; i < CEPS_MEM; i++) {
        float mind = 1e15f;
        for (int j = 0; j < CEPS_MEM; j++)
            if (j != i && st->ceps_dist[i][j] < mind) mind = st->ceps_dist[i][j];
        var += mind;
    }
    f[N_DELTA + 1] = var * (1.f / CEPS_MEM) - 2.1f;
    return 1;
}

/* Pitch comb filter, energy normalisation and band gains. */
static void apply_gains(DenoiseState *st, cpx *X, const cpx *P, const float *Ex,
                        const float *Ep, const float *Exp, float *g)
{
    float r[NB], newE[NB];
    for (int i = 0; i < NB; i++) {
        float q = 1;
        if (!(Exp[i] > g[i])) {
            float e2 = Exp[i] * Exp[i], g2 = g[i] * g[i];
            q = minf(1, maxf(0, e2 * (1 - g2) / (.001f + g2 * (1 - e2))));
        }
        r[i] = sqrtf(q * Ex[i] / (1e-8f + Ep[i]));
    }
    newE[0] = 0;
    for (int i = 0; i < NB - 1; i++) {
        float s = 0, f = 0, j = 0, a = r[i], da = (r[i + 1] - a) * band_inv[i];
        for (int k = band[i]; k < band[i + 1]; k++, j += 1) {
            float xr = X[k].r + a * P[k].r, xi = X[k].i + a * P[k].i;
            X[k].r = xr;
            X[k].i = xi;
            a += da;
            float t = xr * xr + xi * xi;
            s += t;
            f += t * j;
        }
        band_add(newE, i, s, f);
    }
    band_finish(newE);
    for (int i = 0; i < NB; i++) {
        r[i] = sqrtf(Ex[i] / (1e-8f + newE[i]));
        st->lastg[i] = g[i] = maxf(g[i], .6f * st->lastg[i]);
    }
    for (int i = 0; i < NB - 1; i++) {
        float a = r[i], da = (r[i + 1] - a) * band_inv[i];
        float b = g[i], db = (g[i + 1] - b) * band_inv[i];
        for (int k = band[i]; k < band[i + 1]; k++) {
            float t = a * b;
            X[k].r *= t;
            X[k].i *= t;
            a += da;
            b += db;
        }
    }
    memset(X + TOP_BIN, 0, (FRAME + 1 - TOP_BIN) * sizeof(cpx));
}

/* ---------- API ---------- */

static void init_tables(void)
{
    if (tables_ready) return;
    for (int i = 0; i < FRAME; i++) {
        double s = sin(.5 * M_PI * (i + .5) / FRAME);
        window[i] = sin(.5 * M_PI * s * s) / sqrt(SPEC_POWER);
    }
    for (int i = 0; i < NB; i++) {
        for (int j = 0; j < NB; j++)
            dct_tab[i][j] = cos((j + .5) * i * M_PI / NB) * sqrt((i ? 2. : 1.) / NB);
        band_inv[i] = i < NB - 1 ? 1.f / (band[i + 1] - band[i]) : 0;
    }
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

int rnnoise_get_frame_size(void) { return FRAME; }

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

float rnnoise_process_frame(DenoiseState *st, float *out, const float *in)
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

    cpx *X = st->w->X, *P = st->w->P;
    float Ex[NB], Ep[NB], Exp[NB], f[N_FEAT], g[NB], vad = 0;
    int end = pos + FRAME;
    forward(st, X, (end + HIST - WIN) % HIST);
    int pitch = find_pitch(st, end / 2);
    forward(st, P, (end + 2 * HIST - WIN - pitch) % HIST);
    energy(Ex, X);
    energy_corr(Ep, Exp, X, P);
    for (int i = 0; i < NB; i++) Exp[i] /= sqrtf(.001f + Ex[i] * Ep[i]);

    if (features(st, f, Ex, Exp, pitch)) {
        vad = run_net(st, g, f);
        apply_gains(st, X, P, Ex, Ep, Exp, g);
    }
    synthesis(st, out, X);
    return vad;
}
