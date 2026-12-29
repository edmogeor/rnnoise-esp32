/* Host check: this port against upstream rnnoise v0.2 running our model. See test/run.sh.
 * usage: compare in.raw [ours.raw upstream.raw]   (48 kHz mono s16le) */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "rnnoise.h"

/* upstream, symbols prefixed by run.sh */
DenoiseState *ref_rnnoise_create(RNNModel *);
void ref_rnnoise_destroy(DenoiseState *);
float ref_rnnoise_process_frame(DenoiseState *, float *, const float *);

#define N 960 /* we take two of upstream's frames at a time */

int main(int argc, char **argv)
{
    FILE *in = argc > 1 ? fopen(argv[1], "rb") : NULL;
    if (!in) return 2;
    FILE *fo = argc > 3 ? fopen(argv[2], "wb") : NULL;
    FILE *fr = argc > 3 ? fopen(argv[3], "wb") : NULL;
    DenoiseState *a = rnnoise_create(NULL), *b = ref_rnnoise_create(NULL);
    short pcm[N];
    float x[N], ya[N], yb[N];
    double sig = 0, err = 0, inp = 0, vad_max = 0, vad_sum = 0;
    int n = 0, bad = 0;
    while (fread(pcm, 2, N, in) == N) {
        for (int i = 0; i < N; i++) { x[i] = pcm[i]; inp += x[i] * x[i]; }
        float vb = ref_rnnoise_process_frame(b, yb, x);
        vb = fmaxf(vb, ref_rnnoise_process_frame(b, yb + N / 2, x + N / 2));
        for (int i = 0; i < N; i++) ya[i] = x[i];
        float va = rnnoise_process_frame(a, ya, ya); /* in place on purpose */
        double s = 0, e = 0;
        for (int i = 0; i < N; i++) {
            if (!isfinite(ya[i])) { printf("non-finite output, frame %d\n", n); return 1; }
            s += yb[i] * yb[i];
            e += (ya[i] - yb[i]) * (ya[i] - yb[i]);
        }
        sig += s; err += e;
        if (e > s * 1e-3 + N) bad++;
        double dv = fabs(va - vb);
        vad_sum += dv;
        if (dv > vad_max) vad_max = dv;
        if (fo) {
            short o[N];
            for (int i = 0; i < N; i++) o[i] = lrintf(fmaxf(-32768, fminf(32767, ya[i])));
            fwrite(o, 2, N, fo);
            for (int i = 0; i < N; i++) o[i] = lrintf(fmaxf(-32768, fminf(32767, yb[i])));
            fwrite(o, 2, N, fr);
        }
        n++;
    }
    double snr = 10 * log10((sig + 1e-9) / (err + 1e-9));
    printf("%d frames, %.1f dB match to upstream, %d frames off by >-30 dB, "
           "vad diff mean %.4f max %.4f, level in/out %.1f dB\n",
           n, snr, bad, vad_sum / n, vad_max, 10 * log10((inp + 1) / (sig + 1)));
    rnnoise_destroy(a);
    ref_rnnoise_destroy(b);
    return snr < 30 && err / n > 1; /* ratio is meaningless on silence */
}
