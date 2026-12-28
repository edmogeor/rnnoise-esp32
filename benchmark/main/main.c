/* Checks the SIMD kernels against plain C, then times rnnoise_process_frame. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "rnnoise.h"

int32_t rnn_dot16(const int16_t *x, const int16_t *y, int n24);
void rnn_matvec(int32_t *out, const int8_t *w, const int8_t *hi,
                const int8_t *lo, int rows, int n32);

static int16_t a[600] __attribute__((aligned(16))), b[600] __attribute__((aligned(16)));

static void check_kernels(void)
{
    for (int round = 0; round < 40; round++) {
        /* round 0 and 1 are the extremes, the rest random */
        for (int i = 0; i < 600; i++) {
            a[i] = round < 2 ? 16000 : (int)(rand() % 32001) - 16000;
            b[i] = round == 0 ? 16000 : round == 1 ? -16000 : (int)(rand() % 32001) - 16000;
        }
        for (int n = 10; n <= 20; n += 10) {
            int off = round % 9;
            int64_t s = 0;
            for (int i = 0; i < 24 * n; i++) s += a[i] * b[i + off];
            int32_t got = rnn_dot16(a, b + off, n);
            if (got != (int32_t)(s >> 6)) {
                printf("FAIL dot16 n=%d off=%d: %ld != %ld\n", n, off, (long)got, (long)(s >> 6));
                abort();
            }
        }
        /* same bytes, reused as weights and activations */
        const int8_t *w = (int8_t *)b, *hi = (int8_t *)a, *lo = (int8_t *)a + 256;
        int n32 = 1 + round % 7, rows = 5;
        int32_t out[5];
        rnn_matvec(out, w, hi, lo, rows, n32);
        for (int r = 0; r < rows; r++) {
            int32_t s = 0;
            for (int i = 0; i < 32 * n32; i++) s += w[32 * n32 * r + i] * (256 * hi[i] + lo[i]);
            if (s != out[r]) {
                printf("FAIL matvec n32=%d row=%d: %ld != %ld\n", n32, r, (long)out[r], (long)s);
                abort();
            }
        }
    }
    printf("SIMD kernels match C\n");
}

void app_main(void)
{
    check_kernels();

    size_t in = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t ext = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    DenoiseState *st = rnnoise_create(NULL), *st2 = rnnoise_create(NULL);
    rnnoise_destroy(st);
    rnnoise_destroy(st2);
    if (heap_caps_get_free_size(MALLOC_CAP_INTERNAL) != in ||
        heap_caps_get_free_size(MALLOC_CAP_SPIRAM) != ext) { printf("FAIL leak\n"); abort(); }
    st = rnnoise_create(NULL);
    if (!st) { printf("FAIL create\n"); abort(); }
    printf("heap used: %u bytes internal, %u PSRAM\n",
           (unsigned)(in - heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
           (unsigned)(ext - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));

    static float x[480];
    uint32_t total = 0, worst = 0;
    const int frames = 300;
    for (int f = 0; f < frames; f++) {
        for (int i = 0; i < 480; i++) {
            float t = (f * 480 + i) / 48000.f, v = 0;
            /* 150 Hz buzz, on and off twice a second, over white noise */
            for (int h = 1; h < 8; h++) v += sinf(6.2831853f * 150 * h * t) / h;
            x[i] = (f / 25 & 1 ? 4000 * v : 0) + (int)(rand() % 1001) - 500;
        }
        uint32_t c = esp_cpu_get_cycle_count();
        rnnoise_process_frame(st, x, x);
        c = esp_cpu_get_cycle_count() - c;
        total += c;
        if (c > worst) worst = c;
        if (f % 20 == 0) vTaskDelay(1);
    }
    float budget = CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ * 10000.f;
    printf("cycles per frame: avg %lu, worst %lu = %.1f%% / %.1f%% of one core at %d MHz\n",
           (unsigned long)(total / frames), (unsigned long)worst,
           100 * (total / frames) / budget, 100 * worst / budget,
           CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("stack high-water mark left: %u bytes\n",
           (unsigned)uxTaskGetStackHighWaterMark(NULL));
    rnnoise_destroy(st);
    printf("done\n");
}
