/* RNNoise for ESP32-S3. Same functions as xiph/rnnoise,
 * but each call takes 960 samples. */
#ifndef RNNOISE_H
#define RNNOISE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DenoiseState DenoiseState;
typedef struct RNNModel RNNModel;

/* Always 960 samples (20 ms at 48 kHz mono), twice upstream's. */
int rnnoise_get_frame_size(void);

/* model must be NULL: only the built-in model is supported.
 * Returns NULL on failure. Uses PSRAM for all but the working memory if there
 * is any. Do not create or destroy states from two tasks at once. */
DenoiseState *rnnoise_create(RNNModel *model);

void rnnoise_destroy(DenoiseState *st);

/* Denoise 960 samples, scaled like int16 (+-32768, not +-1.0). out may equal
 * in, and is 960 samples behind it. Returns voice probability, 0 to 1. A state must not be used from two
 * tasks at once, separate states may. Do not call from an ISR. */
float rnnoise_process_frame(DenoiseState *st, float *out, const float *in);

#ifdef __cplusplus
}
#endif
#endif
