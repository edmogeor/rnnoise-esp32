/* Unpacks src/weights.h into floats for upstream's network code. */
#include <stddef.h>
#include "rnnoise_data.h"
#include "../src/weights.h"

const WeightArray rnnoise_arrays[1];

static float unpacked[195 * 96 + 288 * 128 + 6 * 384 * 128 + 512 * 33], *pool;

/* Upstream wants one column after another, and all of one gate before the next.
 * at is where a GRU keeps each gate's scale, NULL for other layers. */
static LinearLayer layer(const int8_t *w, const float *scale, const float *bias,
                         int cols, int rows, int bits, int first, const int *at)
{
    int padded = (cols + 31) / 32 * 32;
    float *out = pool;
    pool += rows * cols;
    for (int r = 0; r < rows; r++) {
        int row = at ? r % 128 * 3 + r / 128 : r + first;
        float s = at ? scale[row / 3 * 10 + at[row % 3]] : scale[row];
        for (int c = 0; c < cols; c++) {
            float v;
            if (bits == 8) {
                v = w[row * padded + c];
                /* gen_weights.py added this for packed inputs */
                if (cols == 512 && c % 32 < 16) v -= w[row * padded + c + 16] / 16.f;
            } else {
                int byte = w[row * padded / 2 + c / 32 * 16 + c % 16];
                int low = ((byte + 8) & 15) - 8;
                v = c % 32 < 16 ? (byte - low) / 16 : low;
            }
            out[c * rows + r] = v * s;
        }
    }
    return (LinearLayer){.bias = bias + first, .float_weights = out,
                         .nb_inputs = cols, .nb_outputs = rows};
}

int init_rnnoise(RNNoise *m, const WeightArray *arrays)
{
    static const int at_in[] = {0, 3, 6}, at_rec[] = {1, 4, 8};
    static float bias[3][2][3 * 128];
    const weights_t *W = &flash_weights;
    LinearLayer *gru = &m->gru1_input;
    (void)arrays;
    pool = unpacked;
    m->conv1 = layer(W->conv1.w, W->conv1.scale, W->conv1.bias, 195, 96, 8, 0, NULL);
    m->conv2 = layer(W->conv2.w, W->conv2.scale, W->conv2.bias, 288, 128, 4, 0, NULL);
    for (int l = 0; l < 3; l++) {
        const float *k = W->gru[l].k;
        /* z and r biases are already added up, only h has a second one */
        for (int i = 0; i < 128; i++, k += 10) {
            bias[l][0][i] = k[2];
            bias[l][0][128 + i] = k[5];
            bias[l][0][256 + i] = k[7];
            bias[l][1][256 + i] = k[9];
        }
        k = W->gru[l].k;
        gru[2 * l] = layer(W->gru[l].w_in, k, bias[l][0], 128, 384, 4, 0, at_in);
        gru[2 * l + 1] = layer(W->gru[l].w_rec, k, bias[l][1], 128, 384, 4, 0, at_rec);
    }
    m->dense_out = layer(W->out.w, W->out.scale, W->out.bias, 512, 32, 8, 0, NULL);
    m->vad_dense = layer(W->out.w, W->out.scale, W->out.bias, 512, 1, 8, 32, NULL);
    return 0;
}
