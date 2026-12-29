/* Stands in for the model that upstream downloads, with our layer sizes. */
#ifndef RNNOISE_DATA_H
#define RNNOISE_DATA_H
#include "nnet.h"

#define CONV1_OUT_SIZE 96
#define CONV1_IN_SIZE 65
#define CONV1_STATE_SIZE (2 * CONV1_IN_SIZE)
#define CONV2_OUT_SIZE 128
#define CONV2_IN_SIZE CONV1_OUT_SIZE
#define CONV2_STATE_SIZE (2 * CONV2_IN_SIZE)
#define GRU1_OUT_SIZE 128
#define GRU1_STATE_SIZE 128
#define GRU2_OUT_SIZE 128
#define GRU2_STATE_SIZE 128
#define GRU3_OUT_SIZE 128
#define GRU3_STATE_SIZE 128

typedef struct {
    LinearLayer conv1, conv2, gru1_input, gru1_recurrent, gru2_input, gru2_recurrent,
                gru3_input, gru3_recurrent, dense_out, vad_dense;
} RNNoise;
int init_rnnoise(RNNoise *model, const WeightArray *arrays);
#endif
