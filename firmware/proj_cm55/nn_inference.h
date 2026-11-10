#ifndef NN_INFERENCE_H
#define NN_INFERENCE_H
#include <stdint.h>
#include "../shared/ecg_nn_metrics.h"
int nn_init(void);
int run_nn_inference(const int16_t *input_window, uint16_t rr, uint16_t rr_baseline);
const nn_inference_metrics_t *nn_get_metrics(void);
#endif
