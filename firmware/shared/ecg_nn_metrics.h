#ifndef ECG_NN_METRICS_H
#define ECG_NN_METRICS_H
#include <stdint.h>
typedef struct {
    int32_t score_ppm;
    uint32_t preprocess_us, inference_us, arena_used, arena_capacity;
    uint32_t heap_highwater, stack_highwater, core_hz;
} nn_inference_metrics_t;
#endif
