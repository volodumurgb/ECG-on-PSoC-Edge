#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "../shared/ecg_config.h"
#include "nn_inference.h"
#include "cy_pdl.h"
#include "runtime/nn_backend.h"
#include "runtime/nn_profile.h"
#if ECG_BEAT_MODE
#include "runtime/compact/compact_input.h"
#if ECG_QUALITY_EXTENDED
#include "runtime/compact/quality.h"
#endif
#if ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_U55 || ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_INT8
#include "runtime/compact/int8_backend.h"
#else
#include "compact_model.h"
#include "compact_memory.h"
#endif
#endif
static nn_inference_metrics_t metrics;
const nn_inference_metrics_t *nn_get_metrics(void) { return &metrics; }
#if ECG_ENABLE_CNN && ECG_BEAT_MODE
static float input[ECG_WINDOW_SAMPLES * ECG_COMPACT_CHANNELS];

int nn_init(void)
{
    nn_profile_init();
#if ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_U55 || ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_INT8
    return ecg_int8_init();
#else
    ECGC_init();
    return 0;
#endif
}

int run_nn_inference(const int16_t *input_window, uint16_t rr, uint16_t rr_baseline)
{
    if (input_window == NULL) return -13;
    uint32_t started = nn_profile_timestamp();
    bool usable = ecg_compact_input(input_window, rr, rr_baseline, input);
    metrics.quality_mask = 0;
#if ECG_QUALITY_EXTENDED
    metrics.quality_mask = ecg_quality_mask(input_window);
    usable = usable && metrics.quality_mask == 0;
#endif
#if ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_U55 || ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_INT8
    if (usable && ecg_int8_prepare(input)<0) return -43;
#endif
    metrics.preprocess_us = nn_profile_elapsed_us(started);
    metrics.inference_us = 0;
    int result = ECG_BEAT_UNUSABLE;
    if (usable) {
#if ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_U55 || ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_INT8
        started = nn_profile_timestamp();
        result = ecg_int8_predict();
        metrics.inference_us = nn_profile_elapsed_us(started);
#else
        float logits[ECG_COMPACT_CLASSES];
        started = nn_profile_timestamp();
        ECGC_compute(input, logits);
        metrics.inference_us = nn_profile_elapsed_us(started);
        result = ecg_compact_argmax(logits);
#endif
    }
#if ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_U55 || ECG_NN_RUNTIME == ECG_RUNTIME_COMPACT_INT8
    /* BENCH field 3 for runtime 5/6 is NPU PMU cycles, not probability ppm. */
    metrics.score_ppm = usable ? (int32_t)ecg_int8_npu_cycles() : 0;
    metrics.arena_used = ecg_int8_arena_used();
    metrics.arena_capacity = ecg_int8_arena_capacity();
#else
    metrics.score_ppm = 0;
    metrics.arena_used = ECG_COMPACT_WORKSPACE;
    metrics.arena_capacity = ECG_COMPACT_WORKSPACE;
#endif
    metrics.heap_highwater = nn_profile_heap_highwater();
    metrics.stack_highwater = nn_profile_stack_highwater();
    metrics.core_hz = SystemCoreClock;
    return result;
}
#elif ECG_ENABLE_CNN
static float normalized[ECG_WINDOW_SAMPLES];
int nn_init(void)
{
    nn_profile_init();
    return nn_backend_init();
}
int run_nn_inference(const int16_t *input_window, uint16_t rr, uint16_t rr_baseline)
{
    (void)rr;
    (void)rr_baseline;
    if (input_window == NULL) return -13;
    uint32_t started = nn_profile_timestamp();
    /* Same population std/Z-score as generate_dataset.py. Double accumulation
     * preserves the float64 preprocessing used before its float32 conversion.
     * Assumes a fixed positive ADC gain and offset over each window.
     */
    double mean = 0.0, variance = 0.0;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i) mean += input_window[i];
    mean /= ECG_WINDOW_SAMPLES;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i) {
        double centered = input_window[i] - mean;
        variance += centered * centered;
    }
    double denominator = sqrt(variance / ECG_WINDOW_SAMPLES) + 1e-8;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i)
        normalized[i] = (float)((input_window[i] - mean) / denominator);
    metrics.preprocess_us = nn_profile_elapsed_us(started);
    float probability = 0.0f;
    started = nn_profile_timestamp();
    int result = nn_backend_predict(normalized,&probability);
    metrics.inference_us = nn_profile_elapsed_us(started);
    if (result < 0) return result;
    if (!isfinite(probability) || probability < 0.0f || probability > 1.0f) return -15;
    metrics.score_ppm = (int32_t)(probability * 1000000.0f + 0.5f);
    metrics.arena_used = nn_backend_workspace_used();
    metrics.arena_capacity = nn_backend_workspace_capacity();
    metrics.heap_highwater = nn_profile_heap_highwater();
    metrics.stack_highwater = nn_profile_stack_highwater();
    metrics.core_hz = SystemCoreClock;
    /* Existing pipeline.py model includes sigmoid. Class 1 means R present. */
    return probability > 0.5f ? 1 : 0;
}
#else
int nn_init(void) { return -20; }
int run_nn_inference(const int16_t *input_window, uint16_t rr, uint16_t rr_baseline)
{
    (void)input_window;
    (void)rr;
    (void)rr_baseline;
    return -20;
}
#endif
