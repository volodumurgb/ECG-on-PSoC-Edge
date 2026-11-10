#ifndef ECG_COMPACT_INPUT_H
#define ECG_COMPACT_INPUT_H
#include <stdbool.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "../../../shared/ecg_config.h"

#define ECG_COMPACT_CHANNELS 3u
#define ECG_COMPACT_CLASSES 4u
#define ECG_BEAT_UNUSABLE 4

static inline float ecg_rr_feature(float ratio)
{
    if (ratio < 0.25f) ratio = 0.25f;
    if (ratio > 2.5f) ratio = 2.5f;
    return ratio - 1.0f;
}

static inline bool ecg_compact_input(const int16_t *raw, uint16_t rr, uint16_t baseline, float *input)
{
    double mean = 0.0;
    unsigned int clipped = 0;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i) {
        mean += raw[i];
        clipped += raw[i] == INT16_MIN || raw[i] == INT16_MAX;
    }
    mean /= ECG_WINDOW_SAMPLES;
    double variance = 0.0;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i) {
        double centered = raw[i] - mean;
        variance += centered * centered;
    }
    if (variance == 0.0 || clipped >= 4u) return false;

    double denominator = sqrt(variance / ECG_WINDOW_SAMPLES) + 1e-8;
    bool known = rr > 0 && baseline > 0;
    float ratio = known ? ecg_rr_feature((float)rr / baseline) : 0.0f;
    float seconds = known ? ecg_rr_feature((float)rr / ECG_SAMPLE_RATE) : 0.0f;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i) {
        input[i * ECG_COMPACT_CHANNELS] = (float)((raw[i] - mean) / denominator);
        input[i * ECG_COMPACT_CHANNELS + 1] = ratio;
        input[i * ECG_COMPACT_CHANNELS + 2] = seconds;
    }
    return true;
}

static inline int ecg_compact_argmax(const float *logits)
{
    int best = 0;
    for (int i = 0; i < ECG_COMPACT_CLASSES; ++i) {
        if (!isfinite(logits[i])) return -15;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}
#endif
