/* Hamilton-inspired streaming detector at 200 Hz.
 * Band-pass, absolute first difference, 80 ms mean, adaptive peak levels.
 * See Hamilton, Open Source ECG Analysis, Computers in Cardiology (2002).
 */
#include "hamilton.h"
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

enum { INTEGRATION = 16, HISTORY = 32, WARMUP = 400, REFRACTORY = 40, RR_DIFFS = 32 };

static struct {
    int32_t baseline_q8, filtered_q8, last_filtered;
    int32_t filtered[HISTORY], slopes[INTEGRATION], total;
    int32_t previous, before_previous, signal, noise;
    uint32_t index, last_peak, previous_rr, rr_count, rr_next;
    uint32_t differences[RR_DIFFS], squared_sum;
    bool found;
} state;

void ecg_hamilton_init(void)
{
    memset(&state, 0, sizeof(state));
}

static uint32_t magnitude(int32_t value)
{
    return (uint32_t)(value < 0 ? -value : value);
}

static void update_rr(uint32_t peak)
{
    if (state.found) {
        uint32_t interval = peak - state.last_peak;
        if (interval > 500) {
            state.rr_count = state.rr_next = state.squared_sum = state.previous_rr = 0;
            memset(state.differences, 0, sizeof(state.differences));
            return;
        }
        if (state.previous_rr) {
            uint32_t difference = magnitude((int32_t)interval - (int32_t)state.previous_rr);
            state.squared_sum -= state.differences[state.rr_next];
            state.differences[state.rr_next] = difference * difference;
            state.squared_sum += state.differences[state.rr_next];
            state.rr_next = (state.rr_next + 1u) % RR_DIFFS;
            if (state.rr_count < RR_DIFFS) ++state.rr_count;
        }
        state.previous_rr = interval;
    }
}

int16_t ecg_hamilton_push(int16_t raw)
{
    uint32_t i = state.index++;
    int32_t input_q8 = (int32_t)raw * 256;
    state.baseline_q8 += (input_q8 - state.baseline_q8) / 8;
    state.filtered_q8 += (input_q8 - state.baseline_q8 - state.filtered_q8) / 3;
    int32_t filtered = state.filtered_q8 / 256;
    state.filtered[i % HISTORY] = filtered;
    unsigned slot = i % INTEGRATION;
    state.total -= state.slopes[slot];
    state.slopes[slot] = (int32_t)magnitude(filtered - state.last_filtered);
    state.total += state.slopes[slot];
    state.last_filtered = filtered;

    int32_t candidate = state.previous;
    bool local_max = candidate > state.before_previous && candidate >= state.total;
    state.before_previous = candidate;
    state.previous = state.total;
    if (i < WARMUP) {
        if (local_max && candidate > state.signal) state.signal = candidate;
        return 0;
    }
    if (!local_max) return 0;

    uint32_t delay = 1;
    for (uint32_t lag = 2; lag <= INTEGRATION + 5; ++lag) {
        if (magnitude(state.filtered[(i - lag) % HISTORY]) >
            magnitude(state.filtered[(i - delay) % HISTORY])) delay = lag;
    }
    uint32_t peak = i - delay;
    int32_t threshold = state.noise + (state.signal - state.noise) / 3;
    if (candidate <= threshold || (state.found && i - state.last_peak < delay + REFRACTORY)) {
        if (candidate <= threshold) state.noise += (candidate - state.noise) / 8;
        return 0;
    }
    state.signal += (candidate - state.signal) / 8;
    update_rr(peak);
    state.last_peak = peak;
    state.found = true;
    return (int16_t)delay;
}

int16_t ecg_hamilton_rmssd(void)
{
    return state.rr_count == RR_DIFFS ? (int16_t)sqrtf((float)state.squared_sum / RR_DIFFS) : 0;
}
