#include "ecg_anomaly_infer.h"
#include "generated/beat_model.h"
#include <stdbool.h>
#include <stddef.h>
#include <math.h>

_Static_assert(ECGAB_DATA_IN_COUNT == 256, "Expected a 256-sample model");
_Static_assert(ECGAB_DATA_OUT_COUNT == 3, "Expected three class logits");
_Static_assert(ECGAB_DATA_IN_TYPE_ID == IMAGINET_TYPES_FLOAT32, "Expected float input");
_Static_assert(ECGAB_DATA_OUT_TYPE_ID == IMAGINET_TYPES_FLOAT32, "Expected float logits");

static bool initialized;
static float normalized[256];

void ecg_anomaly_init(void)
{
    ECGAB_init();
    initialized = true;
}

int ecg_anomaly_predict(const int16_t input[256], float logits[3])
{
    if (!initialized) return -1;
    if (input == NULL || logits == NULL) return -2;
    double mean = 0.0, variance = 0.0;
    for (size_t i = 0; i < 256; ++i) mean += input[i];
    mean /= 256.0;
    for (size_t i = 0; i < 256; ++i) {
        double centered = input[i] - mean;
        variance += centered * centered;
    }
    /* Reject a constant signal: this closed-set model has no noise class. */
    if (variance == 0.0) return -3;
    double denominator = sqrt(variance / 256.0) + 1e-8;
    for (size_t i = 0; i < 256; ++i)
        normalized[i] = (float)((input[i] - mean) / denominator);
    ECGAB_compute(normalized, logits);
    int best = 0;
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(logits[i])) return -4;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}
