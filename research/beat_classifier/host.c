#include "compact_input.h"
#include "compact_model.h"

int ecg_host_prepare(const int16_t *raw, uint16_t rr, uint16_t baseline, float *input)
{
    return ecg_compact_input(raw, rr, baseline, input);
}
