#include <stdint.h>
#include <stddef.h>
#include "../../firmware/proj_cm33_ns/PanTompkins.h"
#include "../../firmware/proj_cm33_ns/qrs/hamilton.h"
#include "../../firmware/shared/ecg_config.h"

size_t ecg_detect(const int16_t *input, size_t length, size_t *peaks, int hamilton)
{
    if (hamilton) ecg_hamilton_init();
    else PT_init();
    size_t count = 0;
    for (size_t i = 0; i < length; ++i) {
        int16_t delay = hamilton ? ecg_hamilton_push(input[i]) : PT_StateMachine(ecg_scale_for_pt(input[i]));
        if (delay > 0 && (size_t)delay <= i) peaks[count++] = i - (size_t)delay;
    }
    return count;
}
