#ifndef ECG_CONFIG_H
#define ECG_CONFIG_H
#include <stdint.h>
#include "ecg_model_enabled.h"
#define ECG_WINDOW_SAMPLES 256u
#define ECG_SAMPLE_RATE 200u
/* Full-range signed ADC input. Constant gain; never normalize each PT batch.
 * LP direct-form-II has gain 36: 36 * 512 = 18432 < INT16_MAX.
 * These are bounded algorithm counts, NOT calibrated millivolts.
 */
#define ECG_ADC_BITS 16u
#define ECG_PT_INPUT_BITS 10u
#define ECG_PT_SHIFT (ECG_ADC_BITS > ECG_PT_INPUT_BITS ? ECG_ADC_BITS - ECG_PT_INPUT_BITS : 0u)
_Static_assert(ECG_ADC_BITS >= 2u && ECG_ADC_BITS <= 16u, "Invalid ADC width");
static inline int16_t ecg_scale_for_pt(int16_t raw)
{
    int32_t value = (int32_t)raw / (INT32_C(1) << ECG_PT_SHIFT);
    /* Guard a mismatched configured ADC width without wrapping. */
    if (value > 511) value = 511;
    if (value < -512) value = -512;
    return (int16_t)value;
}
#endif
