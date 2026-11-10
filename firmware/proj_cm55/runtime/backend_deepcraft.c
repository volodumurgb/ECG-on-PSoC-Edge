#include <stddef.h>
#include "nn_backend.h"
#include "ecg_model.h"
#include "ecg_model_memory.h"
_Static_assert(ECGDC_DATA_IN_COUNT==256 && ECGDC_DATA_OUT_COUNT==1,"Wrong Studio model");
_Static_assert(ECGDC_DATA_IN_IS_QUANTIZED==0 && ECGDC_DATA_OUT_IS_QUANTIZED==0,"This binding is for Studio native float32");
int nn_backend_init(void) { ECGDC_init(); return 0; }
int nn_backend_predict(const float *input,float *probability)
{
    if (!input || !probability) return -13;
    ECGDC_compute(input,probability);
    return 0;
}
uint32_t nn_backend_workspace_used(void) { return ECGDC_WORKSPACE_BYTES; }
uint32_t nn_backend_workspace_capacity(void) { return ECGDC_WORKSPACE_BYTES; }
