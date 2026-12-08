/* Infineon TFLM backend. Same [1,1,256,3] input for CPU INT8 and U55. */
#include <math.h>
#include "mtb_ml.h"
#include "ECGU_tflm_model_int8x8.h"
#include "int8_backend.h"
static mtb_ml_model_t *model;
static int8_t quantized[768];
static uint32_t npu_cycles;
_Static_assert(sizeof(MTB_ML_DATA_T)==1, "Select ML_INT8x8");
int ecg_int8_init(void)
{
    const mtb_ml_model_bin_t binary={MTB_ML_MODEL_BIN_DATA(ECGU)};
    if (mtb_ml_init(3)!=MTB_ML_RESULT_SUCCESS) return -40;
    if (mtb_ml_model_init(&binary,NULL,&model)!=MTB_ML_RESULT_SUCCESS) return -41;
    if (!model || model->input_size!=768 || model->output_size!=4 ||
        model->input_type_size!=1 || model->output_type_size!=1 || model->input_scale<=0) return -42;
    /* Enables the hardware PMU block while leaving middleware timestamp profiling
     * disabled. Independent IMO timing is used by nn_inference.c instead. */
    if (mtb_ml_model_profile_config(model,MTB_ML_PROFILE_DISABLE)!=MTB_ML_RESULT_SUCCESS) return -45;
    return 0;
}
int ecg_int8_prepare(const float *input)
{
    if (!model) return -43;
    for (unsigned i=0;i<768;++i) {
        long q=lrintf(input[i]/model->input_scale)+model->input_zero_point;
        quantized[i]=(int8_t)(q < -128 ? -128 : q > 127 ? 127 : q);
    }
    return 0;
}
int ecg_int8_predict(void)
{
    mtb_ml_npu_cycles=0;
    if (mtb_ml_model_run(model,quantized)!=MTB_ML_RESULT_SUCCESS) return -44;
    npu_cycles=(uint32_t)mtb_ml_npu_cycles;
    int best=0;
    for (int i=1;i<4;++i) if (model->output[i]>model->output[best]) best=i;
    return best;
}
uint32_t ecg_int8_arena_used(void) { return model ? (uint32_t)model->buffer_size : 0; }
uint32_t ecg_int8_arena_capacity(void) { return ECGU_ARENA_SIZE; }
uint32_t ecg_int8_npu_cycles(void) { return npu_cycles; }
