#include <stddef.h>
#include <stdint.h>
#include "mtb_ml.h"
#include MTB_ML_INCLUDE_MODEL_FILE(ECG_CNN)
#include "nn_backend.h"
static mtb_ml_model_t *model;
_Static_assert(sizeof(MTB_ML_DATA_T) == sizeof(float), "Select ML_FLOAT32");
int nn_backend_init(void)
{
    const mtb_ml_model_bin_t binary = {MTB_ML_MODEL_BIN_DATA(ECG_CNN)};
    if (mtb_ml_init(3) != MTB_ML_RESULT_SUCCESS) return -10;
    if (mtb_ml_model_init(&binary, NULL, &model) != MTB_ML_RESULT_SUCCESS) return -11;
    if (model == NULL || model->input_size != 256 || model->output_size != 1 ||
        model->input_type_size != sizeof(float) || model->output_type_size != sizeof(float)) return -12;
    return 0;
}
int nn_backend_predict(const float *normalized, float *probability)
{
    if (!model || !normalized || !probability) return -13;
    if (mtb_ml_model_run(model,(float *)normalized) != MTB_ML_RESULT_SUCCESS) return -14;
    if (!model->output) return -15;
    *probability = model->output[0];
    return 0;
}
uint32_t nn_backend_workspace_used(void) { return model ? (uint32_t)model->buffer_size : 0u; }
uint32_t nn_backend_workspace_capacity(void) { return ECG_CNN_ARENA_SIZE; }
