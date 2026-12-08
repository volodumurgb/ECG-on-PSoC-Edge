#ifndef ECG_CNN_TFLM_MODEL_FLOAT_H
#define ECG_CNN_TFLM_MODEL_FLOAT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define ECG_CNN_MODEL_BIN_LEN 321328u
#define ECG_CNN_ARENA_SIZE (512u * 1024u)
extern const uint8_t ECG_CNN_model_bin[ECG_CNN_MODEL_BIN_LEN];
#ifdef __cplusplus
}
#endif
#endif
