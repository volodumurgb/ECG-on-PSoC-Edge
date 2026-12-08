#ifndef ECG_INT8_BACKEND_H
#define ECG_INT8_BACKEND_H
#include <stdint.h>
int ecg_int8_init(void);
int ecg_int8_prepare(const float *input);
int ecg_int8_predict(void);
uint32_t ecg_int8_arena_used(void);
uint32_t ecg_int8_arena_capacity(void);
uint32_t ecg_int8_npu_cycles(void);
#endif
