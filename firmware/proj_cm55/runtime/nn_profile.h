#ifndef NN_PROFILE_H
#define NN_PROFILE_H
#include <stdint.h>
#include "../../shared/ecg_runtime_config.h"
void nn_profile_init(void);
uint32_t nn_profile_timestamp(void);
uint32_t nn_profile_elapsed_us(uint32_t start);
uint32_t nn_profile_heap_highwater(void);
uint32_t nn_profile_stack_highwater(void);
#endif
