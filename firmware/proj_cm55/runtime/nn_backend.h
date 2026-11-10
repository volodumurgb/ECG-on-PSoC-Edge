#ifndef NN_BACKEND_H
#define NN_BACKEND_H
#include <stdint.h>
/* Project ABI. All runtimes receive the SAME 256 normalized float32 values
 * and return the existing model's sigmoid probability, never logits/argmax.
 */
int nn_backend_init(void);
int nn_backend_predict(const float *normalized, float *probability);
uint32_t nn_backend_workspace_used(void);
uint32_t nn_backend_workspace_capacity(void);
#endif
