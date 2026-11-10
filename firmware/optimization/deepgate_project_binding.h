#ifndef DEEPGATE_PROJECT_BINDING_H
#define DEEPGATE_PROJECT_BINDING_H
#include <stdint.h>
/* Integration contract implemented against the downloaded generated headers.
 * This header is NOT a declaration of DeepGate SDK/runtime APIs.
 */
int ecg_dg_model_init(void);
int ecg_dg_model_predict(const float normalized[256],float *sigmoid_probability);
uint32_t ecg_dg_model_workspace_bytes(void);
#endif
