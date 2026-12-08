#include "nn_backend.h"
#include "deepgate_project_binding.h"
/* These are OUR bridge symbols, not guessed vendor SDK functions.
 * Supply a binding to the actual compiler-generated Cortex-M55 artifact.
 * The makefile refuses this backend until that artifact/binding is installed.
 */
int nn_backend_init(void) { return ecg_dg_model_init(); }
int nn_backend_predict(const float *input,float *output) { return ecg_dg_model_predict(input,output); }
uint32_t nn_backend_workspace_used(void) { return ecg_dg_model_workspace_bytes(); }
uint32_t nn_backend_workspace_capacity(void) { return ecg_dg_model_workspace_bytes(); }
