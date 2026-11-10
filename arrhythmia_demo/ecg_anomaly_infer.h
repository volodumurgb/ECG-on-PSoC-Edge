#ifndef ECG_ANOMALY_INFER_H
#define ECG_ANOMALY_INFER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Standalone experimental wrapper. Single owner on CM55; not reentrant.
 * Initialize once; pass exactly 256 signed samples at 200 Hz, R at index 128.
 * Return 0=N, 1=S, 2=V or a negative error. Outputs are THREE logits.
 * N covers only normal-beat annotations, not all non-ectopic AAMI beats.
 */
void ecg_anomaly_init(void);
int ecg_anomaly_predict(const int16_t input[256], float logits[3]);
#ifdef __cplusplus
}
#endif
#endif
