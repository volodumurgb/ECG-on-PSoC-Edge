#ifndef ECG_QRS_DETECTOR_H
#define ECG_QRS_DETECTOR_H
#include <stdint.h>

void ecg_qrs_init(void);
int16_t ecg_qrs_push(int16_t raw);
int16_t ecg_qrs_rmssd(void);
#endif
