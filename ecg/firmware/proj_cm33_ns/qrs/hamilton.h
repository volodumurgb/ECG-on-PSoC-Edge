#ifndef ECG_QRS_HAMILTON_H
#define ECG_QRS_HAMILTON_H
#include <stdint.h>

void ecg_hamilton_init(void);
int16_t ecg_hamilton_push(int16_t raw);
int16_t ecg_hamilton_rmssd(void);
#endif
