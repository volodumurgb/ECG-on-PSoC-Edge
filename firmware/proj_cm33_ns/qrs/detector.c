#include "detector.h"

#ifndef ECG_QRS_HAMILTON
#define ECG_QRS_HAMILTON 0
#endif

#if ECG_QRS_HAMILTON
#include "hamilton.h"
void ecg_qrs_init(void) { ecg_hamilton_init(); }
int16_t ecg_qrs_push(int16_t raw) { return ecg_hamilton_push(raw); }
int16_t ecg_qrs_rmssd(void) { return ecg_hamilton_rmssd(); }
#else
#include "../PanTompkins.h"
#include "../../shared/ecg_config.h"
void ecg_qrs_init(void) { PT_init(); }
int16_t ecg_qrs_push(int16_t raw) { return PT_StateMachine(ecg_scale_for_pt(raw)); }
int16_t ecg_qrs_rmssd(void) { return PT_get_HRV_RMSSD_output(); }
#endif
