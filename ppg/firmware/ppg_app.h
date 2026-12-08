/* CM33 glue for PPG_MODE=1. Included by the ECG project's proj_cm33_ns/main.c.
 * UART output:  PPG_PEAK:<sample index>
 *               PPG_HR:<bpm x10>,<regularity %>,<analysis cycles>   once per window
 * Input is the same int16 LE stream as ECG mode, but sampled at PPG_FS (100 Hz).
 */
#ifndef PPG_APP_H
#define PPG_APP_H
#include "ppg_beat.h"

static ppg_t ppg;

static void ppg_app_init(void)
{
    ppg_init(&ppg);
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static void ppg_app_sample(int16_t raw)
{
    uint32_t peaks[PPG_MAX_PEAKS];
    char line[48];
    bool window_due = ppg.count + 1u == ppg.next;
    uint32_t started = DWT->CYCCNT;
    uint32_t n = ppg_push(&ppg, (float)raw, peaks);
    uint32_t cycles = DWT->CYCCNT - started; /* includes any interrupts taken meanwhile */
    if (!window_due) return;
    for (uint32_t i = 0u; i < n; ++i) {
        snprintf(line, sizeof(line), "PPG_PEAK:%lu\r\n", (unsigned long)peaks[i]);
        Cy_SCB_UART_PutString(ECG_UART_HW, line);
    }
    snprintf(line, sizeof(line), "PPG_HR:%ld,%ld,%lu\r\n",
             (long)(ppg_heart_rate_bpm(&ppg) * 10.0f + 0.5f),
             (long)(ppg_regularity(&ppg) * 100.0f + 0.5f), (unsigned long)cycles);
    Cy_SCB_UART_PutString(ECG_UART_HW, line);
}
#endif
