#ifndef ECG_IPC_H
#define ECG_IPC_H
#include <stdbool.h>
#include <stdint.h>
#include "cy_pdl.h"
#include "mtb_ipc.h"
#include "ecg_config.h"
#include "ecg_runtime_config.h"
#include "ecg_nn_metrics.h"
/* BSP reserves MTB_IPC_CHAN_0 for SRF. CHAN_1 is dedicated to this app.
 * Polling needs no notification IRQ. One in-flight request, explicit ownership.
 */
#define ECG_IPC_CHANNEL ((uint32_t)MTB_IPC_CHAN_1)
#define ECG_IPC_MAGIC UINT32_C(0x45434733)
#define ECG_IPC_TIMEOUT_MS 2000u
typedef struct {
    uint32_t magic;
    uint32_t sequence;
    uint64_t r_index;
    int32_t classification; /* Runtime class ID or negative error */
    uint16_t rr_samples;
    uint16_t rr_baseline_samples;
    uint32_t runtime_id;
    nn_inference_metrics_t metrics;
    int16_t samples[ECG_WINDOW_SAMPLES];
} ecg_ipc_frame_t;
/* This BSP maps 0x240FD000..0x240FFFFF non-cacheable on CM55.
 * CM33 allocates .cy_sharedmem in its 4 KiB 0x240FE000 region.
 */
static inline bool ecg_ipc_pointer_valid(const void *pointer)
{
    uintptr_t address = (uintptr_t)pointer;
    return address >= UINT32_C(0x240FE000) &&
           address <= UINT32_C(0x240FF000) - sizeof(ecg_ipc_frame_t) &&
           address % _Alignof(ecg_ipc_frame_t) == 0u;
}
#endif
