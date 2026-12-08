#ifndef ECG_NN_TRIGGER_H
#define ECG_NN_TRIGGER_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "../shared/ecg_ipc.h"
#if ECG_ENABLE_CNN
#define ECG_HISTORY_SAMPLES 1024u
#define ECG_PENDING_PEAKS 8u
CY_SECTION_SHAREDMEM static ecg_ipc_frame_t nn_frame;
static int16_t raw_history[ECG_HISTORY_SAMPLES];
typedef struct {
    uint64_t r_index;
    uint16_t rr;
    uint16_t baseline;
} ecg_pending_beat_t;
static ecg_pending_beat_t pending_peaks[ECG_PENDING_PEAKS];
#if ECG_BEAT_MODE
static uint64_t last_peak;
static bool have_peak;
static float rr_average;
#if ECG_RR_MEDIAN
static uint16_t rr_history[8];
static unsigned rr_history_count,rr_history_next;
#endif
#endif
static uint32_t pending_read, pending_write, nn_sequence, nn_started;
static bool nn_in_flight, nn_failed;
static IPC_STRUCT_Type *nn_channel;
static void nn_transport_init(void)
{
    memset(&nn_frame, 0, sizeof(nn_frame));
    nn_frame.magic = ECG_IPC_MAGIC;
    nn_channel = Cy_IPC_Drv_GetIpcBaseAddress(ECG_IPC_CHANNEL);
    if (Cy_IPC_Drv_IsLockAcquired(nn_channel)) {
        nn_failed = true;
        uart_metric("ERR", -30);
    }
}
static void nn_poll(void)
{
    if (!nn_in_flight || nn_failed) return;
    if (!Cy_IPC_Drv_IsLockAcquired(nn_channel)) {
        __DMB();
        nn_in_flight = false;
        if (nn_frame.classification < 0) {
            uart_metric("ERR", nn_frame.classification);
            nn_failed = true;
        } else if (nn_frame.classification <= (ECG_BEAT_MODE ? ECG_MAX_BEAT_ID : 1)) {
#if ECG_NN_BENCHMARK
            char reply[160];
            const nn_inference_metrics_t *m=&nn_frame.metrics;
            int count=snprintf(reply,sizeof(reply),
                "BENCH:%lu,%ld,%ld,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\r\n",
                (unsigned long)nn_frame.sequence,(long)nn_frame.classification,(long)m->score_ppm,
                (unsigned long)m->preprocess_us,(unsigned long)m->inference_us,
                (unsigned long)m->arena_used,(unsigned long)m->arena_capacity,
                (unsigned long)m->heap_highwater,(unsigned long)m->stack_highwater,
                (unsigned long)m->core_hz,(unsigned long)nn_frame.runtime_id);
            if (count>0 && (size_t)count<sizeof(reply)) Cy_SCB_UART_PutString(ECG_UART_HW,reply);
#elif ECG_BEAT_MODE
#if ECG_QUALITY_EXTENDED
            if (nn_frame.metrics.quality_mask)
                uart_index_event("QUALITY", nn_frame.r_index, (int)nn_frame.metrics.quality_mask);
#endif
            uart_index_event("BEAT", nn_frame.r_index, nn_frame.classification);
#else
            uart_metric("CNN", nn_frame.classification);
#endif
        } else {
            uart_metric("ERR", -31);
            nn_failed = true;
        }
    } else if ((uint32_t)(milliseconds - nn_started) >= ECG_IPC_TIMEOUT_MS) {
        /* Never reuse a buffer still owned by CM55. HRV continues. */
        uart_metric("ERR", -32);
        nn_failed = true;
    }
}
#if ECG_NN_BENCHMARK
static bool nn_benchmark_can_accept(void) { return !nn_failed && !nn_in_flight; }
static void nn_benchmark_submit(const volatile int16_t *samples)
{
    if (!nn_benchmark_can_accept()) return;
    nn_frame.sequence=++nn_sequence;
    nn_frame.classification=-35;
    for (size_t i=0;i<ECG_WINDOW_SAMPLES;++i) nn_frame.samples[i]=samples[i];
#if ECG_BEAT_MODE
    nn_frame.rr_samples = (uint16_t)samples[ECG_WINDOW_SAMPLES];
    nn_frame.rr_baseline_samples = (uint16_t)samples[ECG_WINDOW_SAMPLES + 1u];
#endif
    __DMB();
    if (Cy_IPC_Drv_SendMsgPtr(nn_channel,0u,&nn_frame)!=CY_IPC_DRV_SUCCESS) {
        uart_metric("ERR",-36); nn_failed=true; return;
    }
    nn_started=milliseconds;
    nn_in_flight=true;
}
#endif
static void nn_record_sample(uint64_t index, int16_t raw)
{
    raw_history[index % ECG_HISTORY_SAMPLES] = raw;
}
static void nn_trigger_peak(uint64_t index, int16_t delay)
{
    if (nn_failed || index < (uint16_t)delay) return;
    uint64_t r_index = index - (uint16_t)delay;
    ecg_pending_beat_t beat = { .r_index = r_index };
#if ECG_BEAT_MODE
    if (have_peak) {
        if (r_index <= last_peak) return;
        uint64_t interval = r_index - last_peak;
        beat.rr = interval > UINT16_MAX ? UINT16_MAX : (uint16_t)interval;
        beat.baseline = rr_average > 0.0f ? (uint16_t)(rr_average + 0.5f) : beat.rr;
#if ECG_RR_MEDIAN
        uint16_t sorted[8];
        for (unsigned k=0;k<rr_history_count;++k) sorted[k]=rr_history[k];
        for (unsigned k=1;k<rr_history_count;++k) {
            uint16_t value=sorted[k];unsigned at=k;
            while (at && sorted[at-1]>value) { sorted[at]=sorted[at-1];--at; }
            sorted[at]=value;
        }
        if (rr_history_count) {
            unsigned mid=rr_history_count/2;
            beat.baseline=rr_history_count%2 ? sorted[mid] : (uint16_t)(((uint32_t)sorted[mid-1]+sorted[mid]+1u)/2u);
        }
#endif
        if (interval >= 50u && interval <= 500u) {
#if ECG_RR_MEDIAN
            rr_history[rr_history_next++%8]=beat.rr;
            if (rr_history_count<8) ++rr_history_count;
#endif
            rr_average = rr_average > 0.0f ? rr_average + ((float)interval - rr_average) / 8.0f :
                         (float)interval;
        }
    }
    last_peak = r_index;
    have_peak = true;
#endif
    if (r_index < ECG_WINDOW_SAMPLES / 2u) return;
    if (pending_write - pending_read == ECG_PENDING_PEAKS) {
        uart_metric("ERR", -33);
        return;
    }
    pending_peaks[pending_write++ % ECG_PENDING_PEAKS] = beat;
}
static void nn_submit_ready(uint64_t index)
{
    nn_poll();
    if (nn_failed || nn_in_flight || pending_write == pending_read) return;
    const ecg_pending_beat_t *beat = &pending_peaks[pending_read % ECG_PENDING_PEAKS];
    uint64_t r_index = beat->r_index;
    uint64_t first = r_index - ECG_WINDOW_SAMPLES / 2u;
    if (index < first + ECG_WINDOW_SAMPLES - 1u) return;
    if (index - first >= ECG_HISTORY_SAMPLES) {
        ++pending_read;
        uart_metric("ERR", -34);
        return;
    }
    nn_frame.r_index = r_index;
    nn_frame.rr_samples = beat->rr;
    nn_frame.rr_baseline_samples = beat->baseline;
    nn_frame.sequence = ++nn_sequence;
    nn_frame.classification = -35;
    for (size_t i = 0; i < ECG_WINDOW_SAMPLES; ++i)
        nn_frame.samples[i] = raw_history[(first + i) % ECG_HISTORY_SAMPLES];
    __DMB();
    if (Cy_IPC_Drv_SendMsgPtr(nn_channel, 0u, &nn_frame) != CY_IPC_DRV_SUCCESS) {
        uart_metric("ERR", -36);
        nn_failed = true;
        return;
    }
    ++pending_read;
    nn_started = milliseconds;
    nn_in_flight = true;
}
#else
static void nn_transport_init(void) {}
static void nn_poll(void) {}
static void nn_record_sample(uint64_t index, int16_t raw) { (void)index; (void)raw; }
static void nn_trigger_peak(uint64_t index, int16_t delay) { (void)index; (void)delay; }
static void nn_submit_ready(uint64_t index) { (void)index; }
#endif
#endif
