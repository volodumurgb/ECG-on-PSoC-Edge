/* UART transport and integration with the QRS detector (qrs/detector.h, Hamilton by default).
*
* Build as C11 in the selected PSoC Edge core application (e.g. proj_cm33_ns).
* Existing BSP/security configuration is preserved. CM33 launches CM55 when
* a validated CNN model is enabled. The unchanged detector consumes 200 Hz.
*
* Device Configurator:
*   - Enable a dedicated SCB UART, alias ECG_UART, RX + TX, 115200 baud, 8N1.
*   - Configure its clock/divider for 115200; baud is NOT set by a C constant.
*   - Assign RX/TX to the board's USB-UART bridge or external UART adapter.
*   - Disable CTS and DMA; rxFifoTriggerLevel = 0; no TX interrupts.
*   - Route the SCB interrupt/peripheral to this core/security domain.
*   - Save and regenerate cycfg_peripherals.h / cycfg_pins.h.
* Generated symbols used here: ECG_UART_HW, ECG_UART_config, ECG_UART_IRQ.
* Rename these three symbols if your configurator uses another alias.
* Do not initialize retarget-io or another UART driver on this same SCB.
*
* Wire format: signed int16 little-endian, low byte then high byte, no text.
* Start the PC sender only AFTER initialization, at the first sample's low byte.
* Raw bytes have no CRC or frame markers. After a detected loss/error, stop
* the PC sender, clear its pending transmission, reset MCU, then start a new
* stream from a sample boundary. Reception never guesses resynchronization.
*/
#include <stdio.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include "qrs/detector.h"
#include "cy_pdl.h"
#include "cybsp.h"
#include "cycfg_peripherals.h"
#include "cycfg_pins.h"
#include "system_edge.h"
#include "ecg_ring_buffer.h"
#if ECG_QUALITY_EXTENDED
#include "qrs/signal_quality.h"
#endif

/* UART batch size only. The algorithm processes each sample individually
* and retains its state across consecutive batches.
*/
#include "../shared/ecg_config.h"
#include "../shared/ecg_runtime_config.h"
#if ECG_NN_BENCHMARK
#define ECG_RX_BATCH (ECG_WINDOW_SAMPLES + (ECG_BEAT_MODE ? 2u : 0u))
#elif ECG_BEAT_MODE || PPG_MODE
#define ECG_RX_BATCH 1u
#else
#define ECG_RX_BATCH ECG_WINDOW_SAMPLES
#endif
#define ECG_UART_IRQ_PRIORITY 3u
/* UART FIFO status masks use the same SCB RX interrupt register bits. */
#define ECG_RX_HW_ERRORS (CY_SCB_UART_RX_OVERFLOW | \
                        CY_SCB_UART_RX_ERR_FRAME | \
                        CY_SCB_UART_RX_ERR_PARITY | \
                        CY_SCB_UART_RX_BREAK_DETECT)
#define ECG_RX_IRQ_MASK (CY_SCB_UART_RX_NOT_EMPTY | ECG_RX_HW_ERRORS)
#define ECG_FAULT_RING_FULL (1u << 0)
#define ECG_FAULT_UART      (1u << 1)

_Static_assert(ECG_RX_BATCH <= ECG_RING_CAPACITY,
            "Window must fit the ring");

static ecg_ring_t rx_ring;
static cy_stc_scb_uart_context_t uart_context;
static atomic_uint rx_fault;
static uint8_t pending_low_byte;
static bool have_low_byte;

/* Inspect these in the debugger. A nonzero fault invalidates this stream. */
static volatile uint32_t last_uart_error;
static volatile uint32_t windows_received;
/* Volatile keeps the transport demo's samples observable in the debugger. */
static volatile int16_t window[ECG_RX_BATCH];

static volatile uint32_t milliseconds;
#if !ECG_NN_BENCHMARK
static atomic_bool rx_activity;
#endif

static void tick_1ms(void)
{
    ++milliseconds;
#if !ECG_NN_BENCHMARK
    static uint16_t active_ms;
    static uint16_t phase_ms;
    if (atomic_exchange_explicit(&rx_activity, false, memory_order_relaxed))
        active_ms = 350u;
    if (active_ms != 0u) {
        --active_ms;
        if (++phase_ms == 500u) phase_ms = 0u;
    } else {
        phase_ms = 0u;
    }
    Cy_GPIO_Write(CYBSP_USER_LED1_PORT, CYBSP_USER_LED1_PIN,
                  active_ms != 0u && phase_ms < 250u);
#endif
}
static void uart_metric(const char *metric, int32_t value)
{
    char buffer[32];
    int count = snprintf(buffer, sizeof(buffer), "%s:%ld\r\n", metric, (long)value);
    if (count > 0 && (size_t)count < sizeof(buffer))
        Cy_SCB_UART_PutString(ECG_UART_HW, buffer);
}
#if ECG_BEAT_MODE && !ECG_NN_BENCHMARK
static void uart_index_event(const char *metric, uint64_t index, int classification)
{
    /* ModusToolbox's newlib-nano printf has no long-long formatting. */
    char digits[21];
    char *first = &digits[sizeof(digits) - 1u];
    *first = '\0';
    do {
        *--first = (char)('0' + index % 10u);
        index /= 10u;
    } while (index != 0u);

    char reply[40];
    int length = classification < 0
        ? snprintf(reply, sizeof(reply), "%s:%s\r\n", metric, first)
        : snprintf(reply, sizeof(reply), "%s:%s,%d\r\n", metric, first, classification);
    if (length > 0 && (size_t)length < sizeof(reply))
        Cy_SCB_UART_PutString(ECG_UART_HW, reply);
}
#endif
#include "ecg_nn_trigger.h"
#if PPG_MODE
#include "ppg_app.h" /* from ppg/firmware */
#endif

static void fatal_init_error(void)
{
    __disable_irq();
    for (;;)
    {
        __NOP();
    }
}

static void stop_rx_isr(unsigned int fault)
{
    atomic_store_explicit(&rx_fault, fault, memory_order_release);
    Cy_SCB_SetRxInterruptMask(ECG_UART_HW, 0u);
    have_low_byte = false;
    Cy_SCB_UART_ClearRxFifo(ECG_UART_HW);
    Cy_SCB_ClearRxInterrupt(ECG_UART_HW, ECG_RX_IRQ_MASK);
}

static bool check_uart_error_isr(void)
{
    uint32_t errors = Cy_SCB_GetRxInterruptStatus(ECG_UART_HW) & ECG_RX_HW_ERRORS;
    if (errors != 0u)
    {
        last_uart_error = errors;
        stop_rx_isr(ECG_FAULT_UART);
        return true;
    }
    return false;
}

static void ecg_uart_rx_isr(void)
{
    if (atomic_load_explicit(&rx_fault, memory_order_relaxed) != 0u)
    {
        return;
    }
    if (check_uart_error_isr())
    {
        return;
    }
    while (Cy_SCB_UART_GetNumInRxFifo(ECG_UART_HW) != 0u)
    {
        if (check_uart_error_isr())
        {
            return;
        }
        uint8_t byte = (uint8_t)Cy_SCB_UART_Get(ECG_UART_HW);
        if (!have_low_byte)
        {
            pending_low_byte = byte;
            have_low_byte = true;
        }
        else
        {
            uint16_t bits = (uint16_t)((uint16_t)pending_low_byte |
                                    ((uint16_t)byte << 8));
            /* Explicit signed decode, without implementation-defined narrowing. */
            int32_t value = bits < 0x8000u ? (int32_t)bits : (int32_t)bits - 65536;
            have_low_byte = false;
            if (!ecg_ring_push_isr(&rx_ring, (int16_t)value))
            {
                stop_rx_isr(ECG_FAULT_RING_FULL);
                return;
            }
#if !ECG_NN_BENCHMARK
            atomic_store_explicit(&rx_activity, true, memory_order_relaxed);
#endif
        }
    }
    if (!check_uart_error_isr())
    {
        /* NOT_EMPTY is level-sensitive; clear only after draining the FIFO. */
        Cy_SCB_ClearRxInterrupt(ECG_UART_HW, CY_SCB_UART_RX_NOT_EMPTY);
    }
}

static void ecg_uart_init(void)
{
    const cy_stc_sysint_t irq_config = {
        .intrSrc = (IRQn_Type)ECG_UART_IRQ,
        .intrPriority = ECG_UART_IRQ_PRIORITY
    };

    ecg_ring_init(&rx_ring);
    atomic_init(&rx_fault, 0u);
#if !ECG_NN_BENCHMARK
    atomic_init(&rx_activity, false);
#endif
    have_low_byte = false;
    NVIC_DisableIRQ(irq_config.intrSrc);

    /* Pins and peripheral clock/divider are initialized by cybsp_init(). */
    if (Cy_SCB_UART_Init(ECG_UART_HW, &ECG_UART_config, &uart_context) !=
        CY_SCB_UART_SUCCESS)
    {
        fatal_init_error();
    }
    Cy_SCB_SetRxInterruptMask(ECG_UART_HW, 0u);
    Cy_SCB_SetTxInterruptMask(ECG_UART_HW, 0u);
    Cy_SCB_UART_ClearRxFifo(ECG_UART_HW);
    Cy_SCB_ClearRxInterrupt(ECG_UART_HW, ECG_RX_IRQ_MASK);

    if (Cy_SysInt_Init(&irq_config, ecg_uart_rx_isr) != CY_SYSINT_SUCCESS)
    {
        fatal_init_error();
    }
    NVIC_ClearPendingIRQ(irq_config.intrSrc);
    Cy_SCB_SetRxInterruptMask(ECG_UART_HW, ECG_RX_IRQ_MASK);
    NVIC_EnableIRQ(irq_config.intrSrc);
    Cy_SCB_UART_Enable(ECG_UART_HW);
}

int main(void)
{
    if (cybsp_init() != CY_RSLT_SUCCESS)
    {
        fatal_init_error();
    }

#if PPG_MODE
    ppg_app_init();
#else
    ecg_qrs_init();
#endif
    ecg_uart_init();
    Cy_SysTick_Init(CY_SYSTICK_CLOCK_SOURCE_CLK_CPU, SystemCoreClock / 1000u - 1u);
    (void)Cy_SysTick_SetCallback(0u, tick_1ms);
    __enable_irq();
    nn_transport_init();
#if ECG_ENABLE_CNN && !PPG_MODE
    Cy_SysEnableCM55(MXCM55, CY_CM55_APP_BOOT_ADDR, 10u);
#endif
    uint64_t sample_index = 0u;
    bool fault_reported = false;

    while (true)
    {
        if (sample_index != 0u) nn_submit_ready(sample_index - 1u);
        else nn_poll();
        if (atomic_load_explicit(&rx_fault, memory_order_acquire) != 0u)
        {
            if (!fault_reported) {
                uart_metric("ERR", (int32_t)atomic_load_explicit(&rx_fault, memory_order_acquire));
                fault_reported = true;
            }
            continue;
        }

        if (
#if ECG_NN_BENCHMARK
            nn_benchmark_can_accept() &&
#endif
            ecg_ring_read_window(&rx_ring, window, ECG_RX_BATCH))
        {
            if (atomic_load_explicit(&rx_fault, memory_order_acquire) != 0u)
            {
                continue;
            }

            ++windows_received;
#if ECG_NN_BENCHMARK
            nn_benchmark_submit(window);
#else
            for (size_t i = 0u; i < ECG_RX_BATCH; ++i)
            {
                int16_t raw = window[i];
#if PPG_MODE
                ppg_app_sample(raw);
#else
#if ECG_QUALITY_EXTENDED && ECG_BEAT_MODE
                uint32_t signal_quality=ecg_signal_quality_push(sample_index,raw);
                if (signal_quality)
                    uart_index_event("QUALITY_INTERVAL",sample_index-255u,(int)signal_quality);
#endif
                nn_record_sample(sample_index, raw);
                int16_t delay = ecg_qrs_push(raw);

                if (delay > 0)
                {
                    int16_t hrv = ecg_qrs_rmssd();
                    char out_buffer[32];

                    snprintf(out_buffer, sizeof(out_buffer),
                             "HRV:%d\r\n", (int)hrv);
                    Cy_SCB_UART_PutString(ECG_UART_HW, out_buffer);
#if ECG_BEAT_MODE
                    if (sample_index >= (uint16_t)delay)
                        uart_index_event("PEAK", sample_index - (uint16_t)delay, -1);
#endif
                    nn_trigger_peak(sample_index, delay);
                }
                nn_submit_ready(sample_index);
                ++sample_index;
#endif
            }
#endif
        }
    }
}
