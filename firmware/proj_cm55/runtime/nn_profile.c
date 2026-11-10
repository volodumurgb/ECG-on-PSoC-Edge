#include <stddef.h>
#include <stdint.h>
#include "cy_pdl.h"
#include "nn_profile.h"
#if ECG_NN_BENCHMARK
extern uint8_t __HeapBase[], __StackLimit[], __StackTop[];
static uintptr_t peak_heap_end;
void *__real__sbrk(ptrdiff_t increment);
void *__wrap__sbrk(ptrdiff_t increment)
{
    void *old = __real__sbrk(increment);
    if (old != (void *)-1) {
        uintptr_t end = (uintptr_t)old + increment;
        if (end > peak_heap_end) peak_heap_end = end;
    }
    return old;
}
void nn_profile_init(void)
{
    /* Paint only unused stack below our current frame; never the caller frame.
     * Reports stack high-water after initialization and all model invocations.
     */
    uintptr_t stop = (__get_MSP() - 128u) & ~(uintptr_t)3u;
    for (volatile uint32_t *p=(uint32_t *)__StackLimit;(uintptr_t)p<stop;++p)
        *p=UINT32_C(0xECA55ECA);
    /* Independent 8 MHz IMO clock: elapsed wall time includes NPU waits.
     * 24-bit down-counter wraps at 2.097 s, matching IPC's 2 s failure bound.
     * CM33 uses CPU-clock SysTick and is unaffected by this external mux.
     */
    Cy_SysTick_Init(CY_SYSTICK_CLOCK_SOURCE_CLK_IMO,0xFFFFFFu);
    Cy_SysTick_DisableInterrupt();
    (void)__wrap__sbrk(0);
}
uint32_t nn_profile_timestamp(void) { return Cy_SysTick_GetValue(); }
uint32_t nn_profile_elapsed_us(uint32_t start)
{
    uint32_t ticks=(start-Cy_SysTick_GetValue())&0xFFFFFFu;
    return (ticks+CY_SYSCLK_IMO_FREQ/2000000u)/(CY_SYSCLK_IMO_FREQ/1000000u);
}
uint32_t nn_profile_heap_highwater(void)
{
    return peak_heap_end >= (uintptr_t)__HeapBase ? (uint32_t)(peak_heap_end-(uintptr_t)__HeapBase) : 0u;
}
uint32_t nn_profile_stack_highwater(void)
{
    uint32_t *p=(uint32_t *)__StackLimit;
    while ((uintptr_t)p<(uintptr_t)__StackTop && *p==UINT32_C(0xECA55ECA)) ++p;
    return (uint32_t)((uintptr_t)__StackTop-(uintptr_t)p);
}
#else
void nn_profile_init(void) {}
uint32_t nn_profile_timestamp(void) { return 0; }
uint32_t nn_profile_elapsed_us(uint32_t start) { (void)start; return 0; }
uint32_t nn_profile_heap_highwater(void) { return 0; }
uint32_t nn_profile_stack_highwater(void) { return 0; }
#endif
