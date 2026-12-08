#ifndef ECG_RING_BUFFER_H
#define ECG_RING_BUFFER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <stdatomic.h>

/* One ISR producer and one foreground consumer, on the SAME CPU core.
 * No DMA or second CPU may access this ring. Initialize before enabling RX.
 * The memory orders publish samples before publishing their indices.
 */
#define ECG_RING_CAPACITY 4096u
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "ISR requires lock-free indices");
_Static_assert(UINT_MAX == UINT32_MAX, "Indices must be 32-bit unsigned int");
_Static_assert((ECG_RING_CAPACITY & (ECG_RING_CAPACITY - 1u)) == 0u,
               "Capacity must be a power of two");
_Static_assert(ECG_RING_CAPACITY < UINT_MAX / 2u, "Capacity too large");

typedef struct
{
    int16_t samples[ECG_RING_CAPACITY];
    atomic_uint write_index;
    atomic_uint read_index;
} ecg_ring_t;

static inline void ecg_ring_init(ecg_ring_t *ring)
{
    atomic_init(&ring->write_index, 0u);
    atomic_init(&ring->read_index, 0u);
}

/* ISR only. Never overwrites unread samples; false means the ring is full. */
static inline bool ecg_ring_push_isr(ecg_ring_t *ring, int16_t sample)
{
    unsigned int write = atomic_load_explicit(&ring->write_index,
                                              memory_order_relaxed);
    unsigned int read = atomic_load_explicit(&ring->read_index,
                                             memory_order_acquire);
    if ((unsigned int)(write - read) >= ECG_RING_CAPACITY)
    {
        return false;
    }
    ring->samples[write & (ECG_RING_CAPACITY - 1u)] = sample;
    atomic_store_explicit(&ring->write_index, write + 1u, memory_order_release);
    return true;
}

/* Foreground only. Copies a complete window, or leaves output and ring intact.
 * The producer can continue receiving while this function copies samples.
 * Destination must be a separate array, large enough for count samples.
 */
static inline bool ecg_ring_read_window(ecg_ring_t *ring, volatile int16_t *destination,
                                        size_t count)
{
    if (destination == NULL || count == 0u || count > ECG_RING_CAPACITY)
    {
        return false;
    }
    unsigned int read = atomic_load_explicit(&ring->read_index,
                                             memory_order_relaxed);
    unsigned int write = atomic_load_explicit(&ring->write_index,
                                              memory_order_acquire);
    if ((unsigned int)(write - read) < count)
    {
        return false;
    }
    for (size_t i = 0u; i < count; ++i)
    {
        destination[i] = ring->samples[(read + (unsigned int)i) &
                                       (ECG_RING_CAPACITY - 1u)];
    }
    atomic_store_explicit(&ring->read_index, read + (unsigned int)count,
                          memory_order_release);
    return true;
}

#endif
