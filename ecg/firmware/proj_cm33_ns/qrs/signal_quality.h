#ifndef ECG_SIGNAL_QUALITY_H
#define ECG_SIGNAL_QUALITY_H
#include <stdint.h>
#include <stdlib.h>
/* Independent of R detections: report complete 256-sample intervals even when
 * signal loss prevents every QRS trigger. O(1) state and work per sample. */
static inline uint32_t ecg_signal_quality_push(uint64_t index,int16_t raw)
{
    static int16_t low,high;
    static unsigned clipped,maxabs;
    if (index%256u==0u) { low=high=raw;clipped=maxabs=0; }
    if (raw<low) low=raw;
    if (raw>high) high=raw;
    unsigned magnitude=(unsigned)abs((int)raw);
    if (magnitude>maxabs) maxabs=magnitude;
    clipped+=raw==INT16_MIN || raw==INT16_MAX;
    if (index%256u!=255u) return 0;
    return (low==high ? 1u:0u) | (clipped>=4u ? 2u:0u) | (maxabs<=1u ? 4u:0u);
}
#endif
