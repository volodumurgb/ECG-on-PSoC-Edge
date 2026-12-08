#ifndef ECG_QUALITY_H
#define ECG_QUALITY_H
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "quality_thresholds.h"
/* Bitmask contract: 1 flatline, 2 saturation, 4 loss, 8 HF, 16 baseline,
 * 32 step, 64 repeated samples. These rules assess a completed 256-sample
 * window, require no future data beyond the existing +127 sample contract,
 * allocate no memory and never modify the original waveform. */
static inline uint32_t ecg_quality_mask(const int16_t *x)
{
    double mean=0.0,variance=0.0,hf=0.0,first=0.0,last=0.0;
    unsigned clipped=0,constant=0,maxabs=0,maxstep=0;
    int16_t low=x[0],high=x[0];
    for (unsigned i=0;i<256;++i) {
        mean+=x[i];
        if (x[i]<low) low=x[i];
        if (x[i]>high) high=x[i];
        unsigned magnitude=(unsigned)abs((int)x[i]);
        if (magnitude>maxabs) maxabs=magnitude;
        clipped += x[i]==INT16_MIN || x[i]==INT16_MAX;
        if (i<32) first+=x[i];
        if (i>=224) last+=x[i];
        if (i>0) {
            unsigned step=(unsigned)abs((int)x[i]-(int)x[i-1]);
            if (step>maxstep) maxstep=step;
            constant+=step==0;
        }
        if (i>1) {
            double second=(double)x[i]-2.0*x[i-1]+x[i-2];
            hf+=second*second;
        }
    }
    mean/=256.0;
    for (unsigned i=0;i<256;++i) { double d=x[i]-mean;variance+=d*d; }
    double std=sqrt(variance/256.0);
    if (std<1.0) std=1.0;
    uint32_t mask=(low==high ? 1u:0u) | (clipped>=4 ? 2u:0u) | (maxabs<=1 ? 4u:0u);
    if (sqrt(hf/254.0)/std>ECG_SQI_HF) mask|=8u;
    if (fabs(first-last)/32.0/std>ECG_SQI_BASELINE) mask|=16u;
    if ((double)maxstep/std>ECG_SQI_STEP) mask|=32u;
    if ((double)constant/255.0>ECG_SQI_CONSTANT) mask|=64u;
    return mask;
}
#endif
