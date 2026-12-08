/* Streaming PPG pulse-peak detector: causal band-pass + MSPTDfast v2.
 * Portable C99, no heap, single precision. See ../docs/ALGORITHM.md.
 * MSPTDfast portions: MIT, (c) 2022/2024 Peter H. Charlton, see ../LICENSE-MSPTDfast.txt
 */
#ifndef PPG_BEAT_H
#define PPG_BEAT_H
#include <stdint.h>

#ifndef PPG_FS
#define PPG_FS 100u /* input sample rate, Hz; multiple of 20 */
#endif
#ifndef PPG_WIN_SECONDS
#define PPG_WIN_SECONDS 6u
#endif
#ifndef PPG_INVERT
/* 1: raw reflective/transmissive light intensity (falls at systole). 0: pulses already point up. */
#define PPG_INVERT 1
#endif
#ifndef PPG_LOW_HZ
#define PPG_LOW_HZ 0.67f
#endif
#ifndef PPG_HIGH_HZ
#define PPG_HIGH_HZ 8.0f
#endif

#define PPG_DS_FS 20u
#define PPG_DS (PPG_FS / PPG_DS_FS)
#define PPG_WIN (PPG_WIN_SECONDS * PPG_FS + 1u)
#ifndef PPG_HOP
/* 50 % overlap. The reference uses 20 %, which leaves a blind edge in both neighbouring
 * windows when beats are slow (observed at 40 bpm). */
#define PPG_HOP ((PPG_WIN_SECONDS * PPG_FS) / 2u)
#endif
#define PPG_DS_LEN ((PPG_WIN - 1u) / PPG_DS + 1u)
#define PPG_MAX_PEAKS 32u /* per call; 6 s holds at most 24 peaks at the refractory limit */
#define PPG_REFRACTORY (PPG_FS / 4u) /* merges repeats from overlapping windows; caps HR at 240 bpm */
#define PPG_IBI_COUNT 8u

_Static_assert(PPG_FS % PPG_DS_FS == 0u && PPG_DS >= 1u, "PPG_FS must be a multiple of 20 Hz");

typedef struct { float b0, b1, b2, a1, a2, z1, z2; } ppg_biquad_t;

typedef struct {
    ppg_biquad_t high, low;
    float ring[PPG_WIN];   /* filtered signal */
    float win[PPG_WIN];    /* linearised copy of the current window */
    float ds[PPG_DS_LEN];  /* downsampled, detrended window */
    uint32_t count;        /* samples pushed; wraps after 497 days at 100 Hz */
    uint32_t next;         /* count at which the next window is analysed */
    uint32_t last_peak;
    uint32_t ibi[PPG_IBI_COUNT];
    uint32_t ibi_n;
    uint8_t has_peak;
} ppg_t;

void ppg_init(ppg_t *p);
/* Push one raw sample. Returns the number of NEW peaks written to peaks[]
 * (0-based sample indices, ascending); non-zero only when a window completes. */
uint32_t ppg_push(ppg_t *p, float raw, uint32_t peaks[PPG_MAX_PEAKS]);
/* End of stream: analyse the final partial hop. Needs at least one full window. */
uint32_t ppg_flush(ppg_t *p, uint32_t peaks[PPG_MAX_PEAKS]);
/* Median of up to 8 recent beat intervals. 0 if fewer than 3, no beat for a whole
 * window, or outside 30-200 bpm. Check ppg_regularity before trusting it. */
float ppg_heart_rate_bpm(const ppg_t *p);
/* Share (0..1) of the last 8 intervals within 20 % of their median; 0 until 8 exist.
 * A rhythm-consistency gate, not proof of signal quality: periodic motion can pass,
 * and irregular rhythms (e.g. atrial fibrillation) will fail. */
float ppg_regularity(const ppg_t *p);
#endif
