/* See ppg_beat.h. Peak search ported from msptdfastv2_beat_detector.m (ppg-beats, MIT).
 * Differences from the reference: causal filter here (reference: caller pre-filters),
 * peaks only (no onsets), scalogram evaluated without storing the matrix,
 * and refractory-based merging of overlapping windows.
 */
#include "ppg_beat.h"
#include <math.h>
#include <string.h>

/* Second-order Butterworth section via the bilinear transform. */
static void biquad_design(ppg_biquad_t *q, float cutoff, int highpass)
{
    float k = tanf(3.14159265f * cutoff / (float)PPG_FS);
    float norm = 1.0f / (1.0f + 1.41421356f * k + k * k);
    q->b0 = (highpass ? 1.0f : k * k) * norm;
    q->b1 = (highpass ? -2.0f : 2.0f) * q->b0;
    q->b2 = q->b0;
    q->a1 = 2.0f * (k * k - 1.0f) * norm;
    q->a2 = (1.0f - 1.41421356f * k + k * k) * norm;
    q->z1 = q->z2 = 0.0f;
}

static float biquad_run(ppg_biquad_t *q, float x)
{
    float y = q->b0 * x + q->z1;
    q->z1 = q->b1 * x - q->a1 * y + q->z2;
    q->z2 = q->b2 * x - q->a2 * y;
    return y;
}

void ppg_init(ppg_t *p)
{
    memset(p, 0, sizeof(*p));
    biquad_design(&p->high, PPG_LOW_HZ, 1);
    biquad_design(&p->low, PPG_HIGH_HZ, 0);
    p->next = PPG_WIN;
}

static void accept_peak(ppg_t *p, uint32_t index, uint32_t *peaks, uint32_t *n)
{
    if (p->has_peak && index < p->last_peak + PPG_REFRACTORY) return;
    if (*n >= PPG_MAX_PEAKS) return;
    if (p->has_peak) p->ibi[p->ibi_n++ % PPG_IBI_COUNT] = index - p->last_peak;
    p->has_peak = 1u;
    p->last_peak = index;
    peaks[(*n)++] = index;
}

static uint32_t analyse(ppg_t *p, uint32_t *peaks)
{
    uint32_t start = p->count - PPG_WIN, head = p->count % PPG_WIN, n = 0u;
    /* head is the oldest sample of a full ring */
    memcpy(p->win, p->ring + head, (PPG_WIN - head) * sizeof(float));
    memcpy(p->win + PPG_WIN - head, p->ring, head * sizeof(float));

    const int m = (int)PPG_DS_LEN;
    float *x = p->ds;
    float mean = 0.0f, slope_num = 0.0f, slope_den = 0.0f, centre = 0.5f * (float)(m - 1);
    for (int i = 0; i < m; ++i) {
        x[i] = p->win[(uint32_t)i * PPG_DS];
        mean += x[i];
    }
    mean /= (float)m;
    for (int i = 0; i < m; ++i) {
        float t = (float)i - centre;
        slope_num += t * (x[i] - mean);
        slope_den += t * t;
    }
    for (int i = 0; i < m; ++i)
        x[i] -= mean + slope_num / slope_den * ((float)i - centre);

    /* Scales no longer than a 30 bpm period. */
    int half = (m + 1) / 2 - 1;
    float duration = (float)m / (float)PPG_DS_FS;
    int max_scale = 0;
    for (int k = 1; k <= half; ++k)
        if (((float)half / (float)k) / duration >= 0.5f) max_scale = k;

    int lambda = 0, best = -1;
    for (int k = 1; k <= max_scale; ++k) {
        int gamma = 0;
        for (int j = k; j < m - k; ++j)
            gamma += x[j] > x[j - k] && x[j] > x[j + k];
        if (gamma > best) { best = gamma; lambda = k; }
    }
    if (best <= 0) return 0u;

    const int tol = (int)((PPG_FS + 19u) / 20u); /* ceil(0.05 s) */
    for (int j = lambda; j < m - lambda; ++j) {
        int k = 1;
        while (k <= lambda && x[j] > x[j - k] && x[j] > x[j + k]) ++k;
        if (k <= lambda) continue;
        /* centre follows the 1-based index scaling of the reference */
        int c = (j + 1) * (int)PPG_DS - 1;
        int lo = c - tol < 0 ? 0 : c - tol;
        int hi = c + tol >= (int)PPG_WIN ? (int)PPG_WIN - 1 : c + tol;
        int arg = lo;
        for (int i = lo + 1; i <= hi; ++i)
            if (p->win[i] > p->win[arg]) arg = i;
        accept_peak(p, start + (uint32_t)arg, peaks, &n);
    }
    return n;
}

uint32_t ppg_push(ppg_t *p, float raw, uint32_t peaks[PPG_MAX_PEAKS])
{
    if (!isfinite(raw)) raw = 0.0f;
#if PPG_INVERT
    raw = -raw;
#endif
    if (p->count == 0u) {
        /* start the high-pass in steady state so the DC level causes no step response */
        p->high.z1 = -p->high.b0 * raw;
        p->high.z2 = p->high.b2 * raw;
    }
    p->ring[p->count % PPG_WIN] = biquad_run(&p->low, biquad_run(&p->high, raw));
    if (++p->count != p->next) return 0u;
    p->next += PPG_HOP;
    return analyse(p, peaks);
}

uint32_t ppg_flush(ppg_t *p, uint32_t peaks[PPG_MAX_PEAKS])
{
    if (p->count < PPG_WIN || p->count == p->next - PPG_HOP) return 0u;
    return analyse(p, peaks);
}

/* Number of stored intervals; *median receives their median, in samples. */
static uint32_t interval_median(const ppg_t *p, float *median)
{
    uint32_t v[PPG_IBI_COUNT];
    uint32_t n = p->ibi_n < PPG_IBI_COUNT ? p->ibi_n : PPG_IBI_COUNT;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t value = p->ibi[i], j = i;
        for (; j > 0u && v[j - 1u] > value; --j) v[j] = v[j - 1u];
        v[j] = value;
    }
    *median = n ? 0.5f * (float)(v[(n - 1u) / 2u] + v[n / 2u]) : 0.0f;
    return n;
}

float ppg_heart_rate_bpm(const ppg_t *p)
{
    float median;
    if (interval_median(p, &median) < 3u || p->count - p->last_peak > PPG_WIN) return 0.0f;
    float bpm = 60.0f * (float)PPG_FS / median;
    return bpm >= 30.0f && bpm <= 200.0f ? bpm : 0.0f;
}

float ppg_regularity(const ppg_t *p)
{
    float median;
    if (interval_median(p, &median) < PPG_IBI_COUNT || p->count - p->last_peak > PPG_WIN)
        return 0.0f;
    uint32_t close = 0u;
    for (uint32_t i = 0u; i < PPG_IBI_COUNT; ++i)
        close += fabsf((float)p->ibi[i] - median) <= 0.2f * median;
    return (float)close / (float)PPG_IBI_COUNT;
}
