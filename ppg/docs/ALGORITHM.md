# Detector specification

## Processing

1. Optional inversion (raw light intensity falls at systole).
2. Causal 2nd-order Butterworth high-pass 0.67 Hz and low-pass 8 Hz.
3. Every 3 s, on the last 601 samples (6 s): take every 5th sample (20 Hz), remove the linear trend, count local maxima at each scale k ≤ 19, pick the scale λ with most maxima, keep points that are maxima at all scales 1..λ, refine each to the highest filtered sample within ±50 ms.
4. Merge windows: accept a peak only if ≥ 250 ms after the previous accepted one.

## Interface (`src/ppg_beat.h`)

| Call | Input | Output |
|---|---|---|
| `ppg_init` | state (5400 bytes, caller-owned) | |
| `ppg_push` | one raw sample (float, any constant gain/offset) | count and 0-based indices of new peaks; non-zero only on window completion |
| `ppg_flush` | end of stream | peaks of the last partial hop |
| `ppg_heart_rate_bpm` | | median of last ≤8 intervals; 0 = unavailable |
| `ppg_regularity` | | share of last 8 intervals within 20 % of median; accept HR when ≥ 0.875 |

Peak indices refer to the filtered signal, so they include the causal filter's delay; they are not calibrated for pulse-arrival-time measurement.

## Configuration (compile-time)

| Macro | Default | Note |
|---|---|---|
| `PPG_FS` | 100 | multiple of 20; only 100 Hz was tested |
| `PPG_INVERT` | 1 | set 0 if the source already has upward pulses |
| `PPG_LOW_HZ` / `PPG_HIGH_HZ` | 0.67 / 8 | 0.9/4 scored higher in motion but failed below 50 bpm |
| `PPG_WIN_SECONDS` | 6 | reference value |
| `PPG_HOP` | 3 s of samples | reference is 4.8 s |

## Differences from the MATLAB reference

Causal filter inside the detector; peaks only (no onsets); scalogram not stored; 50 % overlap; refractory merge instead of `unique` + tidy-up (the tidy function was not reviewed); window edges clamped. No numerical comparison with MATLAB was run. Agreement was checked loosely against the `neurokit2` port on synthetic data (F1 ≥ 0.97, ±50 ms).

## Assumptions

- Uniform sampling, no dropped samples; no sensor-off or saturation detection (a flat signal gives no peaks, noise can give peaks).
- Heart rate 30-200 bpm (tested synthetically at 40-180).
- Regularity is a consistency gate, not signal quality: periodic motion can pass it and irregular rhythms such as atrial fibrillation will be rejected. Neither was tested.
- The sample counter is 32-bit (wraps after 497 days at 100 Hz); wrap behaviour is not handled.

## Resources on CM33 (Release, GCC Arm 14.2.1)

| Item | Value |
|---|---|
| Detector code (`ppg_beat.o`) | 1434 B (excluding math library and `main.c` glue) |
| State | 5400 B static; 128 B peak buffer on stack |
| Analysis window | median 62 439, max 68 682 cycles, measured with DWT, interrupts included |
| Time at 200 MHz | ≈0.34 ms per 3 s. The 200 MHz value is `CLKHF0` in the BSP; that CM33 runs at it is assumed, not measured |
| Latency, beat to report | median 1.8 s, 95th percentile 3.2 s, max 5.4 s (sample-time, from board replay; excludes UART) |

Power was not measured.
