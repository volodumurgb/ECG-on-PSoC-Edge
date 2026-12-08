# Tests, results and iterations (2026-11-26)

Full generated tables: [results/main/TABLES.md](../results/main/TABLES.md). Per-record and per-window values are in the CSV files beside it.

## Setup

- Data: PTT-PPG v1.1.0, 22 subjects x sit/walk/run, six PPG channels. The 12-bit WFDB samples were resampled 500 → 100 Hz (`scipy.signal.resample_poly`), offset removed and multiplied by 4.
- Reference: dataset ECG R peaks. One constant ECG-to-PPG delay per record/channel/detector, chosen to maximise matches in −0.2..1.0 s; ±150 ms one-to-one matching.
- Split: subjects 1-11 for choosing settings and channel, 12-22 reported.
- Unit tests: 8 synthetic/matcher tests pass (`tests/test_ppg.py`).
- Hardware: KIT_PSE84_AI, UART replay. No sensor.

## Board versus PC (verified on hardware)

| Run | Signal | Speed | Peaks board / PC | Status lines matching |
|---|---|---|---|---|
| Subject 12 excerpt | 120 s | 1x | 139 / 139, identical | 38 / 38 |
| Subjects 12-22, green distal, concatenated | 16 106 s | 40x | 21 969 / 21 969, identical | 5367 / 5367 |

This shows the firmware reproduces the PC build on this stream, so PC accuracy applies to it for the same input. It does not show anything about sensor acquisition.

## Beat detection, held-out subjects, green distal channel (`pleth_3`)

| Activity | Embedded median F1 % | Worst record | Offline MSPTDfast median | Offline Elgendi median |
|---|---|---|---|---|
| sit | 99.9 | 91.7 | 99.8 | 99.8 |
| walk | 98.8 | 59.1 | 98.7 | 94.9 |
| run | 99.9 | 94.2 | 99.8 | 99.9 |

![F1 by activity](../results/main/f1_by_activity.png)

- Paired mean differences favour the embedded version by 0.4-1.6 F1 points, bootstrap intervals just above zero (11 subjects). Do not read this as a better algorithm: the offline versions differ in refinement tolerance, overlap and filtering, and the embedded overlap was chosen on this dataset.
- Medians hide failures. Walking has records at 59-68 % (subjects 12, 13); on development subjects, 8 (walk 53 %, run 49 %) and 11 fail too. For subjects 8, 11, 13 the match stays low within 60 s segments, so it is not slow clock drift. The cause (contact, motion, annotation) was not identified.
- Held-out and development subjects differ: green-distal medians were walk 99.7 / run 99.3 on development, 98.8 / 99.9 held out.

## Sensor site and wavelength dominate

| Embedded median F1 %, held out | sit | walk | run |
|---|---|---|---|
| distal green `pleth_3` | 99.9 | 98.8 | 99.9 |
| distal `pleth_1` | 99.9 | 91.2 | 99.5 |
| proximal green `pleth_6` | 99.9 | 71.3 | 89.4 |
| proximal `pleth_4` | 99.4 | 55.8 | 58.2 |

Placement and wavelength changed results far more than the choice among the three detectors. Treat the headline numbers as "good fingertip green PPG", not as wrist performance.

## Motion

Mean 20 s window F1: 99.2 % at acceleration std < 0.05 g, 97.2 % at 0.3-0.6 g, 93.7 % above 0.6 g (green distal). Intermediate bins hold too few windows to interpret.

## Heart rate as the device reports it

| Held out | Coverage | MAE bpm | errors > 5 bpm |
|---|---|---|---|
| all, any HR | 100 % | 4.38 | 14.3 % |
| all, regularity ≥ 0.875 | 88 % | 2.52 | 7.7 % |
| walk, any HR | 100 % | 9.79 | 30.7 % |
| walk, gated | 76 % | 5.44 | 16.0 % |

![Regularity gate](../results/main/hr_gate.png)

- The gate removes many wrong values but **not all**: about one gated walking value in six is still off by more than 5 bpm.
- With 20 s window-median heart rate during walking, offline Elgendi was more accurate (MAE 4.46 bpm) than the embedded detector (7.07) despite lower median F1. Better F1 does not guarantee better heart rate; the failing records drive the mean.

## Improvement iterations (development subjects, all six channels)

| Change | sit / walk / run median F1 | Decision |
|---|---|---|
| Start: reference settings | 99.9 / 80.9 / 91.5 | |
| No inversion | 98.9 / 61.7 / 81.4 | keep inversion |
| 8 s window | 99.9 / 80.8 / 90.3 | reject |
| Band 0.5-5 Hz | 99.9 / 77.2 / 88.4 | reject |
| Band 0.67-4 Hz | 99.9 / 80.7 / 90.6 | reject |
| Band 0.9-4 Hz | 99.9 / 82.4 / 93.5 | reject: synthetic F1 fell to 0.67 at 40 bpm and 0.79 at 45 bpm (measured with 3 s hop) |
| 3 s hop | 99.9 / 81.5 / 91.3 | **adopt**: fixes missed beats at 40 bpm (synthetic F1 0.961 → 0.987); data effect negligible |
| Add regularity gate | HR MAE 10.9 → 3.9 bpm at 67 % coverage | **adopt**, threshold 0.875 |
| `-ffp-contract=off` | board/PC: 1 differing peak, 2 differing status lines → 0 | **adopt** |

Raw runs: `results/iter1_dev_variants` and `iter1_dev_combined` were produced when the default hop was 4.8 s (`device` there means reference settings; combined `tuned` = 3 s hop + 0.9-4 Hz); `iter2_dev_final` uses the shipped code. `board_test_set/summary_default_host.json` is the replay before the floating-point fix.

## Second dataset: wrist during exercise (the detector fails here)

[Wrist PPG During Exercise v1.0.0](https://physionet.org/content/wrist/1.0.0/): 19 records, 8 subjects, 113 min, 11 375 ECG beats; walking, running, low and high resistance cycling. Settings frozen from the finger data. 256 → 100 Hz, one gain per record, trailing missing samples (≤1.2 s per record) trimmed. PC build only, not replayed on the board. Run: `analysis/wrist.py --out results/wrist`.

Heart-rate mean absolute error in bpm, 20 s windows, mean over records:

| | high-res. bike | low-res. bike | run | walk | all |
|---|---|---|---|---|---|
| Embedded | 32.2 | 20.2 | 42.0 | 30.9 | 31.2 |
| Embedded, input flipped | 28.0 | 16.7 | 42.4 | 30.6 | 29.6 |
| Offline MSPTDfast | 23.7 | 15.4 | 44.0 | 28.4 | 28.3 |
| Offline Elgendi | 27.6 | 20.6 | 38.7 | 13.8 | 24.3 |
| Always answer 100 bpm | 19.1 | 14.3 | 25.4 | 16.2 | 18.6 |

- On the whole set **every detector is worse than a constant guess**. Some records work (embedded with flipped input: 4-10 bpm on `s9_walk`, both subject 1 bike records, `s3_low_resistance_bike`, `s6_low_resistance_bike`).
- The regularity gate does not rescue it: as the device would report it, error is 35.6 bpm (all) and 44.5 bpm on the 16 % of samples the gate accepts.
- Beat F1 (median about 55 %) is close to the chance control (about 53 %), so beat-level scores carry almost no information here. The fitted delay also varied by seconds between one-minute segments.
- A separate spectral-peak estimate of heart rate on the same files also failed (mean error 37 bpm), and a median of 11 % of band power lay within ±5 bpm of the ECG rate. This points to weak or motion-dominated pulse content more than to the beat-search step. ECG/PPG synchronisation problems are not ruled out, and the accelerometer and gyroscope were not used.

## Limitations

- Healthy adults; no arrhythmia, low-perfusion or skin-tone analysis. Resting bradycardia tested only synthetically. Wrist signals tested only during exercise, never at rest.
- Per-record delay fitting uses the reference, which flatters all detectors and hides absolute timing; "timing MAD" is jitter around that delay. Some records on poor channels reached the delay search bounds (11 of 1188 record-channel-detector fits).
- WFDB data are 12-bit over each record's full range; real AFE resolution is higher and its noise differs.
- Settings were chosen on development subjects, but the held-out set was only 11 people. It has now been seen; further tuning needs new data.
- No power measurement, no long-duration soak, no fault-injection on UART for PPG mode.

## Next steps

1. Attach a PPG front end to the kit and record with a reference ECG.
2. Evaluate wrist data that includes rest (PPG-DaLiA, non-commercial licence).
3. Add accelerometer-based motion cancellation; required before any wrist use during exercise.
4. Add contact-loss and saturation detection.
