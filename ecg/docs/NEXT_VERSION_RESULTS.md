# ECG next-version results — 19 November 2026

The selected **research candidate keeps the 7,984-parameter 1D CNN** and trains
with wider peak shifts. The 22,696- and 61,076-parameter models did not show
consistent validation gains. Its equivalent 2D INT8 export runs on U55-128 with
no graph CPU fallback. Preprocessing, SQI, detection, UART and IPC remain CPU work.
[Feasibility and official sources](ETHOS_U55_FEASIBILITY.md) ·
[Reproduction commands](REPRODUCE_V2.md)

## Evaluation scope

All **21 full baseline records** were replayed on the board: 10.5324 hours of
MLII ECG, accelerated transport at 20× with the ECG timebase still 200 Hz.
All 47,796 detected positions and 47,782 classifier replies matched the PC
pipeline. QRS F1 at ±150 ms was 99.5512%, median absolute localization error 5 ms,
with no UART errors. Detector state was reset for each record. This is separate
from the older short hardware clips.

The selected U55 firmware processed **four complete records: 105/200/214/222**,
totalling 2.0062 ECG hours. Candidate full 21-record figures below are PC results;
the four-record hardware subset cannot replace them.

The split contains 18 training people/19 records, four validation people, and
21 historical test people; 201/202 stay together in training. Calibration uses
930 training-only windows. Training V examples span 14 people/15 records;
validation has only 76 V beats across three people. The 21-record set was used
in earlier development. **No fresh independent final cohort was established.**

One physical MLII lead is resampled 360→200 Hz, scaled to 1024 counts/mV, and
windowed at R−128…R+127. Inputs remain waveform Z-score plus two causal RR
features. Labels: N=`N,e,j`, S=`A,a,J,S`, V=`V,E`, experimental B=`L,R` (custom
mapping). Complete-record V denominator is 3,202: 3,201 V and one E annotation.
These are beat results, not ventricular rhythm-episode detection.

## Measured baseline/candidate comparison

Same Hamilton detector and input scale throughout. Precision counts predictions
on excluded annotations and unmatched detections as false positives. Recall
includes boundary losses, missed peaks and rejected windows.

| Full 21-record pipeline | V TP / FP / FN | Precision | Recall | F1 | FP/hour | Accepted windows |
|---|---:|---:|---:|---:|---:|---:|
| Original float | 2994 / 1327 / 208 | 69.29% | 93.50% | 79.60% | 125.99 | 100% |
| Original float + SQI | 2994 / 1280 / 208 | 70.05% | 93.50% | 80.10% | 121.53 | 99.44% |
| Selected float + SQI | 2998 / 665 / 204 | 81.85% | 93.63% | 87.34% | 63.14 | 99.44% |
| Selected host INT8 + SQI | 2990 / 699 / 212 | 81.05% | 93.38% | 86.78% | 66.37 | 99.44% |

Selected INT8 reduces false V detections by **47.3%**, with recall 0.125
percentage points below the original pipeline. Float improves TP by four and
roughly halves FP. These are historical comparisons, not independent validation.

Of 3,202 true V/E beats, two lack a complete reference window and 16 are missed
by the detector. Classification losses are 190 original / 186 selected float /
194 selected INT8. SQI loses no true V detector window on this clean set.
Original false V predictions: 912 N, 139 L, 163 unmatched, 71 F, 26 A, seven a,
five R and four Q. Representative error panels show both localization failures
and genuine morphology/timing ambiguities.

Trade-offs are substantial: selected float S recall falls from **40.80% to
24.19%**, while B recall rises from 7.93% to 26.60%. On the 3,200 complete
reference-centered V windows, original precision/recall/F1 are 88.82/94.13/91.40%,
versus selected float 82.66/93.97/87.95%. The streaming gain is not a universal
classifier gain. The original model and runtime remain available.

Eleven training experiments cover two seeds per size, detected-centered windows,
median-eight causal RR, person/class-balanced sampling, and wider shifts.
Checkpoints use validation macro-F1; final selection uses validation only and
was saved before candidate historical evaluation. Selected seed: 20261120;
checkpoint: **epoch 2** of 32; augmentation: ±24 samples. A complete repeat
reproduced all 25 state tensors bit-for-bit. Seed variability/early overfitting
favor collecting more diverse people over increasing capacity. Matched-FP
validation points and retrospective common-recall curves are saved separately;
no test-derived threshold or label-specific tie correction is deployed.

## U55, parity and device budget

The original pool4 leaves a CPU MAX_POOL_2D fallback. Equivalent pool2/pool2
removes it. Float conversion agrees on 256/256 validation classes with max logit
error below 7e-6. Selected binary: 11,968 bytes, one Ethos-U subgraph representing
nine NPU operations, 16 KiB arena capacity. Compiler cycles are estimates.

| Same 256 balanced windows | Inference median / p95 µs | Preprocess median µs | RAM bound bytes | CM55 Flash load bytes |
|---|---:|---:|---:|---:|
| Original M55 float C | 3962 / 3965.25 | 137 | 22740 | 43748 |
| Original M55 INT8 | 728 / 733.25 | 313 | 43844 | 319916 |
| Original U55 INT8 | 87 / 87 | 312 | 41148 | 318068 |
| Selected U55 INT8 | 88 / 88 | 310 | 41596 | 318524 |
| Selected U55 INT8 + SQI | 88 / 88 | 503 | 41596 | 319052 |

U55 PMU counters are nonzero on all 256 accepted benchmark windows; original
and selected target classes match host INT8 256/256. CPU INT8 uses the same TFLM
call boundaries and has zero NPU cycles. Eight warmups and flat/saturation
probes are separate. Timing uses the independent 8 MHz IMO counter; RAM sums
static sections, observed heap break and painted-stack high water for these
workloads. Flash includes the runtime. SQI adds about 193 µs preprocessing;
preprocessing includes normalization and quantization. No energy trace exists.
The restored complete three-core/boot Intel HEX contains 371,544 unique payload
bytes; OpenOCD wrote 376,832 bytes including alignment. This project uses the kit's
external-Flash/RRAM layout; these are not internal-RRAM-only usage figures.

**Long-run INT8 parity is not exact.** Four full selected records give
10,063/10,082 class agreement (99.81%) against host TFLite AUTO/XNNPACK, with
all quality decisions/reasons and peak positions identical. All 19 disagreements
have tied or one-step host integer margins. Direct replay reproduces streaming
target labels for 14/14 investigated cases; host reference kernels match 13/14
of those target labels. This is consistent with integer-kernel rounding near
ties; strict integer bit parity remains unestablished. No test-label correction
was applied. On that four-record subset the target has V TP/FP/FN 997/210/126,
recall 88.78%, precision 82.60%, FP/hour 104.68. Its composition differs from the
full 21-record set. Saved differences include one host V→target S false negative.

PTQ changes selected full-pipeline host recall by −0.25 pp and F1 by −0.56 pp
relative to float. QAT was not run. Validation loses two V classifications after
PTQ; the small validation group limits interpretation.

At real 200 Hz with one-sample UART pacing, 30 seconds of record 200 gave 41
replies and **640.66 ms median / 640.93 ms p95 R-to-observed-prediction latency**.
This is relative to the scheduled detected-R sample and includes USB/host polling.
The 635 ms collection bound, 0.503 ms preprocessing, 0.088 ms inference, and UART
observation are distinct. Direct-window round trips are saved separately.

## Quality, LED and remaining scope

SQI keeps flatline/saturation and adds loss, HF second difference, baseline
shift, step and repeated-sample features. Validation-only thresholds reject no
validation V. C/Python masks match on all 55,106 validation/test reference
windows. Clean reference rejections: 245 N, two S, one V and four B. That V is
record 105/sample 338254, baseline-shift rule; detector-centered V rejection is
zero. Continuous CM33 basic blocks also work without peaks: five seconds of zero
input produced three timestamped flatline/loss intervals and no fictitious beats.

Stress tests use existing NSTDB bw/em/ma at 24/12/6/0/−6 dB, plus synthetic
flatline/saturation/dropout/baseline steps. Event CSV preserves source indices,
noise offsets, predictions, reasons and features for threshold reconstruction.
These are controlled-corruption labels, not expert clinical usability labels.
Rules catch the tested flatline/saturation/dropout but miss much baseline and
electrode noise. At 0 dB muscle noise, selected V recall is 43.3% versus original
60.4% on the same 270-V subset. Noise robustness has not uniformly improved.
No target analog recordings were validated. Class ambiguity remains separate
from quality; score gaps are uncalibrated and never reject a window.

The existing nonblocking LED logic was preserved. LED1/P10[7] SWD output readback
showed 35 active transitions and all 98 idle observations low (median polling
64 ms). This verifies GPIO drive, **not optical observation**. Normal selected
streaming firmware was restored and passed a final replay with zero UART errors.

Selected checkpoint, provenance and compact results: `research/beat_classifier/artifacts/v2/`.
Embedded exports: `firmware/proj_cm55/generated/selected_u55/` and `selected_int8/`.
Full runs, waveforms, error panels, `report.html`, `legacy_report.html`, and
CSV/JSON exports: `results/next-v2-20261119/`.
Event JSON/CSV reproduce metrics; resume preserves completed records; old
aggregate reports remain readable. Local script/DOM tests pass; visual browser
QA is pending because the in-app browser blocks file URLs. No workaround was used.

Original local edits remain preserved on `develop/ecg-u55-v2`; no release/push
was performed. Before release: review S/noise regressions, establish an independent
person cohort, set acceptance criteria for near-tie INT8 outputs, and complete
external browser/optical checks. Energy/analog validation needs additional
measurements. Shorter post-R windows and morphology/template features were not
adopted and require separate experiments.
