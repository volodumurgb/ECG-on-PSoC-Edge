# PPG beat detection: research log

All pages accessed 2026-11-26. Pages were read through an automated fetch tool; long pages were truncated, and facts marked † came from the tool's summary of the truncated part rather than verbatim text. Check those against the original before citing them.

## B-Secur

| Source | What it shows | Evidence type |
|---|---|---|
| [ECG + PPG, the new Gold Standard](https://www.b-secur.com/blog/ecg-ppg-the-new-gold-standard/) (2025-05-14) | Argues for adding ECG to PPG wearables; says PPG accuracy is limited by movement artefacts and cannot determine arrhythmia type. Cites two FDA 510(k) clearances for its **ECG** software (K200884, K233755). | Vendor statement |
| [B-Secur and CSEM partnership](https://finance.yahoo.com/healthcare/articles/b-secur-csem-partner-bring-120000743.html) (Business Wire, 2026-07-28) | PPG capability comes from CSEM (licensable algorithms); B-Secur brings ECG algorithms. No PPG method, numbers, MCUs or licence terms. | Press release |
| [Home](https://www.b-secur.com/), [Solutions/HeartKey](https://www.b-secur.com/heartkey/), [Publications p.1](https://www.b-secur.com/publications), [ECG test system](https://www.b-secur.com/ecg-test-system/) | Products and listed evidence concern ECG / bioimpedance. | Vendor pages |
| [FDA clearance announcement](https://www.businesswire.com/news/home/20210204005440/en/B-Secur-Receives-FDA-Regulatory-Clearance-For-Its-HeartKey-EKGECG-Technology) (search snippet only) | Clearance covers ECG signal conditioning, heart rate and arrhythmia analysis. | Press release |

**Finding:** in the pages reviewed, no public B-Secur PPG algorithm, SDK, licence or PPG validation data was found. Publications pages 2-3, the blog index and `heartkey.cloud` were not read; `/resources/` returned 404. So B-Secur material could not supply an implementable candidate. Obtaining their (or CSEM's) PPG software would need a commercial contact. Vendor ECG claims say nothing about this implementation.

A CSEM optical heart-rate library that fuses PPG with accelerometer activity classification appeared in a [search result](https://yoda.csem.ch/server/api/core/bitstreams/a7f38284-18fe-4095-94da-d7460a17168b/content) (snippet only, undated, not read).

## Independent literature

1. P. H. Charlton et al., *Detecting beats in the photoplethysmogram: benchmarking open-source algorithms*, Physiol. Meas. 43, 085007 (2022). [PMC9393905](https://pmc.ncbi.nlm.nih.gov/articles/PMC9393905/). 15 detectors, 8 datasets, ECG reference, ±150 ms. MSPTD and qppg best, with complementary strengths. Exercise F1 55-91 %.

| Median F1 % (Table 3) | MSPTD | qppg | range of all 15 |
|---|---|---|---|
| BIDMC | 99.7 | 99.6 | 93.4-99.7 |
| MIMIC PERform testing | 97.5 | 96.9 | 59.0-97.5 |
| PPG-DaLiA sitting | 95.1 | 95.1 | 63.1-95.5 |
| PPG-DaLiA walking | 72.1 | 76.9 | not extracted |
| PPG-DaLiA cycling | 87.1 | 90.6 | 33.6-90.6 |

2. P. H. Charlton et al., *The MSPTDfast photoplethysmography beat detection algorithm*, Physiol. Meas. 46, 035002 (2025). [PMC11894679](https://pmc.ncbi.nlm.nih.gov/articles/PMC11894679/). 20 Hz downsampling, 6 s windows, scales only down to 30 bpm. † MIMIC PERform testing F1 96.8 (MSPTD 96.8, qppgfast 95.9); WESAD 84.6 (82.9); execution time about 1/3 to 1/20 of MSPTD (MATLAB on a laptop, not an MCU); MIT licence.
3. Reference code: [msptdfastv2_beat_detector.m](https://github.com/peterhcharlton/ppg-beats/blob/main/source/msptdfastv2_beat_detector.m), MIT.
4. M. Elgendi et al., PLoS ONE 8, e76585 (2013). [PMC3805543](https://pmc.ncbi.nlm.nih.gov/articles/PMC3805543). Two moving averages (111 ms, 667 ms) with offset 0.02 on the squared, clipped 0.5-8 Hz signal. Abstract: Se 99.84 %, +P 99.89 % on 40 subjects (±50 ms; fingertip, tropical conditions); the paper's conclusion states these swapped†.
5. qppg ([source](https://www.physionet.org/content/pcst/1.0.0/Tools/PPG_Tools/qppg.m), after Zong's slope-sum detector): the file header states GPL v2 or later (search result).
6. Independent Python ports used as comparators: `neurokit2` 0.2.13 (`charlton`, `elgendi`). Its MSPTDfast refinement tolerance (±1 sample at 100 Hz) differs from the MATLAB code (±5), and its Elgendi adds a 0.3 s minimum spacing.

Not reviewed in depth: AMPD, ABD, HeartPy individually; deep-learning detectors; accelerometer-based motion-artefact cancellation (TROIKA-type methods).

## Comparison against project constraints

| | MSPTDfast v2 | qppg | Elgendi |
|---|---|---|---|
| Published accuracy | Best group in a multi-dataset benchmark† | Best group (MSPTD benchmark) | Lower group than MSPTD/qppg overall |
| Tuning | Essentially none (30 bpm limit) | Several thresholds, learning phase | 3 parameters |
| MCU cost | Window of 121 points x ≤19 scales | Streaming, very cheap | Streaming, very cheap |
| Latency (design estimate for the last two) | Window hop (seconds) | Sub-second | Below 1 s |
| Licence | MIT | GPL | Paper (CC BY); implement freely |

## Selection

**MSPTDfast v2.** It combines top published accuracy, a permissive licence, no amplitude thresholds (raw PPG units are uncalibrated) and a tiny footprint on CM33. Its cost is latency of a few seconds, acceptable for heart-rate monitoring but not for beat-synchronous control. qppg was rejected mainly for the GPL obligation on firmware; Elgendi was kept as a comparator.

## Data and hardware

- Test data: [Pulse Transit Time PPG v1.1.0](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/), DOI 10.13026/jpan-6n92, ODbL 1.0. 22 healthy subjects, sit/walk/run, MAX30101 finger PPG at 500 Hz, ECG with automatically detected and manually verified R peaks. The page's two sections disagree on whether channels 1/4 or 2/5 are red or infrared; channels 3/6 are green in both (3 distal, 6 proximal).
- Not used: BIDMC, CapnoBase, PPG-DaLiA. [Wrist PPG During Exercise v1.0.0](https://physionet.org/content/wrist/1.0.0/) was added later as a frozen-settings test (see RESULTS.md).
- `KIT_PSE84_AI`: web searches of the [product brief](https://www.infineon.com/assets/row/public/documents/30/45/infineon-psoc-edge-e84-ai-kit-product-brief.pdf) and board documentation listed no optical/PPG sensor (not verified against the bill of materials). Live acquisition needs an external AFE (for example MAX30101 over I2C).
