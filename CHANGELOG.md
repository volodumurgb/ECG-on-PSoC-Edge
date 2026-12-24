# Change history

Compiled from the commits of the former `ECG-on-PSoC-Edge` repository, work logs and reports in the project folders. Newest first.

## 2026-12-08 — repository reorganization

- One Git repository at the project root instead of the nested `ECG-on-PSoC-Edge`.
- New structure: `ecg/` (formerly `output/ECG-on-PSoC-Edge`), `ppg/` (formerly `ppg_psoc_edge`), `gui/` (formerly `test_gui`), `data/` for all PhysioNet databases, `ecg/results/` (formerly `output/ecg-runs`) for run outputs.
- Relative paths in the code, firmware Makefiles and documentation were updated for the new structure.
- Obsolete parts were moved to a local archive outside the repository (`archive-2026-12-08`): `legacy_ecg`, the root `arrhythmia_demo`, `ecg_dataset_test`, the third-party `benchmark-qrs-detectors` (only its MIT-BIH database was kept), `output/arrhythmia_demo_2026-10-22`, `output/edge_runtime_optimization_2026-10-22`, `output/ecg_uart_input`, `PROJECT_CONTEXT.md`, and the obsolete ECG documents (`REPORT.uk.md`, `REPRODUCE.md`, `LOCAL_REPOSITORY_AUDIT.md`, `NEXT_VERSION_WORK_LOG.md`), whose content is summarized below.

## 2026-11-26 — PPG and the board test program

- **PPG detector** (`ppg/`): a streaming port of MSPTDfast v2 on CM33, built with `PPG_MODE=1` alongside ECG. Selected after a review of sources (including B-Secur). On held-out subjects of the PTT database (green sensor, finger) the median F1 is 98.8–99.9%; during walking, individual records drop to 59%; on the wrist database during exercise the detector does not work. Iterations: a 3-second window hop, a heart rate regularity gate (threshold 0.875), `-ffp-contract=off` for identical results on the board and the PC.
- **GUI** (`gui/`): sends MIT-BIH, PTT and wrist records to the board over UART, shows the responses live, computes F1, offers to reflash the board for ECG or PPG, and has a simulator plus session recording and playback. 20 tests that need no board. Checked on the board (COM3): MIT-BIH records 100 and 200, PTT s1_sit and s1_walk.

## 2026-11-19 — ECG v2: Ethos-U55, signal quality assessment (commits `512bcda`, `bb39cf8`)

- INT8 model on the Arm Ethos-U55 NPU: median inference 88 µs (CPU float — 3,962 µs, CPU INT8 — 728 µs). MaxPool was replaced with an equivalent Conv2D so that all operators run on the NPU.
- Signal quality assessment (SQI) rejects noisy windows; the thresholds were tuned on the MIT-BIH NST noise database.
- 11 reproducible training experiments; the model was selected on validation only: `8k-shift24-20261120` (7,984 parameters).
- On the 21 MIT-BIH test records: V F1 86.78% (was 79.60%), false V per hour 66.37 (was 125.99).
- Board: all 21 records for the baseline variant matched the 47,782 classifications on the PC; the selected variant was checked on 4 full records (99.81% class agreement).
- HTML report, CSV/JSON exports, batch replay to the board that can resume after an interruption.

## 2026-11-11 — compact ECG classifier (commits `a9322d0`, `c9b3581`)

- Beta baseline firmware `v0.1.0-beta.1`: Pan-Tompkins on CM33, RR/RMSSD, an "R-peak present/absent" CNN on CM55, 200 Hz UART.
- Compact CNN with 7,984 parameters, classes N/S/V/B and a Hamilton-style R-peak detector; the input is a 256-sample window and two channels with the previous RR. On 21 records: accuracy 79.54%, macro-F1 0.568.

## 2026-10-22 — first beat classification and runtime optimization

- Three-class N/S/V model (`ecg/arrhythmia_demo`), trained from scratch on MIT-BIH with records split by person: accuracy 93.38%, macro-F1 0.695 (class S is weak). Exported to ONNX and DEEPCRAFT C.
- Comparison of runtimes for the CNN on CM55 (TFLM, DEEPCRAFT and others): `ecg/firmware/optimization/`.
- The existing firmware was checked on three MIT-BIH records.

## Before October 2026 — first algorithms

- Pan-Tompkins in C, HRV calculation (RMSSD, SDNN), an Edge version of the detector without dynamic memory.
- The first "R-peak present/absent" CNN, a PC → microcontroller pipeline over UART.
- Comparison tables of QRS algorithms and a third-party benchmark of detectors on PhysioNet databases.
