# ECG and PPG on PSoC Edge

Heartbeat detection in ECG and PPG signals on the **Infineon PSoC Edge E84 AI Kit (`KIT_PSE84_AI`)**.

- **ECG:** a Hamilton-style R-peak detector on the CM33 core, RR/RMSSD, signal quality assessment, and a neural network (1D CNN, 7,984 parameters) that runs on the Arm Ethos-U55 NPU and assigns each beat to class N, S, V or B.
- **PPG:** a streaming pulse detector (a port of MSPTDfast v2) on CM33. Enabled by a separate firmware build.

Both algorithms are written in C and work the same way on the board and on a PC. On a PC they can be run and evaluated without the board. The `gui` program sends the board recordings from open databases, shows its responses live and compares them with the annotations.

This is a research prototype and is not intended for medical use.

## Structure

```
ScienceProject/
├── run_pipeline.ps1          runs both algorithms on the PC with one command
├── requirements.txt          one Python environment for the whole project
├── CHANGELOG.md              change history
├── data/                     PhysioNet databases (downloaded, not in Git)
├── ecg/                      ECG
│   ├── firmware/             board firmware (ModusToolbox): CM33 + CM55/Ethos-U55, also the PPG mode
│   │   └── proj_cm55/generated/   generated C models and weights for the board
│   ├── research/
│   │   ├── beat_classifier/  neural network: data preparation, training, export, evaluation, replay, reports
│   │   │   ├── artifacts/v2/ selected weights selected.pth, quality thresholds, measurements
│   │   │   └── data/         prepared arrays (only test.npz and manifest.json are in Git)
│   │   └── qrs/              the same C R-peak detector, run on the PC
│   ├── arrhythmia_demo/      early three-class model; its manifest defines the record split
│   ├── docs/                 results, Ethos-U55, exact reproduction commands
│   └── results/              run outputs (not in Git)
├── ppg/                      PPG
│   ├── src/                  the ppg_beat.c detector (C99)
│   ├── firmware/             wrapper for CM33
│   ├── host/                 runs the detector on the PC
│   ├── analysis/             database download, evaluation, plots, replay to the board
│   ├── tests/  results/  docs/
└── gui/                      board test program
    └── firmware/             prebuilt firmware ecg.hex and ppg.hex
```

Do not rename `ecg`, `ppg`, `gui` and `data`: they refer to each other by relative paths.

## Installation

You need Windows, PowerShell, **Python 3.14** and **GCC on PATH** (tested with MSYS2 UCRT64): both detectors are compiled from the same C files as the firmware. Run the commands from the project root.

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Then download the databases: [data/README.md](data/README.md).

## 1. Running both algorithms (no board)

```powershell
./run_pipeline.ps1          # quick: ECG record 200, PPG test subjects
./run_pipeline.ps1 -Full    # ECG all 21 test records, PPG all subjects and comparison detectors
```

The results go to `results/<date-time>/`:

- `ecg/report.html` — interactive report: ECG, detected peaks, beat classes, errors, signal quality, metrics. Opens in a browser without a server.
- `ppg/TABLES.md` and plots — F1 by channel, activity and motion, heart rate error.

## 2. ECG neural network

| What | Where |
|---|---|
| Architecture | `ecg/research/beat_classifier/model.py` |
| Selected weights (PyTorch) | `ecg/research/beat_classifier/artifacts/v2/selected.pth` |
| Weights for the board (INT8, Ethos-U55) | `ecg/firmware/proj_cm55/generated/selected_u55/` |
| Data preparation and training | `prepare.py`, `experiment.py` |
| Export and quantization | `export.py`, `u55.py`; [ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md) |

Input: 256 ECG samples (200 Hz) around the R-peak and two channels with the previous RR interval. Output: classes N, S, V, B. To retrain the selected model (from the `ecg/` folder):

```powershell
../.venv/Scripts/python research/beat_classifier/prepare.py --data-dir ../data/mit-bih-arrhythmia
../.venv/Scripts/python research/beat_classifier/experiment.py --architecture 8k --seed 20261120 --shift 24 --epochs 32 --output results/retrain-selected
```

Conversion for the NPU needs a separate Python 3.12 environment with Infineon ML Core Tools ([ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md)).

## 3. Firmware

Prebuilt images are in `gui/firmware/` (`ecg.hex` and `ppg.hex`). The GUI flashes the one it needs. Building from source requires ModusToolbox 3.9, GCC Arm 14.2.1 and KitProg3. In the ModusToolbox shell:

```sh
make -C ecg/firmware getlibs
# ECG (the selected variant on Ethos-U55)
make -C ecg/firmware -j8 build NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
# PPG (delete ecg/firmware/proj_cm33_ns/build before switching modes)
make -C ecg/firmware -j8 build PPG_MODE=1 CONFIG=Release
```

Replace `build` with `program` to flash the board. UART protocol and details: [ecg/README.md](ecg/README.md), [ppg/docs/INTEGRATION.md](ppg/docs/INTEGRATION.md).

## 4. Testing on the board (GUI)

```powershell
.venv/Scripts/python gui/app.py
```

Select the board port (or **Simulator** if you have no board) → **Connect** → a database and records → **Start**. ECG and PPG need different firmware; the program offers to install the right one. Details: [gui/README.md](gui/README.md).

## Tests

No board needed.

```powershell
Set-Location ecg; ../.venv/Scripts/python -m unittest discover -s research/beat_classifier -p test_pipeline.py; Set-Location ..
Set-Location ppg; ../.venv/Scripts/python -m unittest discover -s tests; Set-Location ..
Set-Location gui; ../.venv/Scripts/python -m unittest test_gui; Set-Location ..
```

## Results

| Signal | Result | Conditions |
|---|---|---|
| ECG, beat detection | F1 99.55% | 21 MIT-BIH records, on the board |
| ECG, ventricular beats (V) | F1 86.78% | the same 21 records, on the PC; on the board this model was checked on 4 |
| ECG, inference on Ethos-U55 | median 88 µs | on the board |
| PPG, beat detection | median F1 98.8–99.9% | green sensor on the finger, 11 people; individual walking records drop to 59% |

The ECG records were used during development, so this is not an independent evaluation. Class S is recognized poorly. A live optical PPG sensor has not been tested, and the detector does not work on the wrist during exercise.

## Documentation

| Document | Contents |
|---|---|
| [ecg/README.md](ecg/README.md) | ECG: data, evaluation, build, replay, limitations |
| [ecg/docs/NEXT_VERSION_RESULTS.md](ecg/docs/NEXT_VERSION_RESULTS.md) | Full ECG results |
| [ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md) | Exact commands for training, export, replay and analytics |
| [ecg/docs/ETHOS_U55_FEASIBILITY.md](ecg/docs/ETHOS_U55_FEASIBILITY.md) | Ethos-U55: operators, conversion, profiling |
| [ecg/firmware/ECG_PIPELINE.md](ecg/firmware/ECG_PIPELINE.md) | UART format and data flow in the firmware |
| [ecg/docs/SOURCES.md](ecg/docs/SOURCES.md) | Data provenance and limits of use |
| [ppg/README.md](ppg/README.md), [ppg/docs/](ppg/docs/) | PPG: source review, algorithm, integration, results |
| [gui/README.md](gui/README.md) | Board test program |
| [data/README.md](data/README.md) | Databases and how to download them |
| [CHANGELOG.md](CHANGELOG.md) | Change history |
