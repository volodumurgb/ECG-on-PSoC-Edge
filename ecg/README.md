# ECG on PSoC Edge

Single-channel ECG on a PC and the **Infineon PSoC Edge E84 AI Kit (`KIT_PSE84_AI`)**: a Hamilton-inspired R-peak detector, RR/RMSSD, a CNN with 7,984 parameters, signal quality assessment and INT8 inference on the **Arm Ethos-U55**. The board is not needed for offline evaluation or for creating the HTML report.

## Project contents

| Folder | Purpose |
|---|---|
| `firmware/` | CM33/CM55 projects, BSP, UART, detectors, runtime and ready-made C models |
| `research/beat_classifier/` | Data preparation, training, evaluation, replay, SQI and analytics |
| `research/beat_classifier/artifacts/v2/` | Selected weights `selected.pth`, quality thresholds, measurements, versions and checksums |
| `research/qrs/` | Runs the same C detector on the PC |
| `docs/` | Reports, limitations and reproduction commands |
| `arrhythmia_demo/` | Historical three-class model; its `data/manifest.json` (the train/validation/test record split) is needed by `prepare.py` |
| `results/` | Outputs of pipeline runs, replays and experiments (local, not in Git) |

The weights and required exports are included: you do not need to repeat training or conversion to run the project. Old models are kept to reproduce the comparisons. Raw MIT-BIH data, ModusToolbox libraries, large results and Python environments are not in Git.

## 1. Download and environment

PowerShell, all commands from this folder (`ecg/`).

```powershell
py -3.14 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r research/beat_classifier/artifacts/v2/requirements-research.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
```

The tested research environment is Python 3.14.6; package versions are pinned in the requirements file above. The root `requirements.txt` specifies wider ranges, which do not guarantee numerically identical results. Conversion uses a separate environment with Python 3.12 and Infineon ML Core Tools: see [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## 2. Data and model input

You need the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) in WFDB format: `.dat`, `.hea`, `.atr`. The database is located in `../data/mit-bih-arrhythmia` (how to download it: [data/README.md](../data/README.md)); evaluation does not download anything automatically. `$data` must point directly to the folder that contains `200.dat` and the other files.

```powershell
$data = '../data/mit-bih-arrhythmia'
$run = 'results/my-selected-run'
$checkpoint = 'research/beat_classifier/artifacts/v2/selected.pth'
$quality = 'research/beat_classifier/artifacts/v2/quality_config.json'
```

For training, prepare the arrays first. If the WFDB files are missing, add `--download` to fetch the required records:

```powershell
& $py research/beat_classifier/prepare.py --data-dir $data
```

MLII is resampled from 360 to 200 Hz; the scale is 1024 counts/mV. Window: 128 samples before the R-peak, the peak itself and 127 after it, 256 in total. CNN input: the normalized ECG and two features of the previous RR; there is only one physical lead. Output order is `N/S/V/B`; MIT-BIH symbols: `N,e,j` → N; `A,a,J,S` → S; `V,E` → V; `L,R` → B. B is our own experimental morphology group. Other symbols are not arbitrarily counted as N.

## 3. Evaluation on the PC and HTML

The `hamilton` mode requires **GCC on PATH**; on Windows it was tested with MSYS2 UCRT64. The script compiles the C detector from `firmware/`. The `reference` mode uses reference peaks and does not need GCC.

```powershell
# One full record; $run must be a new folder.
& $py research/beat_classifier/pipeline.py --data-dir $data --records 200 --checkpoint $checkpoint --quality $quality --mode hamilton --waveforms --output $run
& $py research/beat_classifier/validate_run.py --run $run --require-complete
& $py research/beat_classifier/analytics.py --run $run --output "$run/report.html"
```

Open `report.html` in a browser: no server or internet connection is needed. A `report_exports/` folder with CSV/JSON is created next to it. The report shows the ECG, peaks, V errors, quality and metrics. Without `--waveforms` the summaries are available, but there is no overlay on the ECG. For all 21 historical test records, remove `--records 200`. After an interruption, repeat the command with the same arguments and folder and add `--resume`.

This is the **float model on the PC**. INT8 and hardware measurements are separate experiments; their commands are in [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## 4. Build and board

You need ModusToolbox 3.9, GCC Arm 14.2.1, KitProg3 drivers and `make` from the ModusToolbox shell on PATH. Connect the board's debug USB and check the actual COM port.

```powershell
& $py -m serial.tools.list_ports
make -C firmware getlibs
make -C firmware -j8 build NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
make -C firmware -j8 program NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
& $py research/beat_classifier/replay_database.py --port COM3 --data-dir $data --records 200 --speed 20 --waveforms --output results/board-selected-200
```

Substitute your own port. Do not flash the board during a replay. Batch replay resets the detector state between records, saves progress after each record and supports `--resume`. `--speed 20` is an accelerated laboratory replay, not a real-time latency measurement. After cleaning `build/`, repeat the build and flashing: replay uses the ELF to check the configuration and reset the board.

**Specify the flags shown above:** without them `make` may select a historical runtime. `compact` is the original float CNN on CM55; `compact_int8` is the CPU INT8 control; `compact_u55` with `selected_u55` is the selected variant on the NPU. The UART input is signed int16 little-endian, 200 Hz. The LED indicates active reception and turns off when idle. UART format and compatible quality extensions: [ECG_PIPELINE.md](firmware/ECG_PIPELINE.md) and [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## Results and limitations

On the same 21 historical test records the offline pipeline achieved:

| Variant | V precision | V recall | V F1 | False V/h |
|---|---:|---:|---:|---:|
| Original float model | 69.29% | 93.50% | 79.60% | 125.99 |
| Selected INT8 model with SQI | 81.05% | 93.38% | 86.78% | 66.37 |

The selected variant accepts 99.44% of windows. This is a historical comparison, not a new independent clinical evaluation. There are trade-offs: lower scores for S and for some strong noises. On the board, the median inference time of the selected U55 model is 88 µs; waiting for future samples takes 635 ms, and the measured median time until a response is available is about 640.66 ms. Energy was not measured.

All 21 full records were checked on the board for the original compact variant. For the selected variant there are hardware checks of four records; a full hardware test of all 21 is not claimed for it. Bit-exact INT8 identity in all cases has not been established.

- [Full summary of the next version](docs/NEXT_VERSION_RESULTS.md)
- [Ethos-U55: compatibility, operators, conversion, profiling](docs/ETHOS_U55_FEASIBILITY.md)
- [Training, export, replay and analytics: exact commands](docs/REPRODUCE_V2.md)
- [Project change history](../CHANGELOG.md)

## Checks and local files

```powershell
& $py -m unittest discover -s research/beat_classifier -p test_pipeline.py -v
```

Large run outputs are stored in `results/` (they do not go into Git). The local `mtb_shared/` and `firmware/libs/` are build libraries. `firmware/**/build/` and `__pycache__/` are reproducible build products and caches. `research/beat_classifier/data/` contains prepared training arrays; `../data/nstdb/` holds the noise test data. These are not random junk. Do not delete `firmware/proj_cm55/generated/`: it contains the required C models and weights.

A research prototype for laboratory experiments, with no confirmed medical suitability. [Data provenance and limits of use](docs/SOURCES.md). The license terms of third-party components and datasets remain in force.
