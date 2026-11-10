# ECG on PSoC Edge

Pan–Tompkins has been successfully ported to the Infineon PSoC Edge E84 AI Kit. The firmware accepts a 200 Hz single-lead ECG stream over USB UART, detects R peaks and computes RR-based RMSSD on Cortex-M33, and runs a 1D CNN on Cortex-M55 using DEEPCRAFT Studio-generated CPU code. The beta firmware uses the CNN to verify R-peak presence. A separate MIT-BIH research model classifies normal beats and supraventricular and ventricular ectopic beats on a PC.

## Compact model branch

The compact pipeline adds single-beat N/S/V/B classification and a
Hamilton-inspired QRS option. See the [bench report](docs/REPORT.uk.md),
[reproduction guide](docs/REPRODUCE.md), and [confusion matrix](docs/beat-classifier.png).

## Baseline beta v0.1.0-beta.1

| Directory | Purpose |
|---|---|
| firmware | ModusToolbox projects for CM33 secure boot, CM33 QRS/HRV and CM55 inference, plus UART tooling and model exporters |
| arrhythmia_demo | Existing three-class 1D CNN, weights, exports, held-out evaluation and host demo |
| docs | Project scope and reproducibility notes |

Use ModusToolbox 3.9 with GCC Arm 14.2.1 and Python with the packages in
`requirements.txt`. Install KitProg3 drivers and connect the KIT_PSE84_AI
debug USB port. Use the installed ModusToolbox shell, or add
`$env:USERPROFILE/ModusToolbox/tools_3.9/modus-shell/bin` to PATH in PowerShell.

```powershell
python -m pip install -r requirements.txt
Set-Location firmware
make getlibs
make -j8 build NN_RUNTIME=deepcraft CONFIG=Release
make -j8 program NN_RUNTIME=deepcraft CONFIG=Release
python auto_test_pipeline.py --port COM3 --require-cnn
```

A live replay accepts headerless signed int16 little-endian samples at 200 Hz.
Select the KitProg3 COM port shown by `python -m serial.tools.list_ports`.
See the [UART and IPC notes](firmware/ECG_PIPELINE.md) and
[measured firmware baseline](firmware/optimization/BENCHMARK_REPORT.md).

For a host demo, download [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/)
as WFDB files and run from the repository root:

```powershell
python arrhythmia_demo/predict.py --data-dir D:/path/to/mitdb --record 200 --limit 20
```

The host demo centers windows using reference annotations. Its held-out
evaluation is in [evaluation.json](arrhythmia_demo/artifacts/evaluation.json).
The project is a research prototype for bench replay and has no clinical
validation. See [sources and scope](docs/SOURCES.md).
