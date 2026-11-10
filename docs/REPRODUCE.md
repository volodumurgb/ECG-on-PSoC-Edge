# Reproducing the compact ECG pipeline

The `feature/compact-ecg` branch adds a 7,984-parameter 1D CNN and a
Hamilton-inspired fixed-point QRS detector. The compact runtime uses a
single MLII waveform sampled at 200 Hz and a causal RR context. The CNN
receives 256 waveform samples around the detected R peak and two channels
encoding the prior RR interval. It waits for 127 samples after the R peak.

## Build and replay on the board

Install the prerequisites from the root README, run `make getlibs` once
from `firmware`, and use a ModusToolbox shell. The generated C and
checkpoint are included.

```powershell
Set-Location firmware
make -j8 program NN_RUNTIME=compact QRS_DETECTOR=hamilton CONFIG=Release
Set-Location ..
python research/beat_classifier/replay.py --port COM3 --data-dir D:/path/to/mitdb --record 200 --seconds 90 --detector hamilton
```

Reset the board between records so the sample index and detector history
start at zero. `QRS_DETECTOR=pan-tompkins` selects the original detector.
`NN_RUNTIME=deepcraft` selects the original binary CNN. The compact
streaming runtime consumes samples as they arrive and returns
`HRV:<rmssd_samples>`, `PEAK:<sample_index>`, and
`BEAT:<sample_index>,<class_id>` on UART. Multiply RMSSD samples by 5 for
milliseconds. `ERR:<code>` indicates a transport or inference fault.

| ID | Class | MIT-BIH annotations |
|---|---|---|
| 0 | N, non-ectopic group | N, e, j |
| 1 | S, supraventricular ectopic | A, a, J, S |
| 2 | V, ventricular ectopic | V, E |
| 3 | B, bundle branch block morphology | L, R |
| 4 | Unusable window | Constant or at least four saturated int16 samples |

The unusable-window checks catch flat and saturated input. They provide
limited coverage of motion and electrode artifacts. The trained model
predicts one of four classes for other waveforms and does not provide a
diagnostic probability. Class B is exploratory given the measured recall.
The Hamilton-inspired detector has its own RMSSD state. It resets the
history following intervals longer than 2.5 seconds.

## Recreate training and export

The MIT-BIH files and derived arrays are downloaded or generated locally.
Download records with `--download` if they are unavailable. The evaluation
uses 21 patient-held-out records and groups records 201 and 202 together.
The final four-class experiment uses a different validation partition
from the earlier three-class demo. The model checkpoint was selected by
validation macro-F1. Test figures reflect an exploratory development
cycle that included a fusion-beat trial on the same test records.

```powershell
python research/beat_classifier/prepare.py --data-dir D:/path/to/mitdb --download
python research/beat_classifier/train.py --epochs 32 --threads 4
python research/beat_classifier/export.py --converter-python C:/path/to/converter/python.exe
python research/beat_classifier/evaluate.py --data-dir D:/path/to/mitdb
```

For export, use DEEPCRAFT Studio 5.14's `imc` and a separate Python
environment with TensorFlow and `tf_keras`. Pass `--imc` for a non-default
installation. The Keras export uses a static `[1,256,3]` input and the ONNX
export uses `[1,3,256]`. Both produce four logits. Normalization is a
population Z-score of the waveform. The two RR features are clipped ratios
derived from the most recent RR and its causal moving average.

For noise stress, obtain `bw`, `em`, and `ma` WFDB files from PhysioNet's
MIT-BIH Noise Stress Test Database and add `--noise-dir D:/path/to/nstdb`
to the evaluation command. The harness adds each noise signal separately at
12 dB RMS SNR to four held-out recordings. Results are specific to those
clips and noise levels.

## Profile on the board and PC

```powershell
Set-Location firmware
make -j8 program NN_RUNTIME=compact ECG_BENCHMARK=1 CONFIG=Release
Set-Location ..
python research/beat_classifier/benchmark.py --port COM3
```

The benchmark needs the local test arrays and GCC on PATH for the PC
build. It compares 256 identical inputs on the PC, PSoC and PyTorch.
The MCU reports independent timings for preprocessing and inference
using the 8 MHz IMO timer. UART round-trip is a separate measurement.
CM55 peak RAM is the sum of allocated static sections and observed
heap and stack high-water measurements. To restore streaming, build
and program again with `ECG_BENCHMARK=0`.

The working directories are `firmware/proj_cm33_ns/qrs` for the detectors,
`firmware/proj_cm55/runtime/compact` for C input handling,
`firmware/proj_cm55/generated/compact` for the model, and `research` for
training, evaluation, and the UART replay tool.

[PhysioNet MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) ·
[Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) ·
[Infineon kit guide](https://documentation.infineon.com/psocedge/docs/cci1762693051052)
