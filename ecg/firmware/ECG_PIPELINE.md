# ECG: CM33 Hamilton → IPC → CM55 CNN → UART

Integrated project: this folder (`ecg/firmware`), KIT_PSE84_AI.
The original `PanTompkins.c/.h`, the CNN weights and the
`pc_to_mcu_pipeline.py` transport were not changed. The `ECGNet` class was copied verbatim
from the original project's `pipeline.py` (not in this repository) without running its benchmark.

## Running in PowerShell

Installed dependencies: Python with PyTorch, ONNX, ONNX Runtime, pyserial, pandas.
For conversion, a separate `.model-converter` environment was created with Python 3.12.15
and onnx2tf 2.6.9; the run script creates it automatically if it is missing
(by hand: [optimization/README.md](optimization/README.md#conversion-environment)).

Run all commands from the `ecg/firmware` folder.

```powershell
.\run_pipeline.ps1 -Port COM3
```

This command exports and checks the model, downloads the pinned dependencies,
builds all cores, flashes and verifies the image, restarts the board and runs
a 90-second UART/HRV/CNN test. A nonzero exit code means FAIL.

If the model has already been exported:

```powershell
.\run_pipeline.ps1 -Port COM3 -SkipExport
```

Individual commands:

```powershell
python export_model.py --onnx-only
python export_model.py --conversion-python .model-converter\Scripts\python.exe
python auto_test_pipeline.py --port COM3 --require-cnn
```

Run the separate UART test after restarting the MCU: `ecg_qrs_init()` is called
once at boot, and the detector state is kept between packets.
The automatic `run_pipeline.ps1` performs the restart through the programmer.

For a normal stream and CSV, use the unchanged transport:

```powershell
python pc_to_mcu_pipeline.py --port COM3 --input ecg_200hz_int16_le.bin --sample-rate 200 --chunk-samples 256
```

The file must contain signed int16 LE without headers, already sampled at
200 Hz. A MIT-BIH record with the original 360 Hz must be resampled before transmission;
changing only the UART sending speed does not convert the signal's sampling rate.
After Ctrl+C the transport saves `edge_hrv_results.csv` with an atomic replace.

## Scaling and units

Input of the fallback Pan-Tompkins (`QRS_DETECTOR=pan-tompkins`): a constant factor `raw / 64`, calculated for a signed
16-bit stream and the algorithm's 10-bit range. The resulting range of
−512…511 leaves headroom for the LP filter with a gain of 36. The division is done
in int32 and does not use the implementation-defined shift of negative numbers.
The scaling does not change between packets. The C algorithm itself was not edited.

Without the ADC factor, millivolts cannot be determined from the int16 type. This adapter
sets bounded numeric units for the filters, not a physical calibration.
If the real ADC has a different signed resolution, change `ECG_ADC_BITS` in
`shared/ecg_config.h`; this is an input configuration, not a change to the algorithm.

The existing `PT_get_HRV_RMSSD_output()` returns RMSSD in **samples**.
`HRV:20` at 200 Hz corresponds to 100 ms. This raw value is what is sent over UART.
Initial zeros are allowed: RMSSD is updated after 32 RR differences have accumulated.

## CNN and IPC

For each positive `delay`, the R index `sample_index-delay` is used.
The CNN receives 256 original ADC samples `[R-128, R+128)`, as in the training
dataset. If the right half is not available yet, the request waits for the next samples.
A constant positive ADC sensitivity and a baseline offset are removed by the Z-score;
the variance with divisor N and the epsilon of 1e-8 match `generate_dataset.py`.
The model was checked in float32. The architecture and weights are unchanged.
The existing class includes a sigmoid: a result >0.5 means class 1 (R-peak present).
This is the model's current binary classification, not a new arrhythmia classifier.

The single active window is stored in CM33 `.cy_sharedmem`;
the generated BSP makes this region non-cacheable on CM55. `MTB_IPC_CHAN_1`
is used, while the BSP/SRF uses `MTB_IPC_CHAN_0`.
CM33 does not overwrite the active window until CM55 releases the hardware IPC lock.
The queue is also serviced between UART packets. The CM55 response timeout is 2 s;
when it expires the CNN stops, while the peak detector/HRV keeps running.
Errors are sent as `ERR:<code>\r\n`, CNN results as `CNN:0/1\r\n`.

## ML Configurator and the automatic alternative

ML Pack 3.x does not accept ONNX directly. The sequence used is
PyTorch → ONNX → float32 TFLite → C array/Infineon MTB ML runtime.
PyTorch/ONNX/TFLite agreement is checked on 32 input arrays before
the CNN is enabled; a conversion that classifies differently ends with an error.
ONNX has a static input `[1,1,256]`; TFLite has `[1,256,1]` with the same order
of the 256 values. No quantization or retraining is performed.

ML Configurator is not currently installed. `embed_tflite.py` automatically packs
the verified float32 bytes and sets a conservative 512 KiB arena; whether the arena
starts successfully is checked by `mtb_ml_model_init()` on the board. This is not the result of vendor
ML Configurator optimization. The float32 operators run on CM55;
`COMPONENT_U55` selects the available Infineon CM55 library.

Once the ML Pack is installed, the exporter automatically uses the real CLI:

```powershell
& "$env:USERPROFILE\ModusToolbox\packs\ModusToolbox-Machine-Learning-Pack\tools\ml-configurator\ml-configurator-cli.exe" -c .\proj_cm55\design.mtbml --convert -o "$PWD\proj_cm55\mtb_ml_gen"
```

To make CI require the vendor CLI specifically, use
`run_pipeline.ps1 -RequireMlCli`. It ends with FAIL if the ML Pack is missing
and does not substitute successful packing for it.
Description of the CLI and supported formats: [Infineon ML user guide](https://www.infineon.com/assets/row/public/documents/30/44/infineon-infineon-modustoolbox-machine-learning-user-guide-usermanual-v02-00-en-usermanual-en.pdf).
Documented runtime/API: [Infineon ML middleware](https://github.com/Infineon/ml-middleware).

## Hardware validation

The test generates a 200 Hz signal with alternating RR=190/210 samples:
the expected RMSSD=20 samples=100 ms. It uses the existing asynchronous
TX/RX functions and checks CRLF and the exact `HRV:<integer>\r\n` format, nonzero
values after warm-up, and the last five HRV values with a tolerance of ±5 samples.
`--require-cnn` also requires responses from the classifier; any ERR is a FAIL.

The first HRV response must arrive within 20 s after the start delay; after that,
silence longer than 5 s during TX is a FAIL. The overall deadline is limited to the stream
duration + start delay + tail timeout + 10 s. Port operations have
their own finite read/write timeouts; the RX/TX workers finish before the port is closed.
Test exit codes: 0 — PASS, 1 — FAIL, 2 — invalid configuration/no
unambiguous USB UART. `--self-test` denotes only a check on the PC and does not claim
a hardware PASS.

On KIT_PSE84_AI/COM3, 18176 samples were sent. 88 HRV and 88 CNN responses were received;
the last five HRV values were `[20,20,20,20,20]`, with no ERR. A repeat check of
the single automatic command is recorded in `model_artifacts/end_to_end.log`.
Numerical TFLite check: the maximum difference from PyTorch is ≈8.34×10⁻⁷.
This is a transport/integration check on a synthetic signal; detection accuracy
on clinical records and classification quality remain characteristics of the
existing algorithms and are not evaluated by this test.
