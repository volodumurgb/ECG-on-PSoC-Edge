# Test CNN for ECG beat classification

This is a **separate new model** trained on real annotated MIT-BIH records.
The current peak detector (Hamilton), UART, HRV, the old CNN and the board firmware are unchanged.
For a first test, it is recommended to check normal and ventricular beats.
The supraventricular class has low sensitivity in this version and needs more work.

## What the classes mean

| ID | Label | Meaning | MIT-BIH annotations |
|---|---|---|---|
| 0 | N | Normal beat | only `N` |
| 1 | S | Supraventricular ectopic beat | `A`, `a`, `J`, `S` |
| 2 | V | Ventricular ectopic beat | `V`, `E` |

These are classes of **individual beats**, not a diagnosis of a person or a rhythm determination.
The model does not detect atrial fibrillation, infarction, all types of block, or noise.
This is not the full AAMI classification: `L`, `R`, `e`, `j`, `F`, paced and
unclassified beats are excluded. In particular, class N does not hide bundle branch blocks here.
For signals outside these three classes the model still picks one of them.
The softmax scores are not calibrated as medical probabilities. A constant signal
is rejected in software, but there is no separate signal quality detector.

## What has been done

* The same layer layout as in the existing ECGNet is used: Conv1D 16/32/64,
  BatchNorm, ReLU, MaxPool, Dense32. For the new task, an output with
  three logits was created and **new weights were trained separately from scratch**. The old weights are unchanged.
* The input is compatible with the shape used by the existing pipeline: MLII, 200 Hz, 256 samples,
  the central R-peak at position 128, the same Z-score normalization.
* The original 360 Hz records were converted with `resample_poly(..., 5, 9)`.
  For the MIT-BIH data, `round(mV * 1024)` was used without clipping the range.
  The MLII channel is selected explicitly: in record 114 it is the second one.
* Training, model selection and the final evaluation use different groups
  of people. Records 201 and 202 of the same person were both kept in training.
* Training uses class-balanced sampling and a small window
  shift of up to ±6 samples; the test part keeps the original class proportions.
* The best epoch was selected only by macro-F1 on validation. Test was not
  used to tune weights, parameters or a threshold.
* A PyTorch checkpoint, ONNX and a separate DEEPCRAFT CPU C export were prepared.
  The results of the export format checks are in `artifacts/*parity.json`
  and `artifacts/deployment_contract.json`.

## Actual results of this version

Final test: **39,340 beats**, 21 records, people not present in training
or validation. Training: 36,680 beats; validation: 8,257.

| Class | Count | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| N | 34,358 | 95.53% | 97.27% | 0.964 |
| S | 1,782 | 25.29% | 14.53% | 0.185 |
| V | 3,200 | 91.80% | 95.53% | 0.936 |

Overall accuracy: **93.38%**. Macro-F1: **0.695**. The low S result
matters more than the high overall accuracy: most test beats are normal.
Confusion matrix and exact values: `artifacts/evaluation.json`.

The evaluation uses reference R-peaks from the annotations. It does not yet measure the quality
of the whole chain with real errors of the peak detector, UART and electrodes.
This is a test model without clinical validation. It has not been flashed to the board; its speed
and memory use on the MCU have not been measured. The figures of the earlier two-class CNN do not
apply to it. The generated DEEPCRAFT C runs on the CPU, not on the NPU.

## Try it now — no training and no board

The project environment (see the [root README](../../README.md#installation)) already has the dependencies.
Activate it and run the commands from the `ecg/` folder:

```powershell
python arrhythmia_demo\predict.py --record 200 --limit 100
```

The script reads the local MIT-BIH record 200, extracts beats using the reference
annotations, shows the true and predicted classes, and saves
`arrhythmia_demo\artifacts\demo_predictions.csv`.

Typical output for the start of the record:

```text
1.350s  reference=N  predicted=N
1.910s  reference=V  predicted=V
2.675s  reference=N  predicted=N
3.185s  reference=V  predicted=V
```

For another record folder, add `--data-dir path\to\mitdb`.
For a new Python environment, run `pip install -r arrhythmia_demo\requirements.txt`.
Retraining is not needed for the first run.

For your own window that is already prepared (run from the `ecg/` folder):

```python
import sys
sys.path.insert(0, "arrhythmia_demo")
from model import load_model
from predict import predict_window

model = load_model("arrhythmia_demo/artifacts/beat_cnn_best.pth")
# window: np.ndarray, dtype=np.int16, shape=(256,), 200 Hz, R at index 128
result = predict_window(window, model)
print(result["class"], result["scores"])
```

A full long record first requires R-peak detection and window centering.
`predict_window` does not do this. An arbitrary fragment or a window of a different duration
is not a valid input. The polarity and lead must match MLII.

## Repeat training and export

From the `ecg/` folder:

```powershell
python arrhythmia_demo\prepare_dataset.py
python arrhythmia_demo\train.py --epochs 25 --threads 4
python arrhythmia_demo\export_model.py
python arrhythmia_demo\export_deepcraft.py
python -m unittest discover -s arrhythmia_demo -p test_demo.py -v
python arrhythmia_demo\report_and_package.py
```

`export_deepcraft.py` uses the already installed Studio `imc` and the separate
`firmware/.model-converter` environment
([how to create it](../firmware/optimization/README.md#conversion-environment)). If yours are elsewhere, pass
`--imc "...\imc.exe" --converter-python "...\python.exe"`.
Checking the generated C requires GCC on PATH. The compiler and
SDK dependencies are not included in the archive.
The archive contains ready-made weights, exports, reports and 96 control windows;
the full MIT-BIH database and the large intermediate training arrays are not included.
`report_and_package.py` uses matplotlib to draw the confusion matrix.
The vendor C compiler produces GCC warnings about `restrict` for some
operations that reuse a buffer. The host check passed with `-O3`;
before use on CM55, a separate check with the target build is required.

## How to connect this to PSoC Edge later

The input shape fits, but **simply replacing the old model file does not work**:
the old model returns one sigmoid and classes 0/1; this one returns three logits and
classes 0/1/2.

The separate wrapper `ecg_anomaly_infer.c/.h` already prepares the int16 window and calls
the generated `ECGAB_compute`, then takes the `argmax`. The initialization
`ecg_anomaly_init()` runs once. The wrapper is not thread-safe;
it must be owned by a single CM55 context. Errors are returned as negative values.

Real integration requires selecting the new model in the CM55 build,
a buffer of three floats, passing the class ID, and allowing the value 2 in
`ecg_nn_trigger.h` on CM33. The artifact checks must be updated, and
separate on-board measurements and an end-to-end test with the peak detector must be carried out. Returning
the ID as `CNN:0`, `CNN:1`, `CNN:2` is compatible with the numeric parser on the PC,
but the meaning of these numbers is now different. The working project was not changed automatically.

## Sources and provenance

* MIT-BIH Arrhythmia Database, Moody GB, Mark RG, PhysioNet,
  DOI [10.13026/C2F305](https://doi.org/10.13026/C2F305),
  [database and ODC Attribution 1.0 license](https://physionet.org/content/mitdb/1.0.0/).
  When reusing the data, the attribution of the database must be kept.
* [Original MIT-BIH annotation codes](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm).
* An existing solution that was reviewed for comparison:
  [lxdv/ecg-classification](https://github.com/lxdv/ecg-classification), MIT.
  Its trained weights and code were not copied into this model; we did our own
  training to keep the format of the current project and a transparent split by person.

The file list, data hashes and record split are in `data/manifest.json`.
The actual environment versions and the checkpoint hash are in `artifacts/evaluation.json`.
