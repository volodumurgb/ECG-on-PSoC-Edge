# Reproduce the next-version experiments

Work from the `ecg/` folder. Use a new output directory for each experiment.
Raw data, environments, logs and full waveform HTML stay outside Git. Exact
Python/package versions and frozen requirements are in `research/beat_classifier/artifacts/v2/`.
Measured research Python is 3.14.6; separate conversion Python is 3.12.15.
The tool paths below are the default install locations; adjust them if yours differ.
To create the conversion environment (`$tf`), see
[Conversion environment](../firmware/optimization/README.md#conversion-environment).

```powershell
$py='../.venv/Scripts/python.exe'
$tf='firmware/.model-converter/Scripts/python.exe'
$core="$env:LOCALAPPDATA/Programs/Imagimob Studio/mtb/tools/ml-coretools/ml-coretools.exe"
$make="$env:USERPROFILE/ModusToolbox/tools_3.9/modus-shell/bin/make.exe"
$data='../data/mit-bih-arrhythmia'
$run='results/next-v2-20261119'
$checkpoint='research/beat_classifier/artifacts/v2/selected.pth'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
$env:PATH="$(Split-Path $make);$env:PATH"
```

Explicit `$py` avoids MSYS shadowing Windows Python. Host GCC
(must be on PATH) is 16.1.0; device
GCC Arm is 14.2.1 in ModusToolbox 3.9. Verify the actual port using
`Get-CimInstance Win32_SerialPort`; measured KitProg3 was COM3. If arrays are
absent, prepare from existing local WFDB files (no download needed):

```powershell
& $py research/beat_classifier/prepare.py --data-dir $data
& $py research/beat_classifier/experiment.py --architecture 8k --seed 20261120 --shift 24 --epochs 32 --output results/retrain-selected
```

The selected checkpoint is epoch 2. Training never reads test arrays. A complete
repeat produced bit-identical tensors. `--resume` restores optimizer/scheduler/RNG
when settings/source hashes match. Exact original training source is retained
with the artifact for reproduction after future changes.

Capacity trials use `8k/23k/61k`, seeds 20261119/20261120, `--shift 8`.
`--patient-balance` is a separate trial. `prepare_variant.py --data-dir $data
--mode detected|median_rr --output <new-dir>` creates separate data; train with
`experiment.py --data <new-dir> ...`. Median-eight uses preceding intervals only
and requires `ECG_RR_MEDIAN=1` if deployed; it was not selected or hardware-tested.
Selected firmware uses the original EMA. Dataset/person/annotation census and
hashes are in `artifacts/v2/dataset_provenance.json`.

## Conversion and PC evaluation

The measured export is `$run/selected_export`; choose a fresh directory to rerun.
The converter uses training-only calibration and a local Keras model; it does
not upload weights. The [feasibility guide](ETHOS_U55_FEASIBILITY.md) describes
the installed backend, configuration workarounds and original-layout trials.

```powershell
$export='results/new-selected-export'
& $py research/beat_classifier/u55.py prepare --checkpoint $checkpoint --output $export
& $tf research/beat_classifier/u55.py keras --output $export
& $core -c "$export/config_2d_pool2.json" -o "$export/compiled_2d_pool2" -m deploy
& $tf research/beat_classifier/u55.py parity --output $export --tflite "$export/compiled_2d_pool2/model_gen_dir/ECGU_int8x8.tflite"
& $tf research/beat_classifier/u55.py inspect --output $export --tflite "$export/compiled_2d_pool2/model_gen_dir/ECGU_vela_int8x8.tflite"
& $py research/beat_classifier/u55.py install --output $export --prefix selected
& $py research/beat_classifier/pipeline.py --data-dir $data --mode reference --output results/reference-baseline
& $py research/beat_classifier/pipeline.py --data-dir $data --mode hamilton --waveforms --output results/pipeline-baseline
& $py research/beat_classifier/pipeline.py --data-dir $data --checkpoint $checkpoint --mode hamilton --quality research/beat_classifier/artifacts/v2/quality_config.json --waveforms --output results/selected-evaluation
```

`pipeline.py --resume` checks metadata and skips completed records. JSON is
authoritative after interruption. Events distinguish boundaries, missed peaks,
missing replies, rejection, classification and unmatched detections. Units are
200 Hz samples/seconds. `window_complete_sample` is a theoretical data bound,
not a measured prediction timestamp.

Quality thresholds are supplied; fitting new ones is a separate experiment:

```powershell
& $py research/beat_classifier/quality.py fit --output results/new-quality.json
& $py research/beat_classifier/quality.py stress --config results/new-quality.json --output results/new-quality-stress
& $py research/beat_classifier/quality.py export --config results/new-quality.json --output firmware/proj_cm55/runtime/compact/quality_thresholds.h
```

Existing noise is `../data/nstdb`. Stress outputs include event-level
features/noise offsets and coverage/error curves for threshold multipliers
.75/1/1.5/2. Noise halves are disjoint for validation/historical test. Controlled
corruption is not clinical quality ground truth. Keep the supplied threshold
header/config to reproduce measured results.

For complete INT8 inference on the same detector windows:

```powershell
$float='results/selected-evaluation'
$q='results/selected-integer-evaluation'
& $py research/beat_classifier/quantized_pipeline.py prepare --run $float --checkpoint $checkpoint --output $q
& $tf research/beat_classifier/quantized_pipeline.py predict --run $float --output $q --tflite "$export/compiled_2d_pool2/model_gen_dir/ECGU_int8x8.tflite"
& $py research/beat_classifier/quantized_pipeline.py assemble --run $float --output $q
```

## Board

Do not reset/program while a replay is running. Benchmark and then restore
streaming explicitly:

```powershell
& $make -C firmware -j8 program NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=1 ECG_QUALITY_EXTENDED=0 CONFIG=Release
& $py research/beat_classifier/benchmark_int8.py --port COM3 --runtime 5 --export $export --output results/new-u55-benchmark.json
& $make -C firmware -j8 program NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
& $py research/beat_classifier/replay_database.py --port COM3 --data-dir $data --speed 20 --waveforms --output results/new-full-test
```

The last command runs all 21 full test records. `--records 105 200 214 222`
selects the measured candidate subset; `--seconds 30` is a different clip
experiment. Resume with the same output plus `--resume`; firmware ELF and WFDB
hashes must match. For the saved original full run after rebuilding, pass
`--elf "$run/audit/full21_stream_cm55.elf"` and actually program that original
firmware first. OpenOCD resets detector state before each unfinished record.

Original float/INT8 controls use `NN_RUNTIME=compact` / `compact_int8`.
`benchmark.py --port COM3 --output <json>` handles float; runtime 6 in
`benchmark_int8.py` handles CPU INT8. To measure SQI cost, benchmark with
`ECG_QUALITY_EXTENDED=1` and pass `--quality-config <config.json>` to the script.
All use the same 256 indices. In runtime 5/6, BENCH's third field is NPU PMU
cycles, not probability; all 11 fields remain present. UART round trip and
accepted-window inference timings are separate.

Existing PEAK/BEAT/HRV/ERR syntax is preserved. Class IDs 0/1/2/3=N/S/V/B;
4=unusable; RMSSD milliseconds=samples×5. Opt-in extended quality adds:

```text
QUALITY:12345,16
BEAT:12345,4
QUALITY_INTERVAL:12800,5
```

This rejects a beat for baseline shift and marks a 256-sample interval beginning
at 12800 as flatline/loss. Mask bits: 1 flatline, 2 saturation, 4 loss, 8 HF,
16 baseline, 32 step, 64 repeated samples. Continuous basic intervals work
without QRS detections. Updated replay accepts older and extended messages.

After a reset, `stream_latency.py --port COM3 --data-dir $data --seconds 30
--output <json>` measures one-sample-paced 200 Hz UART observation. `led_probe.py`
uses port/data/output arguments, resets itself, and verifies GPIO drive during a
ten-second replay and idle. It does not claim optical observation.

## Report and verification

Exact command for the measured completed run:

```powershell
& $py research/beat_classifier/analytics.py --run "$run/selected_quantized_pipeline/run" --output "$run/report.html" --quality "$run/selected_quality_stress/quality_stress.json" --model-comparison "$run/model_comparison/comparison.json" --hardware-parity "$run/selected_hardware_parity_combined.json" --compare-run "$run/baseline_pipeline" --compare-run "$run/quality_pipeline" --compare-run "$run/selected_pipeline" --compare-run "$run/selected_quantized_pipeline/run" --compare-run "$run/hardware_full21" --compare-run "$run/hardware_selected3" --compare-run "$run/hardware_quality105" --benchmark "$run/cpu_float_benchmark.json" --benchmark "$run/cpu_int8_benchmark.json" --benchmark "$run/u55_benchmark.json" --benchmark "$run/selected_sqi_benchmark.json"
```

Open `report.html` directly: no server/CDN/network. It retains full waveform
detail and decodes the selected record on demand. `report_exports/` contains
event/per-record/aggregate CSV/JSON, intervals and measurement metadata. Hardware
probabilities remain unavailable when the UART contract did not transmit them.

```powershell
& $py research/beat_classifier/analytics.py --run research/beat_classifier/artifacts/pipeline_evaluation.json --output "$run/legacy_report.html"
& $py -m unittest discover -s research/beat_classifier -p test_pipeline.py -v
& $py research/beat_classifier/validate_run.py --run "$run/selected_quantized_pipeline/run" --require-complete
node research/beat_classifier/analytics_smoke.mjs "$run/report.html"
```

Legacy overlays are explicitly unavailable. Local script/DOM tests are not
visual browser QA; the in-app browser blocked file URLs, and no workaround was
used. Fresh independent data, analog recordings, optical observation and energy
instrumentation remain separate dependencies. No release was published.
