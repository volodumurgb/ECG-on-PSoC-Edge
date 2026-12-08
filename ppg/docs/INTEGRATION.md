# Integration into the ECG PSoC Edge project

## Decision: coexist, selected at build time

PPG does not replace the ECG path. They measure different signals (optical pulse versus electrical R peak), use different rates (100 vs 200 Hz) and the ECG CNN has no PPG meaning. `PPG_MODE=1` switches the CM33 loop to PPG; the default `0` keeps ECG. Verified: the ECG Release CM33 binary (`compact_u55`, Hamilton) is byte-identical before and after the change. Running both at once would need a second input stream and a framed protocol, and was not attempted.

## Changes to `ecg/firmware`

Recorded in [`firmware/ecg_integration.patch`](../firmware/ecg_integration.patch):

- `proj_cm33_ns/Makefile`: `PPG_MODE`, `PPG_DIR` (default `../../../ppg`), `-ffp-contract=off` in PPG builds.
- `proj_cm33_ns/main.c`: include `firmware/ppg_app.h`, one-sample batches, call the PPG path, do not start CM55.

ECG builds do not need this folder; PPG builds find it through `PPG_DIR`.

## Build and flash (ModusToolbox 3.9 shell, in `ecg/firmware/`)

Delete `proj_cm33_ns/build` when switching modes.

```sh
make -j8 program PPG_MODE=1 CONFIG=Release
```

Restore ECG with the command in `ecg/README.md` (`NN_RUNTIME=compact_u55 ...`). The board was left with that ECG build.

## UART protocol (115200 8N1, existing KitProg3 port)

Input: int16 little-endian at 100 Hz, no framing; reset the board before a new stream.

Output, once per analysed window:

```
PPG_PEAK:<sample index>            (zero or more)
PPG_HR:<bpm x10>,<regularity %>,<cycles>
```

Existing `ERR:<n>` messages for ring overflow and UART faults still apply. The user LED blinks while data arrives.

## Connecting a real sensor (not done)

Replace the UART source by an AFE FIFO read at 100 Hz and call `ppg_app_sample`. The input is int16, so remove the DC level or scale the 18-bit samples first (or change the argument to `float`/`int32_t`; `ppg_push` takes float). Check polarity, LED current, saturation and contact loss on the actual sensor.
