# Board monitor GUI

Replays test records to the PSoC Edge board over UART, shows its replies live, and scores them against the annotations.

## Setup and launch (PowerShell, in this folder)

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python app.py
```

## Use

1. **Port:** the KitProg3 port is listed first. *Simulator* needs no hardware. Press **Connect**.
2. **Database:** pick a preset or **Browse** to a folder of WFDB records (`.hea .dat .atr`).
3. Select records, then **Start**. The board is reset before every record.

**ECG and PPG need different firmware.** If the board runs the other build, the run ends as `WRONG FIRMWARE` and the program offers to flash the right one and restart. The **Flash ... firmware** button does the same on request (about 20 s, replaces what is on the board).

| Database | Firmware the board must run | Rate |
|---|---|---|
| MIT-BIH (needs MLII at 360 Hz) | ECG build | 200 Hz |
| Pulse Transit Time PPG (choose a channel) | `PPG_MODE=1` build | 100 Hz |
| Wrist PPG During Exercise | `PPG_MODE=1` build | 100 Hz |

The images flashed are `firmware/ecg.hex` (compact_u55, Hamilton) and `firmware/ppg.hex` (`PPG_MODE=1`), copies of `ecg/firmware/build/app_combined.hex` built on 2026-11-26. They do not update themselves: after changing firmware code, build as described in `ecg/README.md` or `ppg/docs/INTEGRATION.md` (delete `proj_cm33_ns/build` when switching modes) and copy the hex here. Flashing needs Infineon OpenOCD (ModusToolbox Programming Tools). The board replies only while samples are being sent, so a connected idle board shows no log lines.

- **Sizes:** drag the bars between panels to resize them: record list, value cards, each of the three charts, and the log/results area. Drag a bar to the end to hide that panel and back to restore it. Untick **Show legend** to free more height, for example for the AI view. The window starts maximised; sizes are not remembered after closing.
- **Logs:** level filters, keyword filter, auto-scroll, clear, export (exports what the filter shows, from the last 100 000 lines; the view draws the last 5 000).
- **Charts:** hover any line or marker for its meaning, time, sample number, value and related details (the box stays while the mouse rests and for 4 s after it moves away). Green triangle = beat annotated in the database; orange circle = beat found by the board. In ECG they coincide when correct. In PPG the triangle is the R peak of the simultaneously recorded ECG and the circle is the later pulse peak (a dip in the light signal). A PPG heart rate whose regularity is below 88% is drawn as a **grey circle** instead of on the orange line, greyed on the card and kept out of its min/max (display only; scoring and HR error are unchanged). The legend checkboxes toggle series. **Pause view** freezes the charts (the run continues); drag to pan, wheel to zoom, right-click for axis options. Charts hold the current record only.
- **Record session** writes `recordings/*.jsonl` (signal, annotations, every board line). **Replay session** shows it again without hardware. It re-runs the whole recorded signal, so a stopped or paused run may not score identically.

## AI beat verdicts (ECG)

The ECG firmware's 1D-CNN labels each beat N (normal), S (supraventricular), V (ventricular) or B (bundle branch block), or rejects it for poor signal. **Results** shows, for the selected run: a summary, a timeline of every verdict, a table of counts against the database labels, and a list of abnormal, differing and rejected beats. The results CSV has the `ai_abnormal` and `ai_agreement` columns. Each summary states whether the record was in the model's training, validation or test data (`research/beat_classifier/artifacts/v2/dataset_provenance.json`); scores on training records are optimistic, and the test set is not a fresh independent one. Beats the board never classified (missed, or too near the end) are not counted. Database symbols outside the four classes (such as paced or fusion beats) are "not comparable". AI results do not change PASS/FAIL. PPG has no classifier.

## Verdicts

`ABORTED`, `WRONG FIRMWARE` and `FAIL` carry the cause in the **reason** column of Results (also shown on hovering the badge) and in the log.

PASS needs F1 ≥ the limit, no `ERR` lines and no malformed packets; no reply at all is FAIL. Beats match within ±150 ms; the last second is excluded, and for PPG a constant ECG-to-pulse delay is fitted. HR error is shown but does not affect the verdict.

The limits in `thresholds.json` are **defaults chosen for this tool**, not values from any database or specification. The wrist database is expected to fail (see `ppg/docs/RESULTS.md`). Simulator results echo the annotations and say nothing about the board.

## Code

`engine.py` (no Qt): databases, protocol, devices, scoring, one worker thread that owns the port. `app.py`: PySide6 + pyqtgraph window, which drains the worker's event queue 30 times a second. Existing project code is imported for record preparation, beat matching and board reset (OpenOCD), so this folder is not standalone: it needs `ppg/`, `ecg/` and `data/` beside it.

## Tests

```powershell
.venv/Scripts/python -m unittest -v test_gui
```

20 headless tests (the window test also covers panel resizing and the AI results view): database validation, parser and malformed data, scoring, simulated ECG and PPG runs, real PPG records through the simulator, disconnect, wrong firmware in both directions followed by flashing, flash and reset failures, pause/stop, record/replay, and a window run with log filtering, export, legend, tooltips and a 300 000-line flood (slowest frame about 30-35 ms, traced Python memory flat at 14 MB). The flash tests use a fake board; they never write to hardware.

Verified on hardware (2026-11-26, ECG firmware, COM3, 10x): MIT-BIH 100 and 200 passed at 60 s and 120 s each, no board errors or malformed packets; replaying the 60 s recordings gave the same matched counts.

Also on hardware the same day, through the window: PTT database on an ECG board → wrong-firmware dialog → flash → s1_sit and s1_walk passed (69/69 and 87/87 beats); a wrist record ran to completion and failed on F1 (34/78), as expected; MIT-BIH on the PPG board → dialog → flash back → record 100 passed.

Not verified: physically unplugging the cable, baud rates other than 115200 (the firmware uses 115200), and runs lasting hours.
