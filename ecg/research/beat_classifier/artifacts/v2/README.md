# Selected ECG research candidate

`selected.pth`: 7,984 parameters, seed 20261120, epoch 2 selected from 32 epochs,
±24-sample training shifts. Input: one MLII lead, 200 Hz, 256 samples R−128…R+127,
Z-score plus original causal EMA RR features. Output order N/S/V/B; V includes
V/E and experimental B includes L/R. The main comparison preserves labels.

The equivalent pool2/pool2 2D INT8 export is in
`firmware/proj_cm55/generated/selected_u55/`; it has no graph CPU fallback.
`selected_int8/` contains the CPU integer control. File hashes are in
`manifest.json`; exact training source, environments, dataset/person provenance,
validation selection, comparison metrics, hardware measurements and known
near-tie integer class differences are retained here.

Full events, controlled-noise CSV, waveforms and offline `report.html` are outside
Git at `results/next-v2-20261119/`.
See `docs/NEXT_VERSION_RESULTS.md` and `docs/REPRODUCE_V2.md` for measured scope,
commands and limitations. This candidate improves V-focused streaming behavior
but regresses S and some noise conditions. It has no fresh independent final
evaluation, no energy trace, and no release publication.
