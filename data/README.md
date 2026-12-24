# Databases

Raw PhysioNet records in WFDB format (`.hea`, `.dat`, `.atr`). They are not in Git: download them with the commands below (PowerShell, from the project root). The database licenses remain in force; do not distribute the files separately from them.

| Folder | Database | Purpose | Size |
|---|---|---|---:|
| `mit-bih-arrhythmia/` | [MIT-BIH Arrhythmia 1.0.0](https://physionet.org/content/mitdb/1.0.0/) | ECG: CNN training and evaluation, replay to the board, GUI | ~90 MB |
| `nstdb/` | [MIT-BIH Noise Stress Test 1.0.0](https://physionet.org/content/nstdb/1.0.0/), only the noises `bw`, `em`, `ma` | ECG: tuning and stress testing of signal quality assessment | ~6 MB |
| `ptt/` | [Pulse Transit Time PPG 1.1.0](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/) | PPG: detector development and evaluation, GUI | ~420 MB |
| `wrist/` | [Wrist PPG During Exercise 1.0.0](https://physionet.org/content/wrist/1.0.0/) | PPG: testing on the wrist during motion, GUI | ~50 MB |

`r-peak-windows/` is not a download: `ecg/firmware/optimization/generate_dataset.py` builds it from MIT-BIH, and only the old R-peak CNN tools need it.

## Download

Use the shared `.venv` from the [root README](../README.md#installation).

ECG:

```powershell
.venv/Scripts/python -c "import wfdb; wfdb.dl_database('mitdb', 'data/mit-bih-arrhythmia')"
.venv/Scripts/python -c "import wfdb; wfdb.dl_database('nstdb', 'data/nstdb', records=['bw', 'em', 'ma'])"
```

PPG (SHA-256 checksums are verified):

```powershell
.venv/Scripts/python ppg/analysis/download.py
.venv/Scripts/python ppg/analysis/wrist.py --out ppg/results/wrist
```

`wrist.py` downloads the database before evaluation, so the second command also recomputes the wrist results.
