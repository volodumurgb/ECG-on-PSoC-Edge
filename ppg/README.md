# PPG pulse detection for PSoC Edge E84

Streaming PPG beat detector (MSPTDfast v2 port) running on the CM33 of `KIT_PSE84_AI`, with PC evaluation and board replay.

| Document | Content |
|---|---|
| [docs/RESEARCH.md](docs/RESEARCH.md) | Sources, B-Secur findings, candidate comparison, selection |
| [docs/ALGORITHM.md](docs/ALGORITHM.md) | Inputs, outputs, configuration, assumptions, resources |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | Coexist-or-replace decision, build, flash, UART protocol |
| [docs/RESULTS.md](docs/RESULTS.md) | Test setup, results, interpretation, limits, iterations, next steps |

Layout: `src/` detector (C99) · `firmware/` CM33 glue and patch of the ECG project · `host/` PC runner · `analysis/` download, evaluation, plots, board replay · `tests/` · `results/`. Datasets are downloaded to `../data/ptt` and `../data/wrist` (not for redistribution without their licences).

## Reproduce (PowerShell, from this folder; GCC on PATH)

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python analysis/download.py                      # PhysioNet, checksum verified
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python analysis/evaluate.py --set all --out results/main
.venv/Scripts/python analysis/report.py --run results/main
.venv/Scripts/python analysis/wrist.py --out results/wrist    # downloads the wrist dataset
# board running a PPG_MODE=1 build (docs/INTEGRATION.md):
.venv/Scripts/python analysis/replay_board.py --port COM3 --out results/board_test_set
```

This is a research prototype. It has not been validated for medical use, and it has never been run with a live optical sensor.
