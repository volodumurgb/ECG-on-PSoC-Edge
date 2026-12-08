# Бази даних

Сирі записи PhysioNet у форматі WFDB (`.hea`, `.dat`, `.atr`). У Git вони не входять: завантажте їх командами нижче (PowerShell, з кореня проєкту). Ліцензії баз залишаються чинними; не поширюйте файли окремо від них.

| Папка | База | Для чого | Розмір |
|---|---|---|---:|
| `mit-bih-arrhythmia/` | [MIT-BIH Arrhythmia 1.0.0](https://physionet.org/content/mitdb/1.0.0/) | ЕКГ: навчання та оцінка CNN, replay на плату, GUI | ~90 МБ |
| `nstdb/` | [MIT-BIH Noise Stress Test 1.0.0](https://physionet.org/content/nstdb/1.0.0/), лише шуми `bw`, `em`, `ma` | ЕКГ: підбір і стрес-тест оцінки якості сигналу | ~6 МБ |
| `ptt/` | [Pulse Transit Time PPG 1.1.0](https://physionet.org/content/pulse-transit-time-ppg/1.1.0/) | PPG: розробка та оцінка детектора, GUI | ~420 МБ |
| `wrist/` | [Wrist PPG During Exercise 1.0.0](https://physionet.org/content/wrist/1.0.0/) | PPG: перевірка на зап'ясті під час руху, GUI | ~50 МБ |

## Завантаження

ЕКГ (потрібне середовище з `ecg/README.md`, у ньому є пакет `wfdb`):

```powershell
ecg/.venv/Scripts/python -c "import wfdb; wfdb.dl_database('mitdb', 'data/mit-bih-arrhythmia')"
ecg/.venv/Scripts/python -c "import wfdb; wfdb.dl_database('nstdb', 'data/nstdb', records=['bw', 'em', 'ma'])"
```

PPG (середовище з `ppg/README.md`; контрольні суми SHA-256 перевіряються):

```powershell
ppg/.venv/Scripts/python ppg/analysis/download.py
ppg/.venv/Scripts/python ppg/analysis/wrist.py --out ppg/results/wrist
```

`wrist.py` завантажує базу перед оцінкою, тож друга команда одночасно перераховує результати для зап'ястя.
