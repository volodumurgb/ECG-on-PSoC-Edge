# ЕКГ та PPG на PSoC Edge

Виявлення ударів серця в сигналах ЕКГ і PPG на платі **Infineon PSoC Edge E84 AI Kit (`KIT_PSE84_AI`)**.

- **ЕКГ:** детектор R-піків у стилі Hamilton на ядрі CM33, RR/RMSSD, оцінка якості сигналу та нейромережа (1D-CNN, 7 984 параметри), яка на NPU Arm Ethos-U55 відносить кожен удар до класу N, S, V або B.
- **PPG:** потоковий детектор пульсу (порт MSPTDfast v2) на CM33. Вмикається окремою збіркою прошивки.

Обидва алгоритми написані на C і однаково працюють на платі та на ПК. На ПК їх можна прогнати й оцінити без плати. Програма `gui` надсилає платі записи з відкритих баз, показує її відповіді наживо та порівнює їх із розміткою.

Це дослідницький прототип, не призначений для медичного використання.

## Структура

```
ScienceProject/
├── run_pipeline.ps1          прогін обох алгоритмів на ПК одною командою
├── requirements.txt          одне Python-середовище для всього проєкту
├── CHANGELOG.md              історія змін
├── data/                     бази PhysioNet (завантажуються, у Git не входять)
├── ecg/                      ЕКГ
│   ├── firmware/             прошивка плати (ModusToolbox): CM33 + CM55/Ethos-U55, також PPG-режим
│   │   └── proj_cm55/generated/   згенеровані C-моделі та ваги для плати
│   ├── research/
│   │   ├── beat_classifier/  нейромережа: підготовка даних, навчання, експорт, оцінка, replay, звіти
│   │   │   ├── artifacts/v2/ обрані ваги selected.pth, пороги якості, вимірювання
│   │   │   └── data/         підготовлені масиви (у Git лише test.npz і manifest.json)
│   │   └── qrs/              той самий C-детектор R-піків для запуску на ПК
│   ├── arrhythmia_demo/      рання трикласова модель; її manifest задає розподіл записів
│   ├── docs/                 результати, Ethos-U55, точні команди відтворення
│   └── results/              результати запусків (у Git не входять)
├── ppg/                      PPG
│   ├── src/                  детектор ppg_beat.c (C99)
│   ├── firmware/             обгортка для CM33
│   ├── host/                 запуск детектора на ПК
│   ├── analysis/             завантаження бази, оцінка, графіки, replay на плату
│   ├── tests/  results/  docs/
└── gui/                      програма перевірки плати
    └── firmware/             готові прошивки ecg.hex і ppg.hex
```

Не перейменовуйте `ecg`, `ppg`, `gui` і `data`: вони посилаються одна на одну відносними шляхами.

## Встановлення

Потрібні Windows, PowerShell, **Python 3.14** і **GCC у PATH** (перевірено MSYS2 UCRT64): обидва детектори компілюються з тих самих C-файлів, що й прошивка. Команди виконуються з кореня проєкту.

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

Потім завантажте бази даних: [data/README.md](data/README.md).

## 1. Прогін обох алгоритмів (без плати)

```powershell
./run_pipeline.ps1          # швидко: ЕКГ — запис 200, PPG — тестові суб'єкти
./run_pipeline.ps1 -Full    # ЕКГ — усі 21 тестові записи, PPG — усі суб'єкти й порівняльні детектори
```

Результати потрапляють у `results/<дата-час>/`:

- `ecg/report.html` — інтерактивний звіт: ЕКГ, знайдені піки, класи ударів, помилки, якість сигналу, метрики. Відкривається в браузері без сервера.
- `ppg/TABLES.md` і графіки — F1 за каналами, активністю та рухом, похибка ЧСС.

## 2. Нейромережа ЕКГ

| Що | Де |
|---|---|
| Архітектура | `ecg/research/beat_classifier/model.py` |
| Обрані ваги (PyTorch) | `ecg/research/beat_classifier/artifacts/v2/selected.pth` |
| Ваги для плати (INT8, Ethos-U55) | `ecg/firmware/proj_cm55/generated/selected_u55/` |
| Підготовка даних і навчання | `prepare.py`, `experiment.py` |
| Експорт і квантування | `export.py`, `u55.py`; [ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md) |

Вхід: 256 відліків ЕКГ (200 Гц) навколо R-піка та два канали попереднього RR-інтервалу. Вихід: класи N, S, V, B. Повторне навчання обраної моделі (з папки `ecg/`):

```powershell
../.venv/Scripts/python research/beat_classifier/prepare.py --data-dir ../data/mit-bih-arrhythmia
../.venv/Scripts/python research/beat_classifier/experiment.py --architecture 8k --seed 20261120 --shift 24 --epochs 32 --output results/retrain-selected
```

Конвертація для NPU потребує окремого середовища Python 3.12 з Infineon ML Core Tools ([ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md)).

## 3. Прошивка

Готові образи лежать у `gui/firmware/` (`ecg.hex` і `ppg.hex`). GUI сам прошиває потрібний. Для збірки з коду потрібні ModusToolbox 3.9, GCC Arm 14.2.1 і KitProg3. У ModusToolbox shell:

```sh
make -C ecg/firmware getlibs
# ЕКГ (обраний варіант на Ethos-U55)
make -C ecg/firmware -j8 build NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
# PPG (перед зміною режиму видаліть ecg/firmware/proj_cm33_ns/build)
make -C ecg/firmware -j8 build PPG_MODE=1 CONFIG=Release
```

`build` → `program` прошиває плату. Протокол UART і подробиці: [ecg/README.md](ecg/README.md), [ppg/docs/INTEGRATION.md](ppg/docs/INTEGRATION.md).

## 4. Перевірка на платі (GUI)

```powershell
.venv/Scripts/python gui/app.py
```

Виберіть порт плати (або **Simulator**, якщо плати немає) → **Connect** → базу й записи → **Start**. Для ЕКГ і PPG потрібні різні прошивки; програма сама запропонує встановити потрібну. Подробиці: [gui/README.md](gui/README.md).

## Тести

Плата не потрібна.

```powershell
Set-Location ecg; ../.venv/Scripts/python -m unittest discover -s research/beat_classifier -p test_pipeline.py; Set-Location ..
Set-Location ppg; ../.venv/Scripts/python -m unittest discover -s tests; Set-Location ..
Set-Location gui; ../.venv/Scripts/python -m unittest test_gui; Set-Location ..
```

## Результати

| Сигнал | Результат | Умови |
|---|---|---|
| ЕКГ, пошук ударів | F1 99,55% | 21 запис MIT-BIH, на платі |
| ЕКГ, шлуночкові удари (V) | F1 86,78% | ті самі 21 запис, на ПК; на платі цю модель перевірено на 4 |
| ЕКГ, inference на Ethos-U55 | медіана 88 мкс | на платі |
| PPG, пошук ударів | медіана F1 98,8–99,9% | зелений датчик на пальці, 11 людей; окремі записи під час ходьби — до 59% |

Записи ЕКГ використовувалися під час розробки, тому це не незалежна перевірка. Клас S розпізнається погано. Живий оптичний датчик PPG не тестувався, а на зап'ясті під час вправ детектор не працює.

## Документація

| Документ | Зміст |
|---|---|
| [ecg/README.md](ecg/README.md) | ЕКГ: дані, оцінка, збірка, replay, обмеження |
| [ecg/docs/NEXT_VERSION_RESULTS.md](ecg/docs/NEXT_VERSION_RESULTS.md) | Повні результати ЕКГ |
| [ecg/docs/REPRODUCE_V2.md](ecg/docs/REPRODUCE_V2.md) | Точні команди навчання, експорту, replay, аналітики |
| [ecg/docs/ETHOS_U55_FEASIBILITY.md](ecg/docs/ETHOS_U55_FEASIBILITY.md) | Ethos-U55: оператори, конвертація, профілювання |
| [ecg/firmware/ECG_PIPELINE.md](ecg/firmware/ECG_PIPELINE.md) | Формат UART і потік даних у прошивці |
| [ecg/docs/SOURCES.md](ecg/docs/SOURCES.md) | Походження даних і межі використання |
| [ppg/README.md](ppg/README.md), [ppg/docs/](ppg/docs/) | PPG: дослідження джерел, алгоритм, інтеграція, результати |
| [gui/README.md](gui/README.md) | Програма перевірки плати |
| [data/README.md](data/README.md) | Бази даних і їх завантаження |
| [CHANGELOG.md](CHANGELOG.md) | Історія змін |
