# ECG on PSoC Edge

Одноканальна ЕКГ на ПК та **Infineon PSoC Edge E84 AI Kit (`KIT_PSE84_AI`)**: Hamilton-inspired детектор R-піків, RR/RMSSD, CNN на 7 984 параметри, оцінка якості сигналу та INT8 inference на **Arm Ethos-U55**. Плата не потрібна для офлайн-оцінювання та створення HTML-звіту.

## Склад проєкту

| Папка | Призначення |
|---|---|
| `firmware/` | Проєкти CM33/CM55, BSP, UART, детектори, runtime та готові C-моделі |
| `research/beat_classifier/` | Підготовка даних, навчання, оцінювання, replay, SQI й аналітика |
| `research/beat_classifier/artifacts/v2/` | Обрані ваги `selected.pth`, пороги якості, вимірювання, версії та контрольні суми |
| `research/qrs/` | Виконання того самого C-детектора на ПК |
| `docs/` | Звіти, обмеження й команди відтворення |
| `arrhythmia_demo/` | Історична трикласова модель; її `data/manifest.json` (розподіл записів на train/validation/test) потрібен `prepare.py` |
| `results/` | Результати запусків пайплайна, replay і експериментів (локально, не в Git) |

Ваги й необхідні експорти включені: для запуску не треба повторювати навчання або конвертацію. Старі моделі збережені для відтворення порівнянь. Сирі MIT-BIH, бібліотеки ModusToolbox, великі результати та Python-середовища не включені в Git.

## 1. Завантаження та середовище

PowerShell, усі команди з цієї папки (`ecg/`).

```powershell
py -3.14 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r research/beat_classifier/artifacts/v2/requirements-research.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
```

Перевірене дослідницьке середовище — Python 3.14.6; версії пакетів зафіксовані у вказаному requirements. Кореневий `requirements.txt` задає ширші діапазони, які не гарантують числової ідентичності. Конвертація має окреме середовище Python 3.12 та Infineon ML Core Tools: див. [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## 2. Дані та вхід моделі

Потрібна [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) у форматі WFDB: `.dat`, `.hea`, `.atr`. База лежить у `../data/mit-bih-arrhythmia` (як її завантажити: [data/README.md](../data/README.md)); оцінювання нічого автоматично не завантажує. `$data` має вказувати безпосередньо на папку з `200.dat` тощо.

```powershell
$data = '../data/mit-bih-arrhythmia'
$run = 'results/my-selected-run'
$checkpoint = 'research/beat_classifier/artifacts/v2/selected.pth'
$quality = 'research/beat_classifier/artifacts/v2/quality_config.json'
```

Для навчання спочатку підготуйте масиви. За відсутності WFDB-файлів додайте `--download`, щоб завантажити потрібні записи:

```powershell
& $py research/beat_classifier/prepare.py --data-dir $data
```

MLII ресемплюється з 360 до 200 Гц; масштаб — 1024 відліки/мВ. Вікно: 128 відліків перед R-піком, пік і 127 після, разом 256. Вхід CNN: нормалізована ЕКГ та дві ознаки попереднього RR; фізичне відведення лише одне. Порядок виходів `N/S/V/B`; символи MIT-BIH: `N,e,j` → N; `A,a,J,S` → S; `V,E` → V; `L,R` → B. B — власна експериментальна група морфології. Інші символи не зараховуються довільно до N.

## 3. Оцінювання на ПК та HTML

Режим `hamilton` потребує **GCC у PATH**; на Windows перевірено MSYS2 UCRT64. Скрипт компілює C-детектор із `firmware/`. Режим `reference` використовує еталонні піки й не потребує GCC.

```powershell
# Один повний запис; $run має бути новою папкою.
& $py research/beat_classifier/pipeline.py --data-dir $data --records 200 --checkpoint $checkpoint --quality $quality --mode hamilton --waveforms --output $run
& $py research/beat_classifier/validate_run.py --run $run --require-complete
& $py research/beat_classifier/analytics.py --run $run --output "$run/report.html"
```

Відкрийте `report.html` у браузері: сервер та інтернет не потрібні. Поряд створюється `report_exports/` із CSV/JSON. Звіт показує ЕКГ, піки, помилки V, якість і метрики. Без `--waveforms` доступні підсумки, але немає накладання на ЕКГ. Для всіх 21 історичних тестових записів приберіть `--records 200`. Після переривання повторіть команду з тими самими аргументами й папкою та додайте `--resume`.

Це **float-модель на ПК**. INT8 та апаратні вимірювання — окремі експерименти, команди яких наведені у [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## 4. Збірка та плата

Потрібні ModusToolbox 3.9, GCC Arm 14.2.1, KitProg3 drivers та `make` із ModusToolbox shell у PATH. Підключіть debug USB плати та перевірте фактичний COM-порт.

```powershell
& $py -m serial.tools.list_ports
make -C firmware getlibs
make -C firmware -j8 build NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
make -C firmware -j8 program NN_RUNTIME=compact_u55 ECG_MODEL_FOLDER=selected_u55 QRS_DETECTOR=hamilton ECG_BENCHMARK=0 ECG_QUALITY_EXTENDED=1 CONFIG=Release
& $py research/beat_classifier/replay_database.py --port COM3 --data-dir $data --records 200 --speed 20 --waveforms --output results/board-selected-200
```

Підставте свій порт. Не прошивайте плату під час replay. Batch replay скидає стан детектора між записами, зберігає прогрес після кожного запису та підтримує `--resume`. `--speed 20` — прискорений лабораторний replay, а не вимірювання затримки реального часу. Після очищення `build/` повторіть збірку/прошивання: replay використовує ELF для перевірки конфігурації й скидання плати.

**Указуйте наведені прапорці:** `make` без них може вибрати історичний runtime. `compact` — початкова float CNN на CM55; `compact_int8` — CPU INT8 контроль; `compact_u55` із `selected_u55` — обраний варіант на NPU. Вхід UART — signed int16 little-endian, 200 Гц. LED показує активне приймання і гасне після простою. Формат UART та сумісні розширення якості: [ECG_PIPELINE.md](firmware/ECG_PIPELINE.md) і [REPRODUCE_V2.md](docs/REPRODUCE_V2.md).

## Результати та обмеження

На тих самих 21 історичних тестових записах офлайн-пайплайн отримав:

| Варіант | V precision | V recall | V F1 | Хибні V/год |
|---|---:|---:|---:|---:|
| Початкова float-модель | 69,29% | 93,50% | 79,60% | 125,99 |
| Обрана INT8-модель із SQI | 81,05% | 93,38% | 86,78% | 66,37 |

Обраний варіант приймає 99,44% вікон. Це історичне порівняння, а не нова незалежна клінічна перевірка. Є компроміси: нижчі показники S та окремих сильних шумів. На платі медіана inference обраної U55-моделі — 88 мкс; очікування майбутніх відліків займає 635 мс, а виміряна медіана доступності відповіді — близько 640,66 мс. Енергію не вимірювали.

Повні 21 записи на платі перевірені для початкового компактного варіанта. Для обраного варіанта є апаратні перевірки чотирьох записів; повний апаратний тест усіх 21 для нього не заявляється. Побітова INT8-ідентичність у всіх випадках не встановлена.

- [Повні підсумки наступної версії](docs/NEXT_VERSION_RESULTS.md)
- [Ethos-U55: сумісність, оператори, конвертація, профілювання](docs/ETHOS_U55_FEASIBILITY.md)
- [Навчання, експорт, replay та аналітика: точні команди](docs/REPRODUCE_V2.md)
- [Історія змін проєкту](../CHANGELOG.md)

## Перевірка та локальні файли

```powershell
& $py -m unittest discover -s research/beat_classifier -p test_pipeline.py -v
```

Великі результати запусків зберігаються в `results/` (у Git не потрапляють). Локальні `mtb_shared/` і `firmware/libs/` — бібліотеки збірки. `firmware/**/build/` та `__pycache__/` — відновлювані продукти збірки й кеші. `research/beat_classifier/data/` містить підготовлені навчальні масиви; `../data/nstdb/` — дані шумових тестів. Це не випадкове сміття. Не видаляйте `firmware/proj_cm55/generated/`: там необхідні C-моделі та ваги.

Дослідницький прототип для лабораторних експериментів, без підтвердженої медичної придатності. [Походження даних і межі використання](docs/SOURCES.md). Умови ліцензій сторонніх компонентів та наборів даних залишаються чинними.
