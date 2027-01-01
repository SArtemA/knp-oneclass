# knp-runtime: инференс без Python

Сборка для Linux с KNP SDK, CMake ≥3.25, C++17, Boost.JSON, OpenSSL Crypto и zlib. Из корня проекта:

```bash
cmake -S cpp -B build/runtime -DCMAKE_BUILD_TYPE=Release -DKNP_NATIVE_RUNTIME=ON
cmake --build build/runtime --target knp-runtime -j1
cmake --install build/runtime --prefix "$HOME/.local" --component runtime
```

Компонент `runtime` устанавливает только бинарный файл. Библиотеки KNP и системные зависимости должны быть доступны на целевой машине. Программа не вызывает интерпретатор, не использует NumPy или PyTorch. Docker-образ наследует SDK, поэтому сам базовый образ может содержать Python.

```bash
knp-runtime detector.knpmodel --check
knp-runtime detector.knpmodel --batch 8 < test.csv > results.csv
```

`--check` проверяет профиль и контрольные суммы, выводит максимум `max_batch`, но не запускает сеть. Поддерживается исходный несжатый контейнер версии 1, созданный экспортёром фреймворка. Не перепаковывайте его. SHA-256 не заменяет проверку доверенного источника. Поддерживаются только встроенные V1–V3. Обучение, подбор порога и экспорт выполняются отдельно.

По умолчанию используется AltAI-2. `--backend cpu` явно выбирает диагностический KNP CPU; в V1 он может терять последний такт. Автоматической замены нет. Вход — числовой CSV без заголовка, точка как десятичный разделитель, без кавычек. Для `missing=median` допустимы пустые поля, `NA`, `NaN`. Выход — строки `метка,число_спайков` в исходном порядке, без заголовка, `1` — норма, `-1` — аномалия. Ошибки и журналы идут в stderr. При ошибке процесс завершается с ненулевым кодом; ранее выданные пакеты не отзываются.

## Постоянный процесс

Оставьте stdin открытым. По умолчанию одна строка даёт один ответ сразу. При `--batch N` отправляйте N строк или завершайте неполный пакет пустой строкой. EOF также завершает пакет. Модель читается один раз, загрузчик KNP сохраняется, но сеть и ModelExecutor строятся заново на каждый пакет: это исключает перенос мембранных потенциалов. Для пакетного режима выбирайте N не выше `max_batch`. Повторное использование активной сети и ускорение относительно предыдущего исполнителя не заявляются.

## Docker

С локальной базой SDK, указанной в `Dockerfile.runtime`:

```bash
docker build --network none -f Dockerfile.runtime -t knp-oneclass:runtime-05d .
docker run --rm -i --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models:ro" knp-oneclass:runtime-05d \
  /models/detector.knpmodel --batch 8 < test.csv > results.csv
```

Интеграционные проверки (только тестовый стенд требует Python и NumPy):

```bash
KNP_NATIVE="$PWD/build/runtime/knp-runtime" PYTHONPATH=src python -m unittest discover -s tests/integration -p test_native.py -v
```

Для локального набора `bench4` скрипт `PYTHONPATH=src python benchmarks/native_htru2.py ~/knp/bench4 knp-oneclass:runtime-05d` использует сохранённые `offline05-b/{probe,V1,V2,V3,AutoML}.npy` и `portable05-c/*.knpmodel`. Эти данные не входят в пакет.
