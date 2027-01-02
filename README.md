# knp-oneclass

Python-библиотека и консольный интерфейс для обнаружения аномалий на Kaspersky Neuromorphic Platform. Модель обучается **только на нормальных примерах**. Каждая строка входной матрицы описывает один объект. Решение `+1` означает норму, `-1` — отклонение. `score` — число спайков, а не вероятность. Чем больше отклик, тем типичнее образец.

Основано на [MikhailB10101010/knp-oneclass](https://github.com/MikhailB10101010/knp-oneclass). Главная документация — на русском. Версия пакета — `0.5.0`; обозначения V1, V2 и V3 относятся к архитектурам, а не к релизам.

## Выбор устройства обучения

NumPy остаётся режимом по умолчанию. Для PyTorch используйте `HybridSNN(device="cpu", batch_size=1024)` или `--device cpu`. Режим `cuda` требует доступного GPU и не проверен на этой машине. [Установка и границы ускорения](docs/framework.md#опциональное-обучение-через-pytorch).

## Перенос на AltAI-2

[Отдельный C++ Runtime](docs/native.md) принимает `.knpmodel` и CSV без установки Python-пакета на машине инференса.

Для переноса обученной модели V1–V3 используйте `model.export("detector.knpmodel")` или `knp-oneclass export detector.npz --output detector.knpmodel`. Проверка без SDK: `knp-oneclass inspect detector.knpmodel`. [Спецификация и ограничения](docs/framework.md#переносимая-модель).

## Начало работы с 0.5.0

**Статус:** инструментарий разработчика. V1–V3 рассчитывают параметры модели на хосте, калибруют пороги в NumPy без KNP SDK. AltAI-2 выполняет инференс. Это не автономное обучение внутри эмулятора. Исследовательские сети V4 не входят в пакет. При запросе AltAI нет неявного перехода на CPU.

См. [руководство](docs/framework.md) и [конфигурацию](examples/config.toml). После установки SDK, исполнителя и пакета либо внутри подготовленного образа:

```bash
knp-oneclass --version
knp-oneclass doctor --backend altai
knp-oneclass train normal.csv --config examples/config.toml --output detector.npz
knp-oneclass predict samples.csv --model detector.npz --output scores.csv
```

## Экспериментальная V3

`from knp_oneclass import HybridSNN` — используйте `HybridSNN().fit(normal)` либо `--architecture hybrid` в CLI. Требуется пересобрать исполнитель из этой ветки. Вход: 6 или более строк нормы, 2–512 числовых признаков. Сеть передаёт отклики прототипов и детекторов отклонения на три выходных нейрона KNP. Порог решения определяется по обучающей норме. Для проверки отдельно от стабильного образа выполните `docker build --network none -t knp-oneclass:hybrid .` и замените в примерах ниже `knp-oneclass:framework` на `knp-oneclass:hybrid`. Это экспериментальный вариант, не замена V1 и V2.

## Подбор параметров V3

Отложите независимый тест **до** поиска. Передавайте только обучающую часть. Для независимых строк с метками +1 (норма), −1 (аномалия):

```python
from knp_oneclass import HybridSNN
from knp_oneclass.model_selection import GridSearch, RandomSearch

params = {"n_prototypes": [3, 6], "time_steps": [24, 48], "adaptive": [False, True]}
search = GridSearch(HybridSNN(backend="altai"), params, cv=3).fit(X_train, y_train)
print(search.best_params_, search.best_score_, search.cv_results_)
search.best_estimator_.save("model.npz")
```

```bash
knp-oneclass search train.csv --labels labels.csv --cv 3 \
  --grid '{"n_prototypes":[3,6],"time_steps":[24,48],"adaptive":[false,true]}' \
  --output model.npz
```

CSV без заголовков; метки в отдельном столбце в том же порядке. JSON в stdout содержит результаты по фолдам. `--n-iter 4` или `RandomSearch(..., n_iter=4)` выбирает комбинации без повторения позиций, seed 42. Перебор последовательный, при ошибке останавливается. В каждой обучающей части нужно минимум 6 нормальных примеров и не меньше, чем прототипов. Разбиения общие для кандидатов. Каждый фолд заново обучает модель только на норме, включая нормализацию и пороги. Аномалии участвуют только в оценке. Выбор — по среднему F2 (для старого режима `--scoring balanced_accuracy`), при равенстве берётся первый кандидат; затем обучение на всей переданной норме. Это оценка для выбора, не итоговое качество. Не используйте случайные фолды для зависимых окон одной записи, временных рядов или связанных групп.

Без меток передавайте **только нормальные строки** и `scoring="normal_calibration"` (CLI без `--labels`). Критерий по фолду: `1 − |FPR − target_fpr|`, цель по умолчанию 0.1. Не оценивает выявление аномалий; даже постоянное принятие нормы может получить высокий балл.

`adaptive=True` оценивает ширину радиальных каналов по 95-му процентилю абсолютных стандартизованных отклонений с нижней границей 1. `optimization="accuracy"` по умолчанию сохраняет заданный горизонт. `balanced` и `performance` могут уменьшить его до первого из 16/24/32/48/64 шагов со средней ошибкой частот не выше 0.008 и 0.016 соответственно на обучении. Это эвристика, не гарантия ускорения или сохранения качества. `contamination` задаёт квантиль, не гарантированную частоту ложных тревог. Калибровка и кросс-валидация по умолчанию идут на NumPy. Для всех архитектур доступны `get_params`, `set_params` (сбрасывает обучение), `score_samples` (чем выше отклик, тем ближе к норме).

## AutoML (экспериментальный)

```python
from knp_oneclass import AutoML

search = AutoML(n_iter=8, n_jobs=2, random_state=42)
search.fit(train_normal, calibration, validation, y_cal, y_val)
print(search.best_params_, search.best_score_, search.results_)
search.best_estimator_.save("winner.npz")
```

```bash
knp-oneclass automl train.csv --calibration cal.csv --validation val.csv \
  --cal-labels yc.csv --val-labels yv.csv --jobs 2 --n-iter 8 --output winner.npz
```

Подготовьте четыре непересекающиеся части: норму для обучения, калибровку порога, валидацию для выбора и независимый тест. Последний в `fit` не передавайте. Если уже есть train/validation/test, разделите validation ещё раз, учитывая метки, группы и время. Проверка совпадения массивов не выявляет все утечки. Метки +1/−1 в двух отдельных столбцах для двух выборок дают отбор по F2 по умолчанию. Без обоих наборов меток подавайте только норму: оценивается 1 − |FPR − target_fpr|, а не полнота обнаружения. В обоих случаях `best_score_` — валидация, не тест.

Поиск: гауссовский процесс с RBF и верхней доверительной границей, обновление после каждой партии. Сначала пробуются разные архитектуры, если хватает бюджета. V1: 3/6 прототипов, 24/48 шагов, auto. V2: автоматические параметры. V3: до 12 прототипов, 24/48 шагов, адаптивная ширина включена/выключена. `missing="median"` исключает V1. Не более двух параллельных кандидатов; `n_iter` ограничивает число попыток. Для воспроизводимости фиксируйте также `n_jobs`. Оценка на NumPy; при равенстве предпочтительнее меньше шагов. При `--verify-altai` кандидаты по порядку рейтинга проходят сверку всех откликов на валидации с эмулятором AltAI до первого совпавшего. В API сверка включается через `verify_altai=True`. Победитель не переобучается после калибровки.

## Пропуски и пороги V2/V3

```bash
knp-oneclass train train.csv --architecture population --missing median --output m.npz
knp-oneclass calibrate val.csv --model m.npz --labels labels.csv --output calibrated.npz
```

В Python: `model = PopulationSNN(missing="median").fit(train)` и `model.calibrate(val, labels)` (изменяет порог на месте). Вместо меток для отдельной выборки **только нормы**: `model.calibrate(normal_val, target_fpr=0.05)` или `--target-fpr 0.05` без `--labels`. Не калибруйте на тесте. Метки +1 и −1: максимум F2 по умолчанию, при равенстве предпочтение меньшему порогу. Без меток выбирается наибольший положительный порог с долей ложных тревог не выше цели на валидации; это не гарантия на новых данных. При недостижимой цели — ошибка. Калибровка по умолчанию на CPU.

`--missing median` в train и search заменяет пустые поля, na и NaN медианами обучающей нормы, отдельно внутри каждого фолда. Полностью пустые обучающие столбцы и бесконечности запрещены. По умолчанию пропуски запрещены. В CSV не включайте заголовок и метки. Для защиты от больших суммарных зарядов V2 пересчитывает веса и пороги при обучении; старые NPZ не преобразуются, их нужно переобучить.

## Что выбрать

- `OneClassSNN` (V1, `prototype`): k-means, веса прототипов и общий порог активации. Для новых данных начните с `activation_threshold="auto"`. Порог 7000 подбирался для цифры 0 и не универсален.
- `PopulationSNN` (V2, `population`): экспериментальная сеть с разреженными связями и индивидуальными порогами. Использует абсолютные отклонения от медианы, поэтому может потерять знак сигнала. Проверяйте обе архитектуры на отложенных данных.

Прототипы и входное кодирование рассчитываются в NumPy. Калибровка использует CPU KNP, инференс по умолчанию — **эмулятор AltAI-2**, а не физический ускоритель. Если KNP отсутствует, библиотека не подменяет расчёт другой моделью.

## Собственные данные через Docker

Нужны Linux x86-64, Bash, Docker и локальный базовый образ `knp-sdk:cuda` с KNP 2.0.0 и AltAI backend 1.0.3. Проверено с Python 3.11, NumPy 1.24.2, Boost 1.81 и CUDA Toolkit 12.9. Первый шаг ниже устанавливает зависимости сравнения из PyPI, второй собирает нативные исполнители и Python wheel без сети. Уже имея `knp-oneclass:sklearn`, первый шаг пропустите.

```bash
docker build -t knp-oneclass:sklearn - < Dockerfile.sklearn
make docker
```

Унаследованный `deploy_knp.sh` **не нужен для обычной сборки**: он использует `latest`, требует sudo и удаляет контейнер `knp_warmup`, если такой существует. Версия SDK там не гарантируется.

Подготовьте в `data/` файлы `normal.csv` и `test.csv`: запятая, без заголовка, столбца меток и пропусков. Столбцы и их порядок должны совпадать. Нужно минимум 8 обучающих строк для V1 по умолчанию и 6 для V2. Выходные файлы не должны существовать. Для V2 замените `prototype` на `population`.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/data:/data" \
  knp-oneclass:framework train /data/normal.csv --architecture prototype --output /data/model.npz
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/data:/data" \
  knp-oneclass:framework predict /data/test.csv --model /data/model.npz --output /data/pred.csv
```

## Установка через pip из исходников

`pip` устанавливает Python-часть и CLI. Для обучения достаточно NumPy. Для прогнозов через KNP дополнительно нужны KNP SDK с заголовками, CMake ≥3.25, компилятор C++17, библиотеки бэкендов в `/usr/lib` и собранный исполнитель. Запускайте внутри среды SDK либо используйте Docker выше.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native -j2
export KNP_RUNNER="$PWD/build/native/oneclass_runner"
knp-oneclass train data/normal.csv --output model.npz
knp-oneclass predict data/test.csv --model model.npz --backend cpu --output predictions.csv
```

## Python API

```python
import numpy as np
from knp_oneclass import BACKEND_CPU, OneClassSNN, PopulationSNN, load_model

normal = np.loadtxt('data/normal.csv', delimiter=',', ndmin=2)
test = np.loadtxt('data/test.csv', delimiter=',', ndmin=2)
model = OneClassSNN(n_prototypes=6, steps=30, activation_threshold='auto')
# Альтернатива: model = PopulationSNN()
model.fit(normal)
model.save('example.npz')
restored = load_model('example.npz')
labels = restored.predict(test)
scores = restored.decision_function(test, backend=BACKEND_CPU)
```

`predict` и `decision_function` запускают расчёт отдельно. Если оценки уже получены, используйте `np.where(scores >= restored.threshold_, 1, -1)`. Нулевой порог V1 принимает все примеры за норму. Не путайте порог активации нейрона и порог решения модели. Загружайте только доверенные NPZ. Пример: [examples/train.py](examples/train.py).

## Тесты и эксперименты

- [Инструкция разработчика](CONTRIBUTING.md): `make check` для Python и стиля C++, `make integration` для локальной проверки KNP.
- `./run.sh tuned` — контрольный набор Digits с порогом 7000; `auto` — автоматическая калибровка V1; `digits` — исходный протокол 4000 с другим разбиением.
- `KNP_BATCH=8 ./run.sh tuned` ограничит пакет. `KNP_REFERENCE=1 ./run.sh tuned` включает последовательный CSV-исполнитель V1. V2 требует нового бинарного протокола.

```bash
mkdir results
docker run --rm --network none --cpus 4 --user "$(id -u):$(id -g)" \
  -v "$PWD/results:/out" --entrypoint python3 knp-oneclass:framework benchmarks/all_digits.py
```

В пустой папке `results` появятся CSV, NPZ и Markdown по десяти задачам Digits. Сравнивайте одинаковые разбиения, учитывайте сбалансированную точность, ложные тревоги и пропуски. Эксперименты не включены в быстрый CI.

## Ограничения

В одном пакете не более 32 образцов, 2048 входов и 192 нейронов суммарно. Это границы реализации, не спецификация чипа. На больших пакетах наблюдалась потеря спайков. V2 добавляет пустой шаг для доставки последнего события; V1 оставляет прежний горизонт для совместимости. При смене SDK проверяйте эквивалентность с CPU. Известная проблема диагностической сборки AltAI описана в [CONTRIBUTING.md](CONTRIBUTING.md).

Перед пакетным запуском на AltAI-2 выполните [`knp-oneclass preflight`](docs/native.md#проверка-пакета-на-целевой-машине): расчётный предел не гарантирует совпадение откликов.

С метками основной критерий — **F2 для аномалий**. Для отбора по полноте с лимитом ложных тревог: `AutoML(objective="recall", constraints={"fpr": 0.05})`. [Пример API и CLI](docs/framework.md#качество-обнаружения-и-бюджет-ложных-тревог).

[Сверка исполнения 0.5.0 на четырёх наборах данных](docs/parity-0.5.0.md): методика, результаты, ограничения и диагностика пакетной обработки APS.
