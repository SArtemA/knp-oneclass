# knp-oneclass 0.5.0: локальная работа

Нужен Python 3.11 или новее. Из корня `python -m pip install .` устанавливает библиотеку и CLI. Wheel не включает KNP, системные библиотеки и `oneclass_runner`. Исполнитель ищется в PATH, переменная KNP_RUNNER задаёт путь явно. Для проверки используйте `knp-oneclass doctor --backend altai` и отдельно `--backend cpu`. Команда передаёт через runner два контрольных образца и завершается с кодом 1 при недоступности или неожиданном отклике. Проверка одного бэкенда не подтверждает работоспособность другого. Используется векторный порог с дополнительным тактом доставки, ожидаемый ответ — `[0, 12]`. Не используйте `KNP_REFERENCE=1` для doctor. У старого скалярного протокола V1 нет такта доставки: на этой же пробе наблюдались 11 спайков на CPU и 12 на AltAI.

## Обучение без SDK

После `python -m pip install .` запустите `knp-oneclass train normal.csv --architecture hybrid --output model.npz`. Для обучения, `calibrate`, `search` и `automl` по умолчанию не нужны SDK, Docker или GPU. В Python проверка локального отклика: `load_model("model.npz").decision_function(x, backend="numpy")`. Обычный `predict` по умолчанию требует AltAI, автоматической подмены нет.

В `search` флаг `--backend` выбирает проверку на фолдах (`numpy`, `cpu` для KNP CPU или `altai`); в API `GridSearch` и `RandomSearch` для встроенных моделей принимают `validation_backend=BACKEND_NUMPY`, `BACKEND_CPU` либо `BACKEND_ALTAI`. В `automl` укажите `--verify-altai` для сверки кандидатов или `--no-verify-altai` для отмены настройки из файла. Старые конфигурации с `verify_altai=true` по-прежнему требуют эмулятор.

Симулятор рассчитан на возбуждающие связи V1–V3 и полное окно доставки AltAI. Для V1 не имитируется потеря последнего такта старого KNP CPU при обучении. Запрос нативного бэкенда остаётся отдельной проверкой, особенно для больших зарядов и новых архитектур.

## Опциональное обучение через PyTorch

По умолчанию `device="numpy"`: установка `python -m pip install .` не требует Torch. Для тензорного режима установите подходящую сборку PyTorch отдельно или `python -m pip install '.[torch]'`. Для CUDA нужна сборка с поддержкой CUDA и доступ к GPU. В `train`, `automl` и `search` задайте `--device cpu|cuda|auto|numpy` и `--batch-size 1024`. В TOML/JSON (`model` и `automl`) это `device` и `batch_size`.

```bash
knp-oneclass train normal.csv --architecture hybrid --device cpu --batch-size 1024 --output model.knpmodel
```

```python
from knp_oneclass import HybridSNN
model = HybridSNN(device="auto", batch_size=1024).fit(train)
print(model.device_)  # результат выбора на этапе обучения
model.calibrate(calibration, labels, backend="torch")
model.export("detector.knpmodel")
```

`cpu` означает PyTorch CPU, `auto` выбирает CUDA при доступности, иначе PyTorch CPU. Явный `cuda` без устройства завершится ошибкой; отсутствие Torch не приводит к скрытой замене на NumPy. Устройство обучения не меняет целевой бэкенд `predict`. `search --backend cpu` означает проверку *на KNP CPU*, не устройство обучения. Для диагностики `model.decision_function(x, backend="torch")` использует устройство модели (для модели NumPy — PyTorch CPU).

В Torch перенесены поиск прототипов V1/V3, расчёт зарядов V2/V3 и симуляция спайков при обучении и в AutoML. Используются float64 и пакетные операции; объём промежуточных тензоров ограничен пакетом, но исходные данные, кодирование, генерация случайных параметров и статистические оценки остаются на хосте. Это не потоковый fit и не обучение градиентным спуском. Для проверки CUDA запустите `python -m pytest tests/unit/test_torch_training.py -v` на GPU, убедитесь, что тесты CUDA не пропущены. Для локального bench4: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/torch_htru2.py ~/knp/bench4 НОВЫЙ_КАТАЛОГ cpu`. Скрипт сверяет отклики и пороги на фиксированном разбиении, включая экспорт, без эмулятора.

## Docker

Если образ `knp-oneclass:sklearn` уже подготовлен по README, сборка не требует сети. В `data` положите числовые CSV без заголовка с одинаковыми колонками; `normal.csv` содержит только норму (для примера минимум 6 строк, 2–512 признаков). Не затирайте старые файлы: CLI требует новый путь результата.

```bash
docker build --network none -t knp-oneclass:0.5.0 .
run() { docker run --rm --network none --cpus 2 --user "$(id -u):$(id -g)" -v "$PWD/data:/data" knp-oneclass:0.5.0 "$@"; }
run doctor
run train /data/normal.csv --config examples/config.toml --output /data/model.npz
run predict /data/test.csv --model /data/model.npz --output /data/scores.csv
KNP_IMAGE=knp-oneclass:0.5.0 ./run.sh test
```

Значение `+1` — норма, `-1` — аномалия. `score` и `decision_function` здесь возвращают отклик, не расстояние до порога. Признак нормы: `score >= threshold_`. Загружайте только доверенные NPZ.

## API и конфигурация

```python
import numpy as np
from knp_oneclass import create_model, read_config, load_model, KNPBackend

cfg = read_config('examples/config.toml')
model = create_model(**cfg['model'])
x = np.loadtxt('normal.csv', delimiter=',', ndmin=2)
model.fit(x)
model.save('detector.npz')
restored = load_model('detector.npz')
scores = KNPBackend('altai').score(restored, x)
print(np.where(scores >= restored.threshold_, 1, -1))
model.reset()  # удаляет обученное состояние, сохраняет гиперпараметры
```

`train` читает `[model]`, `automl` — `[automl]`. Разрешены TOML и JSON, например `{"model":{"architecture":"population","missing":"median"}}`. Явные флаги CLI имеют приоритет. Для V1 используйте `prototype`, без импутации, для V2 — `population`, для V3 — `hybrid`. Параметры секции соответствуют конструктору. Фабрика для prototype по умолчанию задаёт `activation_threshold="auto"`; прямой конструктор сохраняет старое значение. `backend` в `[model]` относится к HybridSNN в Python; у `predict` в CLI свой `--backend` (по умолчанию altai). `missing="median"` заменяет пропуски статистиками нормы. Полностью пустой столбец в обучении недопустим.

## Подбор и калибровка

Используйте независимые файлы: обучение на норме, калибровка порога, выбор параметров и отложенный тест. Не делите фрагменты одной записи между файлами. Проверка совпадения целых матриц не исключает частичных пересечений.

```bash
knp-oneclass automl normal.csv --config examples/config.toml --calibration cal.csv --validation val.csv --cal-labels cal_y.csv --val-labels val_y.csv --output best.npz
knp-oneclass calibrate normal_cal.csv --model detector.npz --target-fpr 0.05 --output adjusted.npz
```

Для `calibrate` без меток передайте отдельную норму, с `--labels` нужны оба класса ±1. Для `automl` передавайте обе колонки меток или ни одной. Без меток нужны только нормы, оценка не измеряет обнаружение аномалий. Байесовский поиск по конечному набору V1–V3 использует CPU; при `verify_altai=true` кандидаты с несовпадением откликов AltAI на валидации не выбираются. С `n_jobs=2` одновременно оцениваются до двух кандидатов. В Python: `opt = AutoML(**cfg["automl"]).fit(train, cal, val, y_cal, y_val)` после `from knp_oneclass import AutoML`. Результаты — `opt.results_`, `opt.best_estimator_`, `opt.best_params_`, `opt.best_score_`.

## Расширение и границы

Интерфейсы `Encoder.transform(x)` и `Backend.score(model, x)` задают контракты. `RateEncoder(center, scale)` реализует V2, с `width` — V3. Кодировщик встроенных моделей определяется архитектурой, произвольная подмена в сохранённой модели не поддержана. Для нового класса унаследуйте `Detector`, сохраните параметры конструктора в одноимённых атрибутах, определите `fit`, `predict`, `decision_function(x, backend=...)`, `save` и классовый `load`. В NPZ задайте строку `kind`, совпадающую с именем `register_model("my_detector", MyDetector)`. Регистрация нужна в каждом процессе перед `create_model` или `load_model`; конфигурация не импортирует плагины. Новые классы не попадают в AutoML автоматически. Режимы `partial_fit`, заморозка и перенос состояния V4 в этом выпуске не реализованы.

## Переносимая модель

```bash
# Машина обучения, без SDK
knp-oneclass train normal.csv --architecture hybrid --output detector.knpmodel
knp-oneclass inspect detector.knpmodel
# Либо конвертация доверенного архива старой версии
knp-oneclass export trained.npz --output converted.knpmodel
# Машина с KNP и новой версией Python-пакета
knp-oneclass predict test.csv --model detector.knpmodel --backend altai --output predictions.csv
```

В Python: `model.export("detector.knpmodel", metadata={"dataset":"HTRU2"})`, затем `inspect_model(path)` и `load_model(path)` из `knp_oneclass`. Выход `.knpmodel` поддерживают `train`, `search`, `automl`, `calibrate`. Порядок и смысл входных столбцов должны совпадать с обучением. `save()` остаётся методом для NPZ. Экспорт не перезаписывает файл.

Формат 1: несжатый ZIP до 2 МиБ. `manifest.json` — версия, профиль altai-2, протокол и пользовательские метаданные; `architecture.json` — вид сети, число признаков, скрытых нейронов и тактов; `encoder.json` — смещение V1 либо центр, масштаб, обработка пропусков и для V3 ширина; `weights.npz` — веса int16 и пороги активации uint16 (little endian); `calibration.json` — порог нормы; `checksums.json` — SHA-256 остальных пяти файлов. Версия фиксирует кодирование и выходной слой V3 (пороги 2, 4, 6). Передаются параметры инференса, не обучающие выборки, история поиска или состояние оптимизатора. Для продолжения эксперимента храните конфигурацию отдельно. По умолчанию загруженная модель нацелена на AltAI.

Загрузчик проверяет состав, размеры, контрольные суммы и ограничения `oneclass_runner`. Поддерживаются возбуждающие связи 0–255, консервативное ограничение на сумму весов нейрона и порог — 32767. Несовместимую сеть отклоняем без изменения весов. Это проверка профиля эмулятора, не запуск устройства. Контрольные суммы не подтверждают автора файла. Используйте доверенный источник, не добавляйте секреты или строки датасета в метаданные.

## Качество обнаружения и бюджет ложных тревог

`-1` — аномалия, `+1` — норма. Чем выше число спайков, тем ближе объект к норме. При равенстве порогу тревоги нет. Сначала разделите данные по источникам. Не используйте контроль для подбора.

```python
import numpy as np
from knp_oneclass import AutoML, anomaly_metrics

opt = AutoML(objective="recall", constraints={"fpr": 0.05})
opt.fit(train, cal, val, y_cal, y_val)
model = opt.best_estimator_
model.export("detector.knpmodel")
scores = model.decision_function(test, backend="numpy")  # локальная проверка, не AltAI
print(anomaly_metrics(y_test, np.where(scores >= model.threshold_, 1, -1), scores))
```

```bash
knp-oneclass automl train.csv --calibration cal.csv --validation val.csv \
  --cal-labels y_cal.csv --val-labels y_val.csv --objective recall --max-fpr 0.05 --output detector.knpmodel
knp-oneclass predict test.csv --model detector.knpmodel --backend altai --output pred.csv
knp-oneclass metrics pred.csv --labels y_test.csv
```

`metrics` читает два столбца label,score с заголовком или без него и отдельный столбец меток без заголовка. Нужны оба класса. Recall — доля найденных аномалий, precision — доля верных тревог (0 без тревог), FPR — доля нормы с ложной тревогой. Вывод включает TP/FP/TN/FN, F1, F2, Fβ, accuracy и balanced accuracy. С откликами также доступны ROC-AUC, PR-AUC по трапециям и AP по ступеням. Одинаковые отклики объединяются.

Для AutoML и калибровки V2/V3: `objective` = `f2` (по умолчанию), `f_beta` с `beta` > 0, `recall`, `precision`, `f1` или `balanced_accuracy`. Например, `--objective f_beta --beta 3`. F2 сильнее штрафует пропуски, но сам по себе не ограничивает ложные тревоги. `constraints = { fpr = 0.05 }` в секции `[automl]` соответствует `--max-fpr 0.05`. Порог выбирается на калибровке, при равенстве оценок берётся меньший. AutoML повторно проверяет ограничение на валидации без перестройки порога. Если все кандидаты отклонены, поиск завершается ошибкой; причины — в `results_`. На новых данных FPR не гарантирован. Без меток используйте только норму и `target_fpr`, а не `constraints`. Для GridSearch и RandomSearch задавайте `scoring`; ограничение FPR при поиске с отдельной калибровкой реализовано в AutoML.
