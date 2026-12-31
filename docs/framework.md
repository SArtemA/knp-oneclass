# knp-oneclass 0.4.0: локальная работа

Нужен Python 3.11 или новее. Из корня `python -m pip install .` устанавливает библиотеку и CLI. Wheel не включает KNP, системные библиотеки и `oneclass_runner`. Исполнитель ищется в PATH, переменная KNP_RUNNER задаёт путь явно. Для проверки используйте `knp-oneclass doctor --backend altai` и отдельно `--backend cpu`. Команда передаёт через runner два контрольных образца и завершается с кодом 1 при недоступности или неожиданном отклике. Проверка одного бэкенда не подтверждает работоспособность другого. Используется векторный порог с дополнительным тактом доставки, ожидаемый ответ — `[0, 12]`. Не используйте `KNP_REFERENCE=1` для doctor. У старого скалярного протокола V1 нет такта доставки: на этой же пробе наблюдались 11 спайков на CPU и 12 на AltAI.

## Docker

Если образ `knp-oneclass:sklearn` уже подготовлен по README, сборка не требует сети. В `data` положите числовые CSV без заголовка с одинаковыми колонками; `normal.csv` содержит только норму (для примера минимум 6 строк, 2–512 признаков). Не затирайте старые файлы: CLI требует новый путь результата.

```bash
docker build --network none -t knp-oneclass:0.4.0 .
run() { docker run --rm --network none --cpus 2 --user "$(id -u):$(id -g)" -v "$PWD/data:/data" knp-oneclass:0.4.0 "$@"; }
run doctor
run train /data/normal.csv --config examples/config.toml --output /data/model.npz
run predict /data/test.csv --model /data/model.npz --output /data/scores.csv
KNP_IMAGE=knp-oneclass:0.4.0 ./run.sh test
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
