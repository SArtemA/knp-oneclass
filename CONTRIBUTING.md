# Разработка

Создайте ветку от `main` и отдельное виртуальное окружение Python 3.11 или 3.13. Установите `python -m pip install -e '.[dev]'`. Запустите `make check`: Ruff, mypy, clang-format, синтаксис Bash, pytest с отчётом покрытия и сборка wheel/sdist. Покрытие быстрых тестов не включает KNP. В GitHub Actions нет доступа к локальному SDK. Артефакты CI не публикуются в PyPI.

Перед слиянием запустите `make integration` на машине с образом `knp-oneclass:sklearn` и доступом к Docker. Сборка запускает CTest. Укажите версию SDK, результаты проверки CPU и AltAI-2 и тестов CLI в PR. Форматирование: `ruff check --fix .`, `ruff format .`, `clang-format -i cpp/*.cpp`.

`make sanitize` собирает отдельный образ с AddressSanitizer и UBSan и проверяет CPU. Для проверки AltAI выполните:

```bash
docker run --rm --network none --entrypoint python3 knp-oneclass:sanitize -m unittest discover -s tests/integration -p test_v2.py
```

В локальном SDK 2.0.0 с AltAI 1.0.3 ASan сообщил `new-delete-type-mismatch` при выполнении через `libknp-altai-backend.so` (стек содержит `snn::MappingCore`). Причина не локализована окончательно. Обычная сборка проходит тесты; это не означает отсутствия ошибок памяти. Не отключайте проверку ради зелёного статуса.

Не добавляйте данные, веса, логи и токены. Используйте отдельный PR в свой форк. До слияния укажите, какие проверки не были выполнены.
