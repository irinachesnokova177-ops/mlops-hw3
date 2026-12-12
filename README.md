Запуск из чистого клона

Необходимо установить Docker Desktop, Python 3.10 или новее, Git и Ollama.

Загрузить языковую модель:

ollama pull qwen3:4b-instruct-2507-q4_K_M

Проверить конфигурацию локальной модели. При первоначальной настройке нового окружения:

python3 tools/local_llm.py configure --model qwen3:4b-instruct-2507-q4_K_M --context 16384

Запустить окружение и загрузить данные:

make up
make model
make seed
make health


Использование агента

make chat

Интерактивный клиент поддерживает создание диалогов, повтор запросов, управление памятью, подготовку и подтверждение обращений.

Приложение: http://127.0.0.1:9000

Swagger API: http://127.0.0.1:9000/docs

Jaeger: http://127.0.0.1:16686

Автоматические проверки

make test
make agent-test
make search-check
make memory-check
make ticket-check
make ticket-fault-check

Оценка качества

make eval CONFIG=baseline
make eval CONFIG=candidate

В эксперименте сравниваются две версии агента. Candidate отличается дополнительной инструкцией по формулированию поисковых запросов.

Каждый из 36 оценочных сценариев выполняется дважды для каждой версии. Результаты включают как успешные, так и неуспешные попытки.


Нагрузочные тесты

make load CONFIG=baseline CONCURRENCY=1
make load CONFIG=baseline CONCURRENCY=4
make load CONFIG=baseline CONCURRENCY=8

Проверка выпуска и отката

make release-check
make demo-update
make release-demo
make release-gate

Решение о выпуске принимается по сохранённым результатам эксперимента. Обнаруженные ошибки и ограничения описываются в итоговом отчёте.

Команда make clean предназначена для удаления локальных данных проекта. Перед её использованием необходимо ознакомиться с соответствующей целью в Makefile.

Секреты, локальные базы данных и скачанные веса моделей в репозиторий не включаются.