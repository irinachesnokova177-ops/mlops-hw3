.PHONY: up health seed test down clean

up:
	python3 tools/prepare.py
	python3 tools/prepare_tickets.py
	docker compose build domain
	docker compose up -d --no-build --wait

health:
	curl --fail --silent --show-error http://127.0.0.1:9000/health
	@echo

seed:
	docker compose exec -T domain python -m app.store < data/service_state.json
	docker compose exec -T app python -m app.knowledge seed < data/knowledge.jsonl

test:
	python3 tools/validate_data.py
	python3 -m unittest discover -s tests -v

down:
	python3 tools/eval_stack.py down
	docker compose down

clean:
	@echo "Будут удалены БД основного и оценочного стендов этого проекта и кэш модели поиска. Ollama и отчёты на диске сохранятся. Для подтверждения введите DELETE"
	@read answer && test "$$answer" = DELETE && python3 tools/eval_stack.py clean --confirm-delete && docker compose down --volumes

.PHONY: model search-check

model:
	docker compose exec -T app python -m app.embeddings download

search-check:
	python3 tools/check_step10.py

.PHONY: chat llm-check agent-test

chat:
	python3 tools/chat.py

llm-check:
	python3 tools/check_step11.py

agent-test:
	docker compose exec -T app python -m unittest discover -s tests_agent -v

.PHONY: memory-check memory-reindex

memory-check:
	python3 tools/check_step12.py

memory-reindex:
	docker compose exec -T app python -m app.memory rebuild

.PHONY: ticket-check ticket-fault-check

ticket-check:
	python3 tools/check_step13.py

ticket-fault-check:
	docker compose exec -T app python -m unittest discover -s tests_agent -p test_tickets.py -v

.PHONY: ticket-dialog-check

ticket-dialog-check:
	python3 tools/check_step13_fix.py

CONFIG ?= baseline
CONCURRENCY ?= 4
SPLIT ?= eval
REPEATS ?= 2

.PHONY: experiment-freeze experiment-check eval review review-import load release-check release-eval release-recommend release-gate release-switch release-demo demo-update report

experiment-freeze:
	python3 tools/experiment.py freeze $(if $(filter 1,$(NEW)),--new,)

experiment-check:
	python3 tools/experiment.py verify

eval:
	python3 tools/evaluate.py --config "$(CONFIG)" --split "$(SPLIT)" --repeats "$(REPEATS)" $(if $(strip $(RESUME)),--resume "$(RESUME)",)

review:
	@test -n "$(RUN)" || (echo 'Укажите RUN="reports/eval/папка-запуска"' && exit 1)
	python3 tools/eval_review.py build "$(RUN)"

review-import:
	@test -n "$(RUN)" && test -n "$(FILE)" || (echo 'Укажите RUN="reports/eval/папка-запуска" FILE="путь-к-оценкам.json"' && exit 1)
	python3 tools/eval_review.py import "$(RUN)" "$(FILE)"

load:
	python3 tools/load.py --config "$(CONFIG)" --concurrency "$(CONCURRENCY)"

release-check:
	python3 tools/release.py functional

release-eval:
	python3 tools/evaluate.py --config "$(CONFIG)" --split eval --repeats 2 --subset release

release-recommend:
	python3 tools/release.py recommend

release-gate:
	python3 tools/release.py gate

release-switch:
	python3 tools/release.py switch --config "$(CONFIG)"

release-demo:
	python3 tools/release.py demo

demo-update:
	python3 tools/demo_update.py

report:
	python3 tools/report.py $(if $(strip $(AUTHOR)),--author "$(AUTHOR)",)
