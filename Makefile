.PHONY: install test lint format run chat eval data docker

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests && ruff check --fix src tests

run:
	uvicorn socratic.api:app --reload --port 8000

chat:
	socratic chat

eval:
	python -m socratic.evaluate

data:
	python -m socratic.simulate

docker:
	docker compose up --build
