SHELL := /bin/bash
.PHONY: check lint unit build docker integration sanitize
check: lint unit build
lint:
	ruff check .
	ruff format --check .
	mypy src
	clang-format --dry-run -Werror cpp/*.cpp cpp/*.hpp
	bash -n run.sh
unit:
	python -m pytest tests/unit --cov=knp_oneclass --cov-report=term-missing
build:
	python -m build
docker:
	docker build --network none -t knp-oneclass:framework .
integration: docker
	./run.sh test
sanitize:
	docker build --network none --build-arg SANITIZE=ON -t knp-oneclass:sanitize .	docker run --rm --network none --entrypoint python3 knp-oneclass:sanitize -m unittest discover -s tests/integration -p test_digits.py