.PHONY: help venv install-dev lint type test format precommit

help:
	@echo "Targets:"
	@echo "  venv         Create .venv"
	@echo "  install-dev  Install dev dependencies"
	@echo "  format       Autoformat with ruff"
	@echo "  lint         Lint with ruff"
	@echo "  type         Typecheck with mypy"
	@echo "  test         Run tests"
	@echo "  precommit    Run pre-commit hooks"

venv:
	python -m venv .venv
	. .venv/bin/activate && python -m pip install -U pip

install-dev:
	python -m pip install -U pip
	python -m pip install -e ".[dev]"

format:
	ruff format .
	ruff check . --fix

lint:
	ruff format . --check
	ruff check .

type:
	mypy src tests

test:
	pytest

precommit:
	pre-commit run --all-files

