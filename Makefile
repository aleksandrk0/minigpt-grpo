.PHONY: install test lint toy all

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check .

toy:
	python toy_train.py

all: lint test toy
