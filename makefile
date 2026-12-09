# Common tasks. `make run` reproduces the paper (see README.md); the rest are for development.

CONFIG ?= paper.toml

.PHONY: help dep dep-check format format-check typing test check run

help:
	@echo "make dep           install the locked dependencies (uv sync)"
	@echo "make dep-check     check that uv.lock matches pyproject.toml"
	@echo "make format        format and fix lint issues (ruff)"
	@echo "make format-check  check formatting and lint without changing files"
	@echo "make typing        type-check the package (ty)"
	@echo "make test          run the tests (pytest)"
	@echo "make check         dep-check, format-check, typing and test"
	@echo "make run           run every step of the paper: bash verify.sh \$$CONFIG (default paper.toml)"

dep:
	uv sync

dep-check:
	uv lock --check

format:
	uv run ruff format cyborg_lm tests
	uv run ruff check --fix cyborg_lm tests

format-check:
	uv run ruff check cyborg_lm tests
	uv run ruff format --check cyborg_lm tests

typing:
	uv run ty check cyborg_lm

test:
	uv run pytest -q

check: dep-check format-check typing test

run:
	bash verify.sh $(CONFIG)
