.PHONY: check fmt test

check:  ## lint, format and the tests (no Isaac Sim, no Blender): seconds
	@uvx ruff check .
	@uvx ruff format --check .
	@uv run pytest -q

fmt:
	@uvx ruff check -q --fix . ; uvx ruff format -q .

test:
	@uv run pytest -q
