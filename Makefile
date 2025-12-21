.PHONY: demo fast-demo test

demo:
	@echo "Running full demo (may be slow). Use FAST=1 make fast-demo for a quicker run."
	./scripts/run_demo.sh

fast-demo:
	@echo "Running fast demo (short training run)"
	FAST=1 ./scripts/run_demo.sh

test:
	python -m pytest -q
