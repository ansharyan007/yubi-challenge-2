IMAGE := yubi-valuation:local

.PHONY: build run test benchmark
build:
	docker build -t $(IMAGE) .

run: build
	docker run --rm --mount "type=bind,source=$(CURDIR),target=/work" $(IMAGE) python -m src.cli demo --output /work/output/demo

test: build
	docker run --rm $(IMAGE) python -m pytest -q

benchmark: build
	docker run --rm --mount "type=bind,source=$(CURDIR),target=/work" $(IMAGE) python -m src.cli benchmark --output /work/output/benchmark
