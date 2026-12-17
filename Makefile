JOBS ?= 4
PYTHON ?= uv run --no-project --python '>=3.10' --with-requirements requirements.txt python

.PHONY: build serve demo bench test
build: build/score

build/score: score.cpp CMakeLists.txt
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
	cmake --build build --target score --parallel $(JOBS)

serve: build
	$(PYTHON) decision.py --serve $(ARGS)

demo: build
	$(PYTHON) decision.py $(ARGS) < examples/refund.json

bench: build
	$(PYTHON) bench/evaluate.py $(ARGS)

test:
	$(PYTHON) -m unittest discover -s tests
