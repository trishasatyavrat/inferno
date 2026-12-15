CXX      := c++
CXXFLAGS := -std=c++17 -Wall -Wextra -O2

SRC   := src/tensor.cpp src/half.cpp src/int8.cpp src/pool.cpp src/ops.cpp src/model.cpp src/checkpoint.cpp src/generate.cpp src/tokenizer.cpp
HDRS  := src/tensor.h src/half.h src/int8.h src/pool.h src/ops.h src/model.h src/checkpoint.h src/generate.h src/tokenizer.h
TESTS := tests/test_tensor.cpp

build/test_tensor: $(SRC) $(TESTS) $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) $(TESTS) -o $@

.PHONY: test clean pymodule pytest bench bench-e2e bench-decode inferno weights quality

build/test_half: $(SRC) tests/test_half.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) tests/test_half.cpp -o $@

build/test_int8: $(SRC) tests/test_int8.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) tests/test_int8.cpp -o $@

test: build/test_tensor build/test_half build/test_int8
	./build/test_tensor
	./build/test_half
	./build/test_int8

# Build the Python extension module into build/ using the project venv.
# -undefined dynamic_lookup is the macOS way to leave Python symbols
# unresolved until import time.
PY := .venv/bin/python
pymodule: $(SRC) src/bindings.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -fPIC -undefined dynamic_lookup \
		$$($(PY) -m pybind11 --includes) \
		$(SRC) src/bindings.cpp \
		-o build/inferno_core$$($(PY)-config --extension-suffix 2>/dev/null || $(PY) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

# Run the Python-side correctness harness (needs `make pymodule` first).
pytest: pymodule
	$(PY) tests/test_vs_torch.py
	$(PY) tests/test_tokenizer.py
	$(PY) tests/test_quality.py

build/bench_matmul: $(SRC) bench/bench_matmul.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) bench/bench_matmul.cpp -o $@

bench: build/bench_matmul
	./build/bench_matmul

# Per-op breakdown of one decode step: where the time actually goes.
build/bench_decode: $(SRC) bench/bench_decode.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) bench/bench_decode.cpp -o $@

bench-decode: build/bench_decode
	./build/bench_decode 64

# End-to-end: inferno vs PyTorch on the full 124M model (needs .venv).
bench-e2e: pymodule
	$(PY) bench/bench_e2e.py

# The command-line tool: build/inferno <weights.bin> <token ids...>
build/inferno: $(SRC) src/main.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) src/main.cpp -o $@

inferno: build/inferno

# Download + convert the released GPT-2 small weights (~548 MB) into
# weights/gpt2.bin and its tokenizer into weights/tokenizer.bin.
# One-time; needs huggingface_hub + safetensors in .venv.
weights:
	$(PY) tools/export_gpt2.py

# Text quality of float32 vs float16 vs int8 on the real checkpoint.
quality: pymodule
	$(PY) tools/quality.py

clean:
	rm -rf build
