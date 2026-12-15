# inferno

GPT-2 inference in C++ with no PyTorch and no ML libraries. It loads the
released GPT-2 small weights, runs every layer with math I wrote myself,
and generates text. Then I made it fast, and checked every change
against PyTorch.

**Why:** under every AI framework sit the same few operations, mostly
matrix multiplication. I wanted to see exactly what runs when a language
model writes a word.

## Status

Works end to end. The forward pass matches PyTorch at the real
124M-parameter shape. The CLI tokenizes a prompt, generates with a KV
cache (greedy, temperature or top-k, seeded) and streams text back.

- matmul is ~90x faster than the naive loop (SIMD + a thread pool)
- the KV cache is ~12x faster than recomputing every step
- storing weights as float16 or int8 cuts memory traffic:
  88 → 135 → 155 tok/s
- a full forward pass is still ~10x slower than PyTorch

Next: check text quality on the real checkpoint for float16 and int8
(`make quality`: perplexity, top-1 agreement with float32, and a greedy
continuation from each). So far every accuracy number is on random weights.

- [x] Tensor type (float32, row-major), naive matmul, tests
- [x] Python bindings (pybind11) and a fuzzing harness against PyTorch
- [x] Matmul speed-ups: loop order, cache blocking, SIMD, each benchmarked
- [x] LayerNorm, softmax, GELU (checked at GPT-2 sizes, including the
      50257-wide vocabulary)
- [x] Multithreading across output rows
- [x] Causal multi-head attention (fused QKV, 12 heads)
- [x] MLP, transformer block, full forward pass at the 124M config
- [x] Weight file format, loader, exporter from the released checkpoint
- [x] Generation: greedy, temperature, top-k, streaming, seeded
- [x] Byte-level BPE tokenizer in C++ (exact round trip, tiktoken cross-check)
- [x] KV cache
- [x] End-to-end benchmark against PyTorch CPU (`make bench-e2e`)
- [x] Column-split threading for one-token matmuls (decode 20 → 15.6 ms)
- [x] Persistent thread pool with 4x oversubscribed chunks (16.7 → 10.4 ms)
- [x] Fused attention that reads the KV cache in place (11.0 → 9.7 ms)
- [x] Per-op decode profile: weight matmuls are 88% of a token, memory-bound
- [x] float16 weights (`--fp16`)
- [x] int8 weights (`--int8`), one scale per output channel
- [x] Quality check: perplexity and top-1 agreement vs float32 (`make quality`)
- [ ] Run it on the real checkpoint (needs `make weights`)
- [ ] Memory traffic around the matmuls: per-head copies, per-call allocations
- [ ] One custom CUDA/Triton kernel (Colab)

## Benchmarks

Square matmul, Apple Silicon, `-O2`, N=512 (`make bench`):

| variant | GFLOP/s | vs naive |
|---|---|---|
| naive triple loop (i-j-k) | 1.8 | 1.0x |
| loop reordered (i-k-j) | 22.4 | 12.4x |
| cache blocked (64x64 tiles) | 19.0 | 10.5x |
| SIMD (NEON) + register blocking | 24.5 | 13.6x |
| SIMD + 11 threads (rows split) | 136.4 | ~70x |
| + persistent pool, 4x oversubscribed chunks | 200.3 | **~90x** |

Full 124M model (`make bench-e2e`, torch 2.13 CPU, median of 4 runs):

| | inferno | torch |
|---|---|---|
| forward pass, 64 tokens | 257-336 ms | 28-33 ms |
| decode step, 64-token KV cache | 9.8 ms | - |
| generate 32 tokens, full recompute | 7.1 tok/s | 44.9 tok/s |
| generate 32 tokens, KV cache | 87.8 tok/s | - |
| + float16 weights | 135.1 tok/s | - |
| + int8 weights | 154.6 tok/s | - |

What the numbers say:

- **PyTorch is still ~10x faster per forward pass.** Its matmuls come from
  a tuned BLAS. Mine are hand-written.
- **Smaller weights are the biggest decode win.** Decode is memory-bound,
  so float16 (half the bytes) gave 1.55x. int8 halves the bytes again but
  only adds 1.14x: widening int8 to float costs instructions, and the
  non-matmul 12% of a token didn't get faster.
- **int8 is faster but rougher.** At random weights it moves the logits up
  to 13% of their spread (float16: 0.3%), and 1 row in 36 picked a
  different top token. float32 stays the default until the real-checkpoint
  test is done.
- **Two matmul results went the wrong way.** Cache blocking was slower than
  a plain loop reorder, because at N=512 the matrices already fit in
  cache. The first SIMD version was slower than no SIMD, because it
  reloaded C on every iteration. Keeping a 1x16 strip of C in registers
  fixed it.
- **Threads hurt small matrices.** Threading is 4.6x at N=512 but loses at
  N=64, where starting threads costs more than the work. At N=1024 it
  sagged until I cut 4x more chunks than threads: with one fixed slice
  each, the job waited on whichever thread landed on an efficiency core.

Details in [docs/LEARNING.md](docs/LEARNING.md).

## Build and test

```bash
make test          # C++ tests: matmul variants, float16, int8
make bench         # matmul variants, GFLOP/s each
make bench-e2e     # full model against PyTorch
make bench-decode  # where the time goes in one decode step
make pytest        # every op and the full model against PyTorch (needs .venv)
make weights       # one-time: download GPT-2 small (548 MB) -> weights/gpt2.bin
make quality       # perplexity of float32 / float16 / int8 on the real model
make inferno       # the CLI:
                   # ./build/inferno weights/gpt2.bin --prompt "The capital of France is"
                   # flags: --n --temp --top-k --seed --no-cache --fp16 --int8 --tokenizer
```

Needs a C++17 compiler (clang on macOS works out of the box). The Python
harness needs a venv with torch, numpy and pybind11.

## Layout

- `src/tensor.h/.cpp`: tensor type and float32 matmul kernels
- `src/half.h/.cpp`, `src/int8.h/.cpp`: float16 and int8 weight storage
  and their kernels
- `src/pool.h/.cpp`: persistent thread pool (`parallel_for`)
- `src/ops.h/.cpp`: LayerNorm, softmax, GELU, attention, MLP
- `src/model.h/.cpp`: GPT-2 wiring
- `src/checkpoint.h/.cpp`: weight file format and loader
- `src/main.cpp`: CLI. `src/bindings.cpp`: Python bridge
- `tools/export_gpt2.py`: Hugging Face checkpoint -> `weights/gpt2.bin`
  and `weights/tokenizer.bin`
- `tests/`: C++ tests and the PyTorch fuzzing harness
- `bench/`: matmul, decode-profile and end-to-end benchmarks
- `docs/LEARNING.md`: my lab notebook, one entry per step

## Not covered

Training, GPUs (until the CPU path is fast), and any model other than
GPT-2 small.
