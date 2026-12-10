# Learning Log

Running lab notebook: each day — what we built, what the concepts are,
why they matter, and where to learn more. Written to be understood by
me in an interview, not just executed.

---

## Day 1 (2026-08-21): Tensor + naive matmul

**What we built:** a `Tensor` class (an n-dimensional grid of floats
stored in one flat array) and a deliberately naive matrix multiply,
with hand-checked tests.

**The concepts:**

- **Why a flat array, not nested vectors?** A 2D grid could be
  `vector<vector<float>>`, but each row would live somewhere different
  in memory. One contiguous block means element `(i, j)` is at index
  `i * num_cols + j` ("row-major" layout) — and, critically, that
  walking through it in order matches how the CPU's cache prefetches
  memory. Every speedup later in this project depends on this choice.
  This is EECS 112 cache material, now as a design decision we made.

- **Why is matmul THE operation?** A transformer layer is, almost
  entirely, matrix multiplications (attention scores, projections, the
  MLP). GPT-2 small spends the overwhelming majority of its compute in
  matmul — so making one function fast makes the whole model fast.
  That asymmetry is why GPUs exist.

- **Why write the slow version first?** The naive triple loop is easy
  to verify by hand (see the test's 2x2 worked example). It becomes
  the *oracle*: every clever optimized version must produce the same
  numbers. Fast-but-wrong is worthless; this is the
  correctness-baseline-first discipline.

- **The planted flag:** our loop order (i-j-k) reads matrix B down its
  columns — jumping `N` floats at a time through memory, which defeats
  the cache. We wrote it anyway. When we reorder loops and measure the
  difference in a few days, the speedup will be the architecture
  lecture, live.

**Do now:**
1. `make test` — see it pass.
2. Read `src/tensor.cpp` top to bottom; confirm the `i * shape_[1] + j`
   indexing makes sense by computing where `(1,2)` lands in a 2x3.
3. In the test file, change one expected value and rerun — watch it
   fail, then revert. (Trusting tests means having seen them fail.)

**Resources:**
- "What every programmer should know about memory" (Drepper) — §3-4,
  skim for the cache hierarchy picture
- 3Blue1Brown "Essence of linear algebra" ep. 4 (matrix multiplication
  as composition) — the geometric intuition behind the triple loop
- The GPT-2 paper's architecture section comes later; not yet needed

---

## Day 2 (2026-08-24): Python bindings + the PyTorch oracle

**What we built:** `src/bindings.cpp` — a pybind11 module that lets
Python call our C++ matmul — and `tests/test_vs_torch.py`, which checks
our result against PyTorch's on 8 fixed + 200 random shapes.
`make pytest` builds and runs it.

**The concepts:**

- **Why bindings at all?** PyTorch is itself "Python API, C++ engine."
  Our project mirrors that shape: the engine stays C++, and Python
  becomes the test/experiment cockpit. The `.so` file the build
  produces is a compiled library Python imports like a normal module.

- **The oracle pattern.** We don't hand-check 128x128 matrices; we let
  a battle-tested implementation (PyTorch) be the answer key, and fuzz
  against it with random shapes and a *fixed seed* (failures must be
  reproducible to be debuggable). Every optimization from here on has
  to keep this green — fast-but-wrong is worthless.

- **Why `allclose` and not `==`?** Floating-point addition isn't
  associative: (a+b)+c can differ from a+(b+c) in the last bits.
  Different summation orders → tiny differences → we compare within
  tolerance (rtol/atol), which is standard practice in numerics.

- **Toolchain war stories (real, worth retelling):** (1) The first
  build died with "incompatible architecture (have arm64, need
  x86_64)" — the Anaconda Python was an *Intel* build running under
  Rosetta emulation on this Apple Silicon Mac; native C++ can't load
  into an emulated process. (2) The Homebrew Python replacement
  crashed on a missing libexpat symbol — its bottle expected a newer
  system library than this macOS has. Fix: `uv`-managed Python — a
  self-contained build with zero system dependencies. Lessons:
  architectures must match end-to-end, and pinning/isolating toolchains
  per-project (.venv, uv) is how you make builds reproducible.

**Do now:**
1. `make pytest` — watch the harness pass.
2. In `tests/test_vs_torch.py`, change RTOL to 1e-9 and rerun — see
   float32 reality fail the test, then revert. (Know *why* the
   tolerance exists, don't just accept it.)
3. Read `bindings.cpp`: find where NumPy data is copied into our
   Tensor and back out.

**Resources:**
- pybind11 docs: "First steps" + the NumPy section
- "What Every Computer Scientist Should Know About Floating-Point
  Arithmetic" (Goldberg) — skim §1.5 on rounding; pairs with the
  RTOL experiment

---

## Day 3 (2026-09-02): Making it fast — and being wrong twice first

**What we built:** three optimized matmul variants (`matmul_reordered`,
`matmul_blocked`, `matmul_simd`), a benchmark harness reporting GFLOP/s
(`make bench`), and tests asserting all four implementations agree.

**Measured on this machine (Apple Silicon, -O2), N=512:**

| variant | GFLOP/s | vs naive |
|---|---|---|
| naive (i-j-k) | 1.8 | 1.0x |
| loop reordered (i-k-j) | 22.4 | 12.4x |
| cache blocked (64x64 tiles) | 19.0 | 10.5x |
| SIMD + register blocking | 24.5 | **13.6x** |

**The concepts:**

- **Why the reorder alone gives 12x.** The naive i-j-k loop walks *down*
  a column of B. Memory comes in ~64-byte cache lines, so a column walk
  fetches a whole line and uses 4 bytes of it, then evicts it. Swapping
  to i-k-j walks *along* a row of B instead: every byte of every fetched
  line gets used. Identical arithmetic, ~12x the throughput - the entire
  difference is memory access pattern. This is EECS 112 cache material
  paying off in one number.

- **Blocking LOST to the plain reorder. That was not the plan.** Tiling
  should help by keeping the working set cache-resident - but at N<=512
  the matrices already mostly fit, so tiling added loop overhead and
  interfered with the compiler's own optimization of the simple inner
  loop, for no cache benefit it wasn't already getting. Kept in the repo
  because the result is real: blocking pays off at sizes where the data
  genuinely does not fit, and pretending otherwise would be dishonest.

- **My first SIMD attempt was slower than doing nothing clever.**
  Version one broadcast a_ik and did four FMAs per instruction - and
  came in *below* the plain reordered loop. Diagnosis: the inner loop
  loaded C from memory, did one FMA, and stored C back, every single
  iteration. The bottleneck was never arithmetic, it was memory traffic,
  so adding arithmetic throughput fixed nothing. The rewrite holds a
  1x16 strip of C in four NEON registers across the *entire* k loop -
  one load and one store per strip instead of per k - and that version
  is the fastest of the four. Lesson worth keeping: profile the actual
  bottleneck before optimizing the thing you assume is the bottleneck.

- **Why `-O2` matters to the comparison.** The compiler auto-vectorizes
  the simple reordered loop already, which is why beating it required
  register blocking rather than just "using SIMD." Hand-written
  intrinsics are not automatically faster than a compiler; they win only
  when they express something the compiler cannot infer.

**Do now:**
1. `make bench` on your machine - numbers will differ, the ordering
   should not.
2. Change the block size in `matmul_blocked` (try 16, 32, 128) and
   re-run. The curve has a peak; find roughly where.
3. Read the two SIMD versions in git history (`git log -p src/tensor.cpp`)
   and locate the load/store that made version one slow.

**Resources:**
- Drepper, "What Every Programmer Should Know About Memory" §6.2 (cache
  optimization) - the blocking theory, including when it does not help
- ARM NEON intrinsics reference: `vfmaq_f32`, `vld1q_f32`, `vdupq_n_f32`
- Agner Fog's optimization manuals, ch. on memory access - the general
  form of "memory traffic, not FLOPs, is usually the ceiling"

---

## Day 4 (2026-09-09): The transformer's other three operations

**What we built:** `src/ops.h` / `src/ops.cpp` - LayerNorm, softmax,
and GELU - exposed to Python and verified against PyTorch. With matmul,
these are *every* operation GPT-2 performs. Nothing else is needed to
run the model; the rest is wiring.

**The concepts:**

- **Why a separate ops.cpp.** `tensor.h` owns the container and matmul,
  which change for *performance* reasons. These layers change when the
  *architecture* does. Different reasons to change means different
  files - that is the whole content of "separation of concerns," and
  it is a design question interviewers ask about.

- **LayerNorm, in words.** For each token's feature vector: subtract
  the mean, divide by the standard deviation, then scale and shift by
  learned parameters gamma and beta. It keeps activations in a sane
  range as they flow through 12 stacked blocks. Note it normalizes each
  *row* independently - one token at a time, never across the batch.

- **Softmax's max subtraction is not optional.** Softmax is
  exp(x)/sum(exp(x)), but exp(1000) overflows float32 to infinity and
  the result becomes NaN. Subtracting the row maximum first is
  algebraically a no-op (the factor cancels top and bottom) and
  numerically the difference between working and not. There is a test
  in the harness that feeds it logits of 1000 specifically to prove
  the guard works.

- **GELU: matching the approximation matters.** GPT-2 was trained with
  the *tanh approximation* of GELU, not the exact erf version. Torch's
  default `gelu` is the erf one, so comparing against it made our
  correct code look wrong until the test asked for
  `approximate="tanh"`. Reproducing a model means reproducing its
  arithmetic exactly, approximations included.

- **The bug worth remembering: float32 accumulators drift.** The first
  layernorm passed every shape except 64x50257 - GPT-2's vocabulary
  width - where it diverged from PyTorch by 6.8e-05. Cause: summing
  50,257 float32 values loses low-order bits on every single addition,
  and the error compounds. Fix: accumulate the mean and variance in
  `double` while keeping the data in float32. General rule: **a
  reduction over many elements needs an accumulator wider than the
  elements.** This is exactly why the harness tests real GPT-2
  dimensions instead of only small toy shapes - the bug is invisible
  at 16 columns.

- **Variance formula choice.** We compute the mean of squared
  deviations, not `E[x^2] - E[x]^2`. The second is one pass and looks
  cleverer, but it subtracts two large nearly-equal numbers, which
  catastrophically cancels. Two passes, correct answer.

**Do now:**
1. `make pytest` - all four ops verified.
2. Revert the double accumulators in `layernorm` to float and rerun.
   Watch only the 50257-wide case fail. That is the bug, reproduced.
3. In `check_gelu`, drop `approximate="tanh"` and see how far the erf
   version differs. That gap is why the detail matters.

**Resources:**
- The GPT-2 paper + Karpathy's nanoGPT `model.py` - compare our ops to
  the reference implementation line by line
- "Why does softmax subtract the max?" - any numerical-stability write-up
- Kahan summation (Wikipedia) - the more sophisticated answer to the
  accumulator problem we solved with `double`

---

## Day 5 (2026-09-18): Multithreading - the last CPU lever

**What we built:** `matmul_threaded` - the SIMD kernel with the rows of
C divided across threads (`std::thread`, one per core by default). The
SIMD inner loop was pulled out into `simd_rows(A, B, C, K, N, i0, i1)`
so both `matmul_simd` and the threaded version run *identical* code;
the only difference is who calls it with which row range. The benchmark
gained a threaded column, an N=1024 row, and a block of GPT-2-shaped
cases, because square matrices are a proxy and (T x 768) @ (768 x 2304)
is the real workload.

**Measured (Apple Silicon, 11 hardware threads, -O2):**

| N | naive | reordered | simd | threaded |
|---|---|---|---|---|
| 64 | 2.1 | 26.5 | 43.8 | **9.7** (slower!) |
| 128 | 2.1 | 35.9 | 35.3 | 36.0 |
| 256 | 1.9 | 26.3 | 30.6 | 94.6 |
| 512 | 2.0 | 27.6 | 29.8 | **136.4** |
| 1024 | - | 27.2 | 24.8 | 81.6 |

GPT-2 shapes: at T=1 (generating one token) threading buys nothing
(19.7 vs 21.4 GFLOP/s); at T=64 it is 2.6x; at T=1024 it is 4-5x.

**The concepts:**

- **Why rows, and why no locks.** Row i of C depends on row i of A and
  *all* of B. Two threads never write the same element of C, and
  concurrent *reads* of A and B are always safe. So each thread gets a
  contiguous slice of rows and there is nothing to synchronize until
  `join()`. This is the textbook "embarrassingly parallel" shape; the
  data-race question that makes threading hard does not arise here,
  and it is worth being able to say exactly why.

- **Threading made N=64 slower.** Spawning a thread costs tens of
  microseconds; a 64x64 matmul is a few microseconds of work. The
  function guards against this (at least 16 rows per thread, never
  more threads than that allows) but at N=64 that still means 4
  threads for ~8us of work each. Real libraries keep a persistent
  thread *pool* to avoid paying the spawn cost per call - that is the
  next optimization if this ever matters, and knowing *why* it would
  help is the point.

- **N=1024 dropped from 136 to 82 GFLOP/s.** Every one of the 11
  threads streams through the whole of B (4 MB at N=1024) for each of
  its rows. Eleven threads pulling the same 4 MB through a shared
  cache and memory bus compete for bandwidth; at N=512, B is 1 MB and
  fits comfortably. The fix would be cache blocking *combined with*
  threading, so each thread's working set of B stays small - the tiling
  idea from Day 3 that lost on its own becomes necessary once threads
  multiply the memory traffic. Optimizations interact; the benchmark
  table is how you find out.

- **T=1 is the generation bottleneck and threads do not help it.**
  When the model generates one token at a time, every matmul is
  (1 x 768) @ (768 x N): one row of C, nothing to split. Throughput
  there is bounded by reading the weight matrix from memory once per
  token - memory bandwidth, not compute. This is why inference engines
  obsess over weight size (quantization) and batching, and why a KV
  cache matters: it is the thing that keeps generation from
  recomputing T rows when only one is new.

**Do now:**
1. `make bench` - confirm threaded loses at 64 and wins at 512 on your
   machine.
2. Change `min_rows_per_thread` to 1 and re-run; watch the small-N
   column get worse. Then try 64.
3. Explain out loud why two threads writing to *different rows* of the
   same `std::vector<float>` is safe. (Hint: the vector's memory does
   not move once allocated, and no thread resizes it.)

**Resources:**
- cppreference `std::thread` + `std::thread::hardware_concurrency`
- "Amdahl's law" (any source) - why the T=1 case cannot be helped
- Drepper §6.4 (multi-threaded optimizations) - bandwidth contention

---

## Day 6 (2026-09-18): Attention - the operation the model is named after

**What we built:** `attention()` in `src/ops.cpp` - causal multi-head
self-attention, one full GPT-2 attention layer - plus the two small
pieces it needs, `linear()` (x @ w + b) and `add()` (the residual
connection). Verified against a from-scratch PyTorch reference at seven
shapes including GPT-2 small's real dimensions (C=768, 12 heads), and
against a *causality* property test.

**The concepts:**

- **What attention computes, in one sentence per step.** For each token,
  produce a query, a key, and a value vector (`linear` with the fused
  `w_qkv`). Score every (token i, token j) pair by the dot product of
  q_i and k_j. Mask out j > i. Softmax each row so the scores become
  weights summing to 1. Each token's output is the weighted sum of the
  value vectors. Do this 12 times in parallel on 64-dim slices ("heads")
  and concatenate. Project once more. Every line of the C++ maps to one
  of those sentences.

- **Why the 1/sqrt(64) scale.** A dot product of two 64-dim vectors with
  unit-variance entries has variance 64; feeding numbers that large into
  softmax makes it one-hot and kills the gradient signal the model was
  trained with. Dividing by sqrt(head size) restores unit variance. It is
  in the original "Attention Is All You Need" paper for exactly this
  reason.

- **The causal mask is -inf, not 0.** Setting a score to 0 would give
  future tokens a *nonzero* weight after softmax (exp(0) = 1). Setting it
  to -inf makes exp(-inf) = 0 exactly. Our softmax subtracts the row max
  first, and the diagonal is never masked, so the max is always finite
  and the -inf entries become clean zeros. The `check_causality` test
  proves it: perturb the last token, and every earlier output row is
  bit-for-bit unchanged.

- **The test needed realistic weight scale to be meaningful.** With
  unit-scale random weights the scores are huge, softmax saturates to
  one-hot, and a wrong implementation can agree with the reference by
  accident because everything rounds to "attend to yourself". Scaling
  weights by 1/sqrt(C), as trained networks are, keeps the softmax in
  its sensitive range where bugs show. Test inputs are part of the test.

- **K^T is materialized on purpose.** A transposed slice is copied into a
  fresh (hs, T) tensor so Q @ K^T can go through the same `matmul_threaded`
  as everything else. The copy is O(T x hs); the matmul it feeds is
  O(T x T x hs). Paying a small copy to reuse one fast kernel beats
  writing a second strided kernel - a tradeoff worth being able to defend.

- **The dtype bug was in the test, not the C++.** `1.0 / np.sqrt(C)` is
  a NumPy float64 *scalar*, and under NumPy 2's promotion rules a NumPy
  scalar promotes a float32 array to float64, where a plain Python float
  would not. Our binding silently force-casts back to float32, so the
  C++ side was fine; PyTorch refused to multiply float32 by float64 and
  that is what surfaced it. Lesson: know your library's type-promotion
  rules, and know that they changed in NumPy 2.

**Do now:**
1. `make pytest` - attention agrees at 7 shapes.
2. In `attention()`, change the mask condition to `j >= i` and rerun.
   The diagonal is now masked and row 0 has *no* valid entries - what
   happens to the softmax? (Read the output; it is a NaN lesson.)
3. Hand-compute attention for T=2, C=2, one head, with weights of your
   choosing. Compare against `inferno_core.attention`.

**Resources:**
- "The Illustrated Transformer" (Jay Alammar) - the pictures for every
  step above
- Karpathy, "Let's build GPT" (video) - attention written the same long
  way as our reference test
- "Attention Is All You Need" §3.2.1 - the scaling argument, two
  paragraphs

---

## Day 7 (2026-09-18): The whole model - GPT-2 forward pass, verified

**What we built:** `mlp()`, `transformer_block()`, and `gpt2_forward()`
(`src/model.h/.cpp`), plus `matmul_bt` (A @ B^T) for the language-model
head. `inferno_core.GPT2(config, params_dict).forward(tokens)` runs the
entire network - embeddings, 12 blocks, final LayerNorm, logits - and
matches a from-scratch PyTorch reference at random weights, both on a
2-layer toy and on the real 124M-parameter GPT-2 small shape. The
argmax (the predicted next token) agrees exactly.

Every operation in the model now exists and is verified. What is left
is *data* (real weights) and *speed* (generation).

**The concepts:**

- **The whole model in five lines.** `x = wte[tok] + wpe[pos]`; twelve
  times `x = x + attn(ln1(x)); x = x + mlp(ln2(x))`; `x = lnf(x)`;
  `logits = x @ wte^T`. That is GPT-2. Everything else in the repo is
  making those lines fast or proving them right. Being able to write
  this on a whiteboard from memory is the bar.

- **Residual stream.** Every sublayer *adds* to x instead of replacing
  it. Think of x as a running 768-channel "notebook" each block writes
  into; information from the embedding can reach block 12 untouched.
  Without this, stacking 12 blocks would not train (vanishing
  gradients). It is also why `add()` is its own op: it is not glue, it
  is the architecture.

- **Pre-norm vs post-norm.** GPT-2 applies LayerNorm *before* attention
  and MLP (pre-norm); the original 2017 Transformer applied it after.
  Pre-norm trains more stably and is what every modern LLM uses. Get
  the order wrong and the outputs are plausible-looking garbage that
  only a reference comparison catches - which is exactly what the test
  is for.

- **Weight tying and why we needed a transposed matmul.** The output
  head that scores all 50,257 tokens reuses the *input* embedding table
  `wte` (50257 x 768). Reading it as (768 x 50257) would need a copy of
  154 MB, so instead `matmul_bt` computes A @ B^T directly. And here is
  the nice part: C[i][j] = dot(row i of A, row j of B) - *both* rows are
  contiguous, so the "naive" loop is already cache-friendly. The
  problem that made Day 3 hard (walking down columns) does not exist in
  this shape. Layout decides everything.

- **`matmul_bt` splits work differently at T=1.** During generation the
  head is (1 x 768) @ (768 x 50257)^T: one row of output, 38M
  multiply-adds. Splitting rows gives one thread everything, so for tiny
  M it splits *columns* instead (each thread takes a slice of the
  vocabulary). Same kernel, different partition; the test hits every
  branch on purpose ({1, 768, 50257} is in the shape list).

- **`Tensor() = default` was needed the moment a struct held tensors.**
  A `GPT2Weights` with twelve blocks of named tensors has to be built
  incrementally by a loader, which means empty slots must exist first.
  A small C++ lesson: a class with no default constructor cannot be a
  member of an aggregate you fill in later.

- **Testing at the real size, again.** The 2-layer toy catches wiring
  bugs fast; the 124M-config run catches anything that only appears at
  768 channels, 12 heads, and a 50257-wide head (recall the Day 4
  LayerNorm drift). It costs about a second. Tolerances are looser
  (2e-3) because 12 blocks of float32 accumulate more rounding than one
  op - but the argmax must still agree exactly, because that is what
  the user sees.

**Do now:**
1. `make pytest` - watch the full-config check pass.
2. Swap the order in `transformer_block` to post-norm (`ln1(x + attn(x))`)
   and rerun: the toy test fails. That is the whole difference between
   two architectures, in one line.
3. On paper, count GPT-2 small's parameters from the shapes in
   `model.h`. You should land near 124M; most of it is in the MLPs and
   `wte`.

**Resources:**
- Karpathy's nanoGPT `model.py` - our `torch_gpt2` in the test is a
  flattened version of it; read them side by side
- "On Layer Normalization in the Transformer Architecture" (Xiong et
  al. 2020) - the pre-norm paper, abstract + figure 1 is enough
- Press & Wolf, "Using the Output Embedding to Improve Language Models"
  - the weight-tying paper, one page of reading

---

## Day 8 (2026-09-18): A file format, a loader, and a binary

**What we built:** `src/checkpoint.h/.cpp` - inferno's own weight file
format ("INFR" v1) and the C++ loader for it; `tools/export_gpt2.py` -
downloads the released GPT-2 small checkpoint from the Hugging Face Hub
and rewrites it in that format (`make weights`); and `src/main.cpp` -
the `inferno` command-line binary that loads a file, runs the forward
pass, and prints the top-5 next tokens (`make inferno`). The Python
class gained `GPT2(path)` and the harness round-trips a toy model
through the file: loader output is bit-for-bit equal to the dict-built
model.

**Not done today, on purpose:** the actual 548 MB download. It is one
command (`uv pip install huggingface_hub safetensors && make weights`),
but pulling half a gigabyte is a decision to make with eyes open, not
something a build script does silently. Everything up to that line is
tested without it.

**The concepts:**

- **Why invent a format instead of reading safetensors in C++?** Two
  reasons. First, zero dependencies on the C++ side: the loader is 100
  lines of `ifstream::read`, and the binary has no library to link.
  Second, understanding: writing a format forces you to answer what a
  weight file *is* - a header saying the shape of the model, then named
  tensors, each with its dimensions and a flat run of float32. That is
  all safetensors or GGUF are, with more engineering (alignment,
  mmap-ability, dtype variety). Ours is the minimum that is still
  *self-describing*.

- **Self-describing beats positional.** Tensors could have been dumped
  in a fixed order with no names, saving a few bytes. Instead each
  carries its name and shape, and the loader checks both against what
  the config implies (`take(tensors, "h.3.mlp.c_fc.w", {768, 3072})`).
  A wrong file now says *which* tensor is wrong and *how*. Silent
  misloads - reading the MLP weights into the attention slot - would
  produce plausible garbage that only a reference test catches, and
  there is no reference once the weights are real.

- **The rename that is not a transpose.** Hugging Face stores GPT-2's
  linear layers as `Conv1D` with weight shape (in, out) - a historical
  quirk of the original TensorFlow release. PyTorch's `nn.Linear` is
  (out, in). Because inferno adopted (in, out) on Day 6, the exporter
  is a pure rename: `attn.c_attn.weight` -> `attn.c_attn.w`, bytes
  untouched. Choosing the weight layout early, to match the data you
  will actually load, is what made this day short.

- **What gets dropped.** `h.N.attn.bias` in the checkpoint is not a
  bias; it is the causal-mask buffer (a triangle of ones) that the HF
  implementation stores as a tensor. `lm_head.weight` is the same
  memory as `wte.weight` (tied). Neither is a parameter and the
  exporter skips both. Knowing what is in a checkpoint and why is part
  of knowing the model.

- **One `read()` per tensor.** The loader reads each tensor's bytes
  straight into the `Tensor`'s storage: no element loop, no temporary.
  500 MB arrives at disk speed. This works *because* the tensor is one
  contiguous float array - the Day 1 decision, again.

- **The binary has an error path.** A missing or malformed file prints
  a specific message and exits 1; a good file prints load time, layer
  count, and parameter count before doing anything else. Tools that
  tell you what they loaded are tools you can trust when the output
  looks wrong.

**Do now:**
1. `make pytest` (round-trip) and `make inferno`, then run it on a toy
   file: `.venv/bin/python -c` the snippet from the test to write one.
2. Open a toy `.bin` in `xxd | head` and find the magic, the version,
   the config, and the first tensor name.
3. When ready for real weights:
   `uv pip install huggingface_hub safetensors && make weights`, then
   `./build/inferno weights/gpt2.bin 464 3290 318` (that is "The
   capital of"). Token 1578 ("France") should not be far from the top.

**Resources:**
- safetensors format spec (one page) - compare header design to ours
- GGUF spec (llama.cpp) - the same idea, production-grade
- Hugging Face `modeling_gpt2.py`, the `Conv1D` class docstring - why
  the weights are (in, out)

---

## Day 9 (2026-09-18): Generation - and a seed bug the test found

**What we built:** `src/generate.h/.cpp` - `sample_next()` (greedy,
temperature, top-k) and `generate()` (the autoregressive loop, with a
streaming callback). The CLI now generates: `./build/inferno w.bin --n 20
--temp 0.8 --top-k 40 --seed 1 <ids>`, printing each token as it lands.
Python: `GPT2.generate(prompt, max_new, temperature, top_k, seed)` and
`sample_next(logits, ...)`. Five properties are tested on the toy model:
greedy equals an argmax loop written in Python, same seed reproduces,
`top_k=1` equals greedy, top-k never draws outside the top k, cold
temperature collapses to the argmax while hot spreads, and the context
window is a hard stop.

**The concepts:**

- **Generation is a loop around forward.** Run the model on the prompt,
  take the *last* row of logits (the prediction for what comes next),
  pick a token, append it, run again. That is all. Everything the model
  "says" comes out one token at a time from this loop, which is why
  chat UIs stream.

- **This version wastes almost all its work.** Every step recomputes
  logits for *every* position and throws away all but the last row.
  Generating T tokens costs 1 + 2 + ... + T = O(T^2) forward rows. The
  CLI prints "full recompute each step" on purpose - it is the baseline
  the KV cache will be measured against, and the tok/s number is the
  before picture.

- **Temperature, in one line.** Divide the logits by T before softmax.
  T -> 0 makes the largest logit dominate (greedy); T = 1 is the model's
  own distribution; T > 1 flattens it toward uniform. The test checks
  the two ends: T=0.05 over 200 seeds produced at most 2 distinct
  tokens, T=3 produced at least 10.

- **Top-k is the coherence knob.** A 50257-way softmax always puts a
  little mass on nonsense; sampled often enough, nonsense appears. Keep
  only the k highest logits (`partial_sort`, O(V log k)) and the tail is
  gone. k=1 is greedy; k=0 means "no cut". Top-p (nucleus) is the
  smarter cousin and is a ten-line addition if wanted.

- **The seed bug.** The RNG is xorshift32, chosen because it is four
  lines and bit-identical on every platform (std::mt19937 is portable,
  but `std::uniform_real_distribution` on top of it is *not*). The first
  version seeded it directly with the user's number - and the test
  "400 draws at top-k=5 should hit several tokens" failed: every draw
  picked the top token. Reason: xorshift's first output from seed 1 is
  270369, out of 4.29 billion, so u = 0.00006 on every seed from 1 to
  400. Small seeds have small bits, and one xorshift round does not
  spread them. Fix: hash the seed through murmur3's finalizer first
  (`seed_rng`). Two lessons: PRNGs need warm-up or seed mixing, and a
  property test ("draws should vary") catches what reading the code
  did not.

- **Reproducibility is a feature, not a test convenience.** Same seed,
  same prompt, same weights - same text, on any machine. That is what
  makes a generation bug reportable. It is why the RNG is hand-rolled
  rather than borrowed from the standard library's non-portable
  distributions.

**Do now:**
1. `make inferno`, write a toy checkpoint (see Day 8), and run with
   `--temp 0` twice, then `--seed 1` and `--seed 2`.
2. Revert `seed_rng` to `return seed;` and run `make pytest` - watch the
   top-k test fail. Then print the first `u` for seeds 1, 2, 3 and see
   why.
3. Compute by hand the O(T^2) cost: for a 20-token prompt and 100
   generated tokens, how many token-rows does this loop push through
   the model in total? (Answer: sum of 20..119.) The KV cache makes it
   119.

**Resources:**
- Holtzman et al., "The Curious Case of Neural Text Degeneration" - the
  nucleus-sampling paper; §3 explains why pure sampling goes wrong
- Marsaglia, "Xorshift RNGs" (2003) - four pages, the whole generator
- Karpathy's `llm.c` sampler (`sample_softmax`) - same design, in C

---

## Day 10 (2026-09-18): The tokenizer - text in, text out

**What we built:** `src/tokenizer.h/.cpp` - GPT-2's byte-level BPE
tokenizer in C++, reading a compact "INFT" file that `make weights` now
also produces from the released `vocab.json` + `merges.txt`. The CLI
takes `--prompt "text"` and streams decoded text; Python gets
`Tokenizer(path).encode/decode`. Tests: 13 pre-tokenizer cases against
the regex's behavior, a toy vocabulary whose merges are worked by hand,
an exact round-trip property over UTF-8 and emoji, and a cross-check
against `tiktoken` that runs automatically once the real files exist.

**The concepts:**

- **Three stages, each simple.** (1) Pre-tokenize: split text into
  chunks - a word with its leading space, a number, a run of
  punctuation, a whitespace run. (2) BPE each chunk: start from one
  token per *byte*, then repeatedly merge the adjacent pair with the
  lowest rank in the learned merge list until nothing merges. (3)
  Concatenate the ids. Decoding is just concatenating each id's bytes.
  Merges never cross chunk boundaries, which is why "hel lo" cannot
  become "hello" - the test checks that.

- **"Byte-level" is why there is no unknown token.** The base
  vocabulary is all 256 byte values, so *any* input - Chinese,
  emoji, binary junk - tokenizes and round-trips exactly. The cost is
  that unusual text takes many tokens. GPT-2's `vocab.json` shows bytes
  as printable characters (space is `Ġ`) because JSON is text; the
  exporter undoes that mapping so the C++ sees real bytes.

- **What a merge rule really is.** `merges.txt` line 0 is `Ġ t`: the
  most frequent adjacent pair in the training corpus. Rank = order
  learned = priority at encode time. Stored in our file as (id_a, id_b)
  because the merged token's bytes are just a+b, and the loader
  verifies that a+b exists in the vocabulary - a corrupt file fails at
  load, not mid-generation.

- **The regex, by hand.** GPT-2's pre-tokenizer is one regex with
  Unicode classes (`\p{L}`), which `std::regex` cannot do. So it is
  hand-written: contractions first (`'s`, `'re`... lowercase only - a
  real quirk, "I'M" tokenizes differently from "I'm"), then
  optional-space + letters / digits / punctuation, then whitespace with
  the `\s+(?!\S)` rule: in "two  spaces", the first space is its own
  chunk and the second attaches to "spaces". The approximation: every
  non-ASCII byte counts as a letter. Correct for accented words and
  CJK; wrong for non-ASCII *punctuation* like curly quotes, which the
  regex would split off. The tiktoken cross-check will show exactly
  where, once the real vocab is present.

- **Decoding can split a character.** A token's bytes may be *part* of
  a multi-byte UTF-8 character; decoding one token at a time can emit
  an invalid prefix. That is why `decode` returns raw bytes and Python
  does the UTF-8 decoding, and why the CLI's streamed output looked
  like `��` on random weights - not a bug, a property of byte-level
  tokenization that real UIs handle by buffering.

- **The test that cannot run yet is still in the file.** The tiktoken
  comparison skips with a message when `weights/tokenizer.bin` is
  absent, rather than being left out. When the download happens, the
  verification is already waiting. Write the test before the data.

**Do now:**
1. `make pytest` - both tokenizer stages pass.
2. On paper, BPE "hello" with the toy merges from `test_tokenizer.py`
   and check your sequence of intermediate states against the comment.
3. After `make weights`: `uv pip install tiktoken`, rerun `make pytest`
   and read the cross-check line. Then
   `./build/inferno weights/gpt2.bin --prompt "The capital of France is" --temp 0`.

**Resources:**
- Karpathy, "Let's build the GPT Tokenizer" (video) - byte-level BPE
  from scratch, the same algorithm as ours
- Sennrich et al. 2016, "Neural Machine Translation of Rare Words with
  Subword Units" - the original BPE-for-NLP paper, §3.2
- OpenAI's original `encoder.py` (gpt-2 repo) - 100 lines; ours is a
  translation of it

---

## Day 11 (2026-09-18): KV cache, and the honest benchmark

**What we built:** `KVCache` (`model.h`) - per-layer K and V for every
position seen so far - `attention_cached()`, an incremental
`gpt2_forward(model, new_tokens, cache)`, and a generation loop that
prefills the prompt once and then pushes *one row* through the model
per token. Plain `attention()` is now the cached version with a
throwaway cache, so the Day 6 tests cover both. `--no-cache` keeps the
old loop for comparison. And `make bench-e2e`: inferno against PyTorch
on the full 124M model.

**Measured (Apple Silicon, 11 threads; torch 2.13 CPU, 5 threads):**

| | inferno | torch |
|---|---|---|
| forward, 64 tokens | 358 ms | 35 ms |
| generate 32 tokens, full recompute | 7.63 s (4.2 tok/s) | 0.80 s (39.9 tok/s) |
| generate 32 tokens, KV cache | 0.79 s (40.5 tok/s) | - |
| decode step (1 token, 64 cached) | 20 ms | - |

The cache is a 9.7x speedup on our own baseline. Against PyTorch we
are 10x slower per forward pass, and our cached loop only ties torch's
*uncached* loop. That is the true state of the project and it belongs
in the README as written.

**The concepts:**

- **What the cache stores and why it is enough.** In attention, token
  i needs K and V for every token 0..i. Those depend only on each
  token's own input to the layer - not on what comes after - so once
  computed they never change. Cache them per layer (12 x 2 x (n_ctx x
  768) floats = 75 MB at full context) and a new token needs only its
  *own* Q, K, V plus a read of the cache. The prompt is "prefilled" in
  one parallel pass; every token after it costs one row.

- **Why 9.7x and not more.** Full recompute for 16+32 tokens pushes
  16+17+...+47 = 1008 rows through the model; the cache pushes 16 + 32
  = 48. That is 21x less work, but a single-row matmul is far less
  efficient than a 47-row one (T=1 cannot use threads: one row, nothing
  to split - Day 5's table showed 20 GFLOP/s at T=1 vs 88 at T=1024).
  Less work at lower efficiency lands at ~10x. Both effects are in the
  Day 5 numbers if you look.

- **Decode is memory-bound, and we are not at the floor.** Each token
  reads all 496 MB of weights once. At 20 ms per token that is 25 GB/s;
  this machine's memory can deliver several times that. The gap is
  that (1 x 768) @ (768 x 3072) runs on one thread because
  `matmul_threaded` splits rows and there is one row. `matmul_bt`
  already splits columns for tiny M (the LM head); `matmul_threaded`
  should too. That is the next optimization and it is worth an
  estimated 3-4x on decode - the number to beat is 20 ms.

- **Why torch is 10x faster on the forward pass.** Its matmul is
  Apple's Accelerate BLAS: hand-tuned kernels near 1 TFLOP/s on this
  chip versus our 136 GFLOP/s peak - and ours is the *peak*; attention
  at T=64 runs many small matmuls, each with a Tensor allocation, a
  slice copy, a K^T copy. The Day 3 lesson applies at a larger scale:
  the arithmetic is not the bottleneck, the memory traffic around it
  is. Fusing the per-head copies away and reusing buffers is the
  second-next optimization.

- **Ties are honest results.** "Our cached loop matches PyTorch's
  uncached loop" is a fair sentence; "we match PyTorch" is not. An
  interviewer who knows this domain will ask what torch does with a
  cache (HF `generate` uses one) and the answer is "it would be
  several times faster than us." Saying so first is the credibility.

- **The refactor that made this small.** Because `attention()` became
  `attention_cached()` with an empty cache, the incremental path and
  the batch path are the same 60 lines. One implementation, two
  callers, one test suite. If they had been two copies, they would
  have drifted.

**Do now:**
1. `make bench-e2e` - your numbers will differ; the ratios should not.
2. `./build/inferno /tmp/toy261.bin --prompt "hello" --n 30` with and
   without `--no-cache` - on a toy model the difference is small; ask
   why (hint: what dominates when the weights are tiny?).
3. Sketch the column-split for `matmul_threaded` when M is small - each
   thread computes C[:, j0:j1]. What does it need that the row split
   did not? (Answer: each thread reads *all* of A, but A is one row.)

**Resources:**
- "Efficiently Scaling Transformer Inference" (Pope et al. 2022) §3 -
  the prefill/decode split and why decode is memory-bound
- llama.cpp's `ggml` KV cache discussion (issues/wiki) - the same
  structure, production-grade
- Apple Accelerate BLAS docs - what 1 TFLOP/s of tuned kernels looks
  like from the outside

---

## Day 12 (2026-09-28): Threading the decode step - and hitting spawn overhead

**What we built:** `matmul_threaded` now splits *columns* when there
are too few rows to split (M=1 during decode). The NEON kernel became
`simd_tile(A, B, C, K, N, i0, i1, j0, j1)` - a row range *and* a column
range - and both partitions call it. New test shapes cover the column
path at real decode sizes.

**Measured:**

| | before | after |
|---|---|---|
| (1 x 768) @ (768 x 3072) | 25.9 GFLOP/s | 38.7 GFLOP/s |
| decode step, 64-token cache | 20.2 ms | 15.6 ms |
| generate 32 tokens (KV cache) | 40.5 tok/s | 53.6 tok/s |

**The concepts:**

- **Why columns.** With one output row there is nothing to divide by
  row. But every thread can own a strip of columns: thread t computes
  C[0, j0:j1], reading only its slice of each row of B. The work is
  memory-bound (streaming 496 MB of weights per token), so the goal is
  several cores pulling from memory simultaneously. Strips are
  multiples of 16 so each thread's inner loop stays on the register-
  blocked NEON path with no partial strips.

- **Only 1.45x, not 4x - and why.** A decode step makes about 60
  matmul calls (12 layers x 5 each), and every call spawns 11 threads
  and joins them. Thread creation is tens of microseconds; the matmul
  itself is ~100 us at these sizes. Spawn cost is now a large fraction
  of each call. Day 5 predicted this: "real libraries keep a persistent
  thread pool." That is the next change - spawn once, hand out work,
  wait on a barrier - and it is worth an estimated further 1.5-2x on
  decode. Column splitting was still the right first move: it changed
  the *shape* of the parallelism; the pool changes its *cost*.

- **The threshold matters.** Splitting columns for tiny matmuls
  (attention's per-head (1 x 64) @ (64 x L) at short L) would be pure
  overhead, so the column path only engages above ~256K
  multiply-adds. Every threading decision in this file is now a
  measured threshold, not a guess.

**Do now:**
1. `make bench` - compare the T=1 rows to Day 5.
2. Count the matmul calls in one decode step from `model.cpp` and
   `ops.cpp`. Multiply by the number of threads. That is how many
   thread spawns one token costs today.
3. Sketch the thread pool: what does a worker wait on, and how does
   the caller know all strips are done?

**Resources:**
- "C++ Concurrency in Action" (Williams), ch. 9 - thread pools
- Any write-up on `std::barrier` / `std::latch` (C++20) - the
  synchronization the pool needs

---

## Day 13 (2026-10-05): The persistent thread pool - and a surprise from the efficiency cores

**What we built:** `src/pool.h` / `src/pool.cpp`: a pool of
`hardware_concurrency() - 1` worker threads created once per process,
and one function on top of it, `parallel_for(n_tasks, fn)`, which runs
`fn(0..n-1)` across the workers *and* the calling thread and returns
when every task is done. `matmul_threaded` and `matmul_bt` no longer
spawn threads; they call `parallel_for` with the same row/column
partitions as before. Then a second change the pool made possible:
**4x oversubscription** - ~4 chunks per thread instead of one, handed
out through an atomic counter.

**Measured (same machine, same session, random weights at the 124M shape):**

| | Day 12 (spawn per call) | pool, 1 chunk/thread | pool + 4x oversubscription |
|---|---|---|---|
| decode step, 64-token cache | 16.7 ms | 10.5 ms | **10.4 ms** |
| generate 32 tokens, KV cache | 62.7 tok/s | 77.2 tok/s | **84.7 tok/s** |
| (1 x 768) @ (768 x 3072) | 32.8 GFLOP/s | 46.2 | 44.4 |
| square N=512, threaded | 158 GFLOP/s | 160 | **200** |
| square N=1024, threaded | 106 GFLOP/s | **34** | **124** |
| weight traffic during decode | 30 GB/s | 47 GB/s | 48 GB/s |

Decode is 1.6x faster: the spawn overhead Day 12 predicted was real.
The N=1024 column is the interesting one - read on.

**The concepts:**

- **Spawn vs wake.** `std::thread` creation allocates a stack, asks the
  kernel for a thread, and schedules it: tens of microseconds, times 11
  threads, times ~60 matmuls per token. A pool pays that once. After
  that, publishing a job is one mutex-protected pointer store plus
  `notify_all`, and claiming a task is a single `fetch_add`.

- **The straggler race (why each job owns its counters).** The first
  draft kept `next` and `done` in the pool and reset them per job. Bug:
  a worker finishing job N does one final `fetch_add` on `next` - which
  may happen *after* the caller saw `done == n`, returned, and reset
  `next = 0` for job N+1. The straggler now holds task 0 of the new job
  but job N's function, whose captured pointers (A, B, C) are gone. Fix:
  every job is its own heap object (`shared_ptr<Job>`) with its own
  `fn` copy and counters; a straggler only ever touches the job it was
  handed, finds `next >= n_tasks`, and leaves. This is the standard
  shape of the bug in every hand-written pool - worth knowing cold.

- **Memory ordering, minimally.** Tasks write to C on worker threads;
  the caller reads C after `parallel_for` returns. The guarantee comes
  from `done.fetch_add(release)` in the worker and `done.load(acquire)`
  in the caller: everything the worker wrote before the release is
  visible after the acquire. `next` only needs `relaxed` - it is a
  ticket dispenser, not a publication of data.

- **Spin, then sleep.** During decode, jobs arrive every ~100 us. A
  worker that goes to sleep on the condition variable pays a futex
  sleep + wake (tens of us each way) per job - a large fraction of the
  work. So workers spin for a bounded budget (`kSpinIters` yields)
  checking the generation counter, and only then block. The bound is
  what keeps an idle process from pinning ten cores. The caller never
  sleeps while waiting: what remains is microseconds away.

- **Static chunks on heterogeneous cores - the N=1024 surprise.** With
  the pool but one chunk per thread, the square N=1024 case *fell* from
  106 to 34 GFLOP/s. Why would persistent threads be slower than fresh
  ones doing identical work? Because this chip has performance and
  efficiency cores. Fresh threads tend to land on P-cores; persistent
  workers get parked wherever the scheduler left them, some on E-cores.
  With one fixed slice per thread, the job finishes when the slowest
  slice finishes - and a 1024/11-row slice on an E-core is slow. The
  fix is not to fight the scheduler but to stop pre-assigning work:
  cut ~4x more chunks than threads and let the atomic counter hand them
  out. Fast cores take more chunks, slow cores take fewer, nobody
  waits. N=1024 went to 124 GFLOP/s - above the spawn version - and
  N=512 to 200. This is the difference between *static* and *dynamic*
  scheduling, and the lesson generalizes: on any machine with uneven
  cores, or any work with uneven chunks, dynamic wins.

- **Where the time is now.** Decode moves the 496 MB of weights
  through memory once per token at ~48 GB/s. Apple Silicon can sustain
  well over 100 GB/s, so we are not bandwidth-bound yet; the remaining
  cost is traffic *around* the matmuls - per-head copies in attention,
  per-call allocations of C and temporaries. That, not the kernel, is
  the next target.

**Do now:**
1. Read `Job::work()` and explain, in one sentence, why a worker that
   wakes up late cannot corrupt anything.
2. Set `oversub = 1` in `tensor.cpp`, run `make bench`, and watch the
   N=1024 row. Put it back.
3. Count the allocations in one decode step (`grep -n "Tensor .*({"`
   in `ops.cpp` and `model.cpp`). Each is a `std::vector` of floats,
   zero-filled. That is the Day 14 list.

**Resources:**
- "C++ Concurrency in Action" (Williams), ch. 9 - thread pools, and
  ch. 5 for release/acquire
- Apple, "Prioritize Work with Quality of Service Classes" - how macOS
  places threads on P and E cores
- "What Every Programmer Should Know About Memory" (Drepper), section 6 -
  bandwidth limits the next step runs into

---

## Day 14 (2026-10-14): Fused attention - stop copying the cache

**What we built:** the per-head attention loop is now one fused kernel.
`parallel_for` over (head, new token) pairs; each task reads its 64-float
query slice and walks the cached keys and values *in place*, computing
scores, softmax, and the weighted sum of values in one pass, and writes
its 64 outputs straight into the concatenated result. Gone: the per-head
copy of Q, the materialized K^T, the V slice, the (n x L) score tensor,
and every Tensor allocation inside the head loop. `slice_cols` is deleted.

**Measured (median of 3 runs each, same machine, same session):**

| | before | after |
|---|---|---|
| forward, 64 tokens | 254 ms | 242 ms |
| decode step, 64 cached | 11.0 ms | 9.7 ms |

**The concepts:**

- **What was being copied.** For every head at every layer, the old code
  built K^T by reading the cache column-wise into a new (64 x L) tensor,
  copied V into a (L x 64) tensor, then ran two general matmuls on them.
  At decode (n=1) those matmuls are a 1 x 64 by 64 x L dot product and a
  1 x L by L x 64 weighted sum: tiny work wrapped in large copies. The
  fused kernel does the same arithmetic reading the cache where it
  already lives.

- **Why only 5-12%.** Attention at T=64 is a small slice of the total;
  the weight matmuls (QKV, projection, MLP, LM head) dominate. This
  change removed overhead from the minor cost, which is exactly what
  profiling first would have predicted. Worth doing - it also removed
  ~50 allocations per layer - but the honest headline is modest.

- **Skipping masked work instead of masking it.** The old code computed
  every (i, j) score and then overwrote j > pos with -inf. The fused loop
  only visits j <= pos. During prefill that halves the score work; during
  decode it changes nothing (the one new token sees everything).

- **thread_local scratch.** Each task needs a buffer of L scores. A
  `std::vector` per task would be one heap allocation per (head, token).
  `thread_local` gives each pool worker one buffer for the life of the
  process, grown when L grows. Allocation moved out of the hot loop
  without any locking.

- **Benchmarks on a laptop are noisy.** Single runs swung by 15%, and
  PyTorch's own row moved from 22.6 to 38.9 tok/s between two runs. The
  table above is a median of three, before and after, back to back. One
  run is an anecdote.

**Do now:**
1. `make pytest` - attention still matches PyTorch on all seven shapes.
2. In the fused kernel, find the line that makes the causal mask
   unnecessary. (Hint: the loop bound.)
3. Count allocations per layer before and after: read the old version
   with `git show HEAD~1:src/ops.cpp`.

**Resources:**
- FlashAttention paper (Dao et al. 2022), §3.1 - the GPU version of this
  idea, adding tiling so the score row never leaves fast memory

---

## Day 15 (2026-10-14): Profile before optimizing - decode is at the memory floor

**What we built:** `bench/bench_decode.cpp` (`make bench-decode`) - times
every operation of one decode step at GPT-2 small's real shapes with 64
cached positions, and scales per-layer ops by 12 to show each one's
share of a token.

**Measured:**

| op | us/call | calls | share |
|---|---|---|---|
| mlp fc 768 -> 3072 | 135.6 | 12 | 24.0% |
| lm head 768 -> 50257 | 1425.0 | 1 | 21.0% |
| mlp proj 3072 -> 768 | 108.2 | 12 | 19.1% |
| qkv linear 768 -> 2304 | 98.7 | 12 | 17.5% |
| attention core (fused) | 59.0 | 12 | 10.4% |
| attn proj 768 -> 768 | 34.9 | 12 | 6.2% |
| gelu, layernorm, residual add | - | - | 1.8% |

Sum of parts: 6.8 ms. The end-to-end decode step measured 9.7 ms; the
gap is everything around the ops (Tensor allocation per call, the Python
binding in the e2e harness).

**The concepts:**

- **The four weight matmuls plus the head are 88% of a token.** Day 14
  optimized attention, which turns out to be 10%. That is the Day 3
  lesson again at a larger scale: find the bottleneck by measuring, not
  by guessing which code looks slow.

- **Those matmuls are already near the hardware limit.** Divide bytes by
  time. The MLP fc weights are 768 x 3072 x 4 bytes = 9.4 MB, read in
  135.6 us: 70 GB/s. The LM head is 154 MB in 1.43 ms: 108 GB/s. This
  laptop's memory bandwidth is in that range. At decode, each weight is
  used for exactly one multiply-add per token, so the matmul cannot run
  faster than the weights can be read. More threads, better SIMD, smarter
  loops: none of it moves a memory-bound number.

- **So the next lever is fewer bytes, not faster math.** Store the
  weights in float16 (half the bytes) or int8 (a quarter), convert to
  float32 in registers as they are used. That is what quantization in
  llama.cpp and every production inference engine is for. It is now the
  clear next project milestone, and the profile is the argument for it.

- **What I chose not to do.** The plan going in was an in-place residual
  add to avoid allocations. The table puts residual adds at 0.0% of a
  token. Shipping it would be activity, not progress. Not doing it is
  the result of the measurement.

**Do now:**
1. `make bench-decode`, then `./build/bench_decode 512`: watch only the
   attention row grow with context length. Everything else is fixed by
   the weights.
2. Compute GB/s for the qkv and mlp proj rows yourself.
3. Estimate the float16 decode time: halve the weight-matmul rows, keep
   the rest. That is the number the next milestone has to hit.

**Resources:**
- "Roofline model" (Williams et al., or any lecture notes) - the
  compute-bound vs memory-bound picture, one chart
- llama.cpp quantization docs (Q8_0, Q4_0) - what "fewer bytes" looks like

---

## Day 16 (2026-10-19): A float16 storage type

**What we built:** `src/half.h/.cpp` - `HalfMatrix` (a row-major matrix
of `__fp16`), `to_half` (NEON, 8 floats per instruction, round to
nearest even) and `to_float`. Tests: exact values round-trip exactly,
and 105k normally distributed weights round-trip with worst relative
error 4.9e-4. Nothing uses it yet; the kernels are next.

**The concepts:**

- **Why this, why now.** Day 15 showed the weight matmuls are 88% of a
  decode step and already read memory near the bus's limit. Halving the
  bytes per weight is the one lever left. Storage only: every multiply
  and every accumulator stays float32.

- **What a half is.** 16 bits: 1 sign, 5 exponent, 10 mantissa. About 3
  significant decimal digits, range +-65504. One rounding costs at most
  half a unit in the last place, a relative error of 2^-11 = 4.9e-4 for
  normal values. The test measures exactly that bound.

- **Subnormals are excluded from the bound on purpose.** Below ~6.1e-5 a
  half loses precision gradually. GPT-2 weights that small contribute
  almost nothing to any dot product, so the test skips them rather than
  pretending the bound holds there.

- **`#error` on non-ARM targets.** `__fp16` is an ARM type. The header
  refuses to compile elsewhere instead of silently falling back to
  something slower or wrong.

**Do now:** `make test`, then change the distribution's std to 1000 and
see which assertion fails (hint: 65504).

---

## Day 17 (2026-10-19): float16 matmul kernels

**What we built:** `matmul_h` (A float32 @ B half) and `matmul_bt_h`
(A float32 @ B^T, B half) in `src/half.cpp`, with the same row/column
partitioning as the float32 kernels. B is widened to float32 in
registers eight halves at a time (`vld1q_f16`, `vcvt_f32_f16`,
`vcvt_high_f32_f16`); all accumulation is float32. Tests compare each
kernel to the float32 matmul of the *same rounded weights* at decode,
prefill and ragged shapes, plus the full 1 x 768 @ (50257 x 768)^T head.
`make bench` gained a decode table.

**Measured (decode, M = 1):**

| shape | fp32 | fp16 | speedup |
|---|---|---|---|
| 768 -> 2304 (qkv) | 90.9 us | 59.9 us | 1.52x |
| 768 -> 3072 (mlp fc) | 130.8 us | 69.7 us | 1.88x |
| 3072 -> 768 (mlp proj) | 106.9 us | 62.6 us | 1.71x |
| 768 -> 768 (attn proj) | 38.1 us | 37.4 us | 1.02x |

**The concepts:**

- **The test isolates the kernel from the rounding.** Comparing fp16
  output to the original fp32 weights would mix two error sources:
  rounding the weights, and any kernel bug. Comparing to the fp32 matmul
  of `to_float(to_half(B))` - the same rounded values - leaves only
  summation-order noise, so a tolerance of 1e-4 can catch real bugs.
  Accuracy of the *model* under rounding is a separate test, next.

- **Why not a clean 2x.** Half the bytes would be 2x if the matmul were
  purely bandwidth-bound. The big shapes get 1.5-1.9x: some time is
  fixed cost (waking the pool, writing C) that bytes do not touch, and
  the widening instructions add work per element. The 768 x 768
  projection barely moves: at 2.4 MB of fp32 weights it was never
  bandwidth-bound in the first place, so halving the bytes changes
  little. The same shape lost GB/s as a result - fewer bytes in the
  same time.

- **Same thresholds as fp32.** The fp16 functions copy the Day 12/13
  partition rules exactly, so the comparison measures bytes, not a
  different threading strategy.

**Do now:** `make bench`, read the decode table, and compute the
expected per-token saving: sum (fp32 - fp16) x 12 layers for the three
big rows.

---

## Day 18 (2026-10-19): The model in float16

**What we built:** `to_half(model)` converts the four weight matrices in
every layer and the tied embedding/LM-head matrix `wte` to float16 and
frees the float32 copies. Together that is 98% of the parameters.
`attention_cached` and `mlp` became templates over the weight storage
(`Tensor` or `HalfMatrix`), explicitly instantiated for both, so there
is still one implementation of each layer. The full (uncached) forward
pass now runs through the same cached block with a throwaway cache, so
both paths share one code path too. CLI: `--fp16`. Python:
`GPT2.to_half()`, `is_half`.

**Measured accuracy (random weights, 12 tokens):**

| model | logit spread (std) | max change | top-1 agree | top-5 overlap |
|---|---|---|---|---|
| 2-layer toy | 0.114 | 0.0002 | 100% | 100% |
| GPT-2 small shape | 0.556 | 0.0019 | 100% | 100% |

The test asserts the max change stays under 1% of the spread, every top
prediction is unchanged, top-5 overlap is at least 90%, the cached half
path equals the full half path, and greedy generation on the toy is
token-for-token identical.

**The concepts:**

- **What stays float32, and why.** Embedding positions, LayerNorm
  parameters, biases, activations, and the KV cache are about 2% of the
  bytes. Converting them would save almost nothing and add rounding to
  the numbers every layer depends on most. Precision goes where the
  bytes are not.

- **Templates instead of copies.** The obvious way to add float16 was a
  second `attention_cached_h` and `mlp_h`. Two copies of attention would
  drift the first time one is changed. A template over the weight type
  plus an overloaded `linear` gives one source of truth, and explicit
  instantiation keeps the code in `ops.cpp` so compile times do not grow.

- **Random weights measure rounding, not quality.** These numbers say
  what float16 does to the arithmetic. Whether text quality holds on the
  real checkpoint is a different question, answered only after
  `make weights`. That test is not written yet, and the README says so.

**Do now:** `make pytest`, then read `run_block` in `model.cpp` and find
the one line that chooses float16 or float32.

---

## Day 19 (2026-10-19): What float16 bought, end to end

**What we built:** `make bench-e2e` now also runs the same model after
`to_half()` and reports generation speed and the decode step.

**Measured (median of 3 runs, random weights at GPT-2 small shape):**

| | fp32 weights | fp16 weights |
|---|---|---|
| generate 32 tokens, KV cache | 83.5 tok/s | 129.8 tok/s |
| decode step, 64 cached | 9.3 ms | 6.1 ms |

1.55x on generation, from halving the bytes the decode step reads.

**The concepts:**

- **The prediction held.** Day 15's profile said the weight matmuls
  were 88% of a token and memory-bound, so halving their bytes should
  cut most of that 88% by up to half. Day 17 measured 1.5-1.9x on those
  matmuls alone. End to end that lands at 1.55x, because the 12% that is
  not weight matmuls did not get faster. Profile, predict, measure, and
  the three agree: that is the whole method in one week.

- **Why the runs disagreed.** The third run measured fp32 decode at
  6.7 ms and fp16 at 3.6 ms, both far below the other two. Laptop
  benchmarks move with temperature, power state and background load.
  The median of three is the honest number; the best run would be a
  flattering one.

- **The open question, stated plainly.** All accuracy evidence so far
  is at random weights. On the released checkpoint, the test is whether
  the generated text changes. That needs the 548 MB download.

**Do now:** run `make bench-e2e` twice and note how much your own runs
disagree.

---

## Day 20 (2026-12-09): int8 weights

**What I built:** `src/int8.h/.cpp`, an int8 weight type with one float
scale per output channel, its two matmul kernels, and `--int8` /
`to_int8()` on the model. Same template path as float16, so attention
and the MLP didn't change.

**Measured (median of 4 runs, random weights, GPT-2 small shape):**

| | fp32 | fp16 | int8 |
|---|---|---|---|
| generate 32 tokens, KV cache | 87.8 tok/s | 135.1 tok/s | 154.6 tok/s |
| LM head alone (1 x 768 by 50257) | 1410 us | 717 us | 466 us |

**What I learned:**

- **An int8 needs a scale.** A float16 carries its own exponent. An int8
  is just -127 to 127, so each weight is stored as q times a float scale.
  One scale per matrix lets one big weight flatten every small one to
  zero. One per output channel costs 768 or 3072 floats and keeps each
  column's precision. The test for this is a column of 100s next to a
  column of 0.001s.
- **The scale comes out of the sum.** It's constant down a column, so
  C[i][j] = scale[j] * sum(a * q). The kernel adds up raw int8s and
  multiplies by the scale once at the end, not once per weight.
- **Half the bytes again, but not half the time.** float16 gave 1.55x.
  int8 adds 1.14x. The LM head (77 MB at float16) got 1.5x faster. The
  block matmuls barely moved in my kernel benchmark, because at 2 MB each
  they sit in cache when timed alone, and widening int8 to float costs
  about ten extra instructions per 16 weights.
- **Rounding is much rougher.** Logits moved up to 13% of their spread
  (float16: 0.3%), and 1 row in 36 changed its top token. The test bounds
  sit just above that. Whether real text gets worse is still open: that
  needs `make weights`.

**Do now:** in `tests/test_int8.cpp`, change `quantize_cols` to use one
scale for the whole matrix and watch the per-channel test fail.
