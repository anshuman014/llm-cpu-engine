# CPU LLM Inference Engine

A small LLM inference engine in C++20 that runs Llama/Qwen3-style models on an
ARM CPU, optimized one measured step at a time.

Starting from a deliberately naive scalar forward pass (0.40 tok/s), each
commit adds one optimization with before/after numbers and a correctness
check. Decode is now **~270x faster** (107 tok/s on Qwen3-0.6B), with output
checked against Hugging Face `transformers` at every step.

## Results

Qwen3-0.6B, prompt "The capital of France is", greedy decoding, Apple M5
(4 performance + 6 efficiency cores, 16 GB).

| Step | Decode | vs. start | What changed |
|---|---|---|---|
| Baseline (scalar FP32) | 0.40 tok/s | 1x | Recomputes the whole sequence for every token |
| + KV cache | 3.8 tok/s | 10x | Each step runs only the newest token |
| + NEON SIMD | 26.8 tok/s | 67x | 4-wide FMA with 4 independent accumulators |
| + Thread pool (10 threads) | 41 tok/s | 100x | Output rows split across all cores |
| + Q8_0 weights | **107 tok/s** | **270x** | 3.8x fewer bytes per token, int8 SDOT kernel |

Time to first token for the 5-token prompt went from 1.2 s (scalar, with KV
cache) to 0.021 s (Q8_0, 10 threads).

Numbers vary run to run (up to ~30% when other apps are using memory), so each
commit message records how its numbers were taken, usually best or median of
several interleaved runs.

### Where the limit is

Generating one token means reading every weight once, so decode speed is set by
memory bandwidth long before compute:

| Weights | Bytes read per token | Measured | Effective bandwidth |
|---|---|---|---|
| F32 | 2.30 GB | 41 tok/s | ~94 GB/s |
| Q8_0 | 0.61 GB | 107 tok/s | ~65 GB/s |

A plain NEON read test on this machine reaches ~84 GB/s on the performance
cores alone and ~130 GB/s using all cores. F32 decode with 4 threads reaches
~90% of the performance-core figure. That is why more threads stopped helping
and quantization was the next step. Q8_0 is no longer purely memory bound: with
~200 matmul calls per token, synchronizing threads per call starts to matter.

### Accuracy

Each step is checked by comparing the first-step logits with Hugging Face
`transformers` running the original weights in float32:

| Build | Max abs logit diff | KL divergence | Top-5 tokens |
|---|---|---|---|
| F32 (scalar or NEON) | 4e-5 | 2e-11 | identical |
| Q8_0, float activations | 0.29 | 6.9e-4 | identical |
| Q8_0, int8 activations (default) | 0.60 | 8.9e-3 | 4 of 5 |

All builds generate the same 64-token text. The int8-activation kernel's extra
error comes from activation outliers: one large value in a block of 32 sets the
scale, and the other 31 round to about zero. A unit test confirmed the kernel
itself matches exact integer math, so this is the method's cost, not a bug.
`--q8-act float` trades ~22% decode speed for 13x lower KL.

## How it works

```
prompt ──tokenize──► prefill (whole prompt, one pass) ──► first token
                         │ writes K/V for every layer
                         ▼
                      KV cache ◄── decode (one token per pass) ──► next token
```

- **KV cache** ([engine.cpp](src/engine.cpp)): K and V are written straight
  into a per-layer cache (448 MB at the 2048-token limit). RoPE uses each
  token's real position, and attention reads every cached position.
- **NEON matmul** ([backend_neon.cpp](src/backend_neon.cpp)): `vfmaq_f32`
  with four independent accumulators keeps 16 multiply-adds in flight. The
  compiler can't do this by itself, because reordering float additions isn't
  allowed without `-ffast-math`.
- **Thread pool** ([thread_pool.cpp](src/thread_pool.cpp)): persistent
  workers that spin briefly between jobs, since a matmul call takes only
  ~50-400 us. Threads claim chunks of rows from a shared counter, so faster
  cores take more. Results are bit-identical for any thread count.
- **Q8_0** ([quant.hpp](include/cpuinfer/quant.hpp)): GGML's format, blocks of
  32 int8 weights with one fp16 scale. The default kernel quantizes activations
  per block and uses SDOT (`vdotq_s32`, 16 int8 multiply-adds per instruction).
  The float kernel widens weights to float instead.
- **Scalar backend** ([backend_scalar.cpp](src/backend_scalar.cpp)): the
  simplest possible version of every op, kept as a reference for checking the
  fast paths (`--backend scalar`).

llama.cpp is used only to read GGUF files and to tokenize. All model execution
is in this repo.

## Build and run

Requires an ARM64 CPU with NEON (Apple Silicon or aarch64 Linux), CMake 3.20+,
a C++20 compiler and Python 3.10+. Only macOS on Apple M5 has been tested.

```sh
# Build (fetches a pinned llama.cpp for GGUF reading and tokenization)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Python tools for downloading and converting the model
python3 -m venv .venv
.venv/bin/pip install huggingface_hub ./build/_deps/llama_cpp-src/gguf-py \
    -r build/_deps/llama_cpp-src/requirements/requirements-convert_hf_to_gguf.txt

# Download Qwen3-0.6B and convert it (q8_0 or f32)
.venv/bin/hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
.venv/bin/python build/_deps/llama_cpp-src/convert_hf_to_gguf.py models/Qwen3-0.6B \
    --outtype q8_0 --outfile models/qwen3-0.6b-q8_0.gguf

# Generate
./build/llm-cpu-engine --model models/qwen3-0.6b-q8_0.gguf \
    --prompt "The capital of France is" --max-tokens 64 --profile
```

Example output:

```
prefill: 5 tokens in 0.021 s (time to first token)
decode : 63 steps in 0.589 s = 106.983 tok/s (9.3 ms/token)
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | (required) | GGUF file, F32 or Q8_0 weights |
| `--prompt` | "The capital of France is" | Text to continue |
| `--max-tokens` | 16 | Tokens to generate |
| `--backend` | `neon` | `neon` or `scalar` (reference) |
| `--threads` | all cores | Threads for the NEON matmul |
| `--q8-act` | `int8` | Q8_0 kernel: `int8` (faster) or `float` (more accurate) |
| `--profile` | off | Time per op, separately for prefill and decode |
| `--dump-logits` | | Write the first step's logits to a file |

## Testing

```sh
# KV cache consistency: whole prompt vs chunks vs one token at a time must give
# bit-identical logits (exercises prefill on top of an existing cache)
./build/llm-cpu-engine-check --model models/qwen3-0.6b-q8_0.gguf

# Compare logits with Hugging Face transformers
.venv/bin/python tools/reference.py models/Qwen3-0.6B "The capital of France is" ref.f32
./build/llm-cpu-engine --model models/qwen3-0.6b-f32.gguf --dump-logits ours.f32
.venv/bin/python tools/compare.py ref.f32 ours.f32
```
