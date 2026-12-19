# ForkAttention shared-prefix attention

A PyTorch CUDA extension for answering several questions about the same state in
one forward pass. Each branch sees the shared state and the causal history of its
own question. The kernels read the state's keys and values directly from a single
copy per request, without building a dense attention matrix.

The visibility rule follows [Flide](docs/flide.pdf), Section 3.2.1, Equation 3.
This package implements the question-token attention of one full-attention layer
with the Qwen3.5 head configurations below. Projections, normalization, rotary
embeddings, the state tokens' own attention and the output gate belong to the
caller. The operator supports inference only.

## Setup

Use Linux with an NVIDIA CUDA 13 compatible driver and a GPU with compute
capability 7.5 or newer. From this directory, run

```bash
./bolt.sh setup
./bolt.sh info
./bolt.sh test
./bolt.sh bench --quick
```

Setup installs uv locally if necessary, creates a Python 3.12 environment from
`uv.lock` and builds the extension under `.build/lib`. PyTorch 2.9.1 uses CUDA
13.0 and the compiler and headers come from CUDA 13.2 wheels. A system CUDA
toolkit is optional. Setup uses hardlinks and checks that the uv cache and
project share a filesystem. Set `UV_CACHE_DIR` if the default cache is on a
different filesystem.

The default build emits sm_75, sm_80 and sm_90 machine code and compute_90
PTX. For a custom set, run e.g.
`FORKATTENTION_CUDA_ARCHS="80;86;90" ./bolt.sh build`. The highest target supplies
the PTX fallback. Keep the override exported for subsequent builds and tests.
A compatible compiled image and enough per-block shared memory are both
required for each backend.

## Operator

```python
import torch
import forkattention as fa

device = fa.best_device()
B, R, P, S, Hq, Hkv = 1, 3, 257, 7, 24, 4
options = dict(device=device, dtype=torch.bfloat16)
query = torch.randn(B, R, S, Hq, 256, **options)
shared_k, shared_v = [torch.randn(B, Hkv, P, 256, **options) for _ in range(2)]
branch_k, branch_v = [torch.randn(B, R, Hkv, S, 256, **options) for _ in range(2)]

out = fa.fork_attention(query, shared_k, shared_v, branch_k, branch_v)
assert out.shape == query.shape
print(fa.backend(device), fa.available_backends(device))
print(fa.partitions(B, R, P, S, Hq, Hkv, device=device))
```

| Argument | BF16 shape |
|---|---|
| Query and returned output | `[B, R, S, Hq, 256]` |
| Shared keys and values | `[B, Hkv, P, 256]` |
| Branch keys and values | `[B, R, Hkv, S, 256]` |

Each call has one batch size `1 ≤ B ≤ 8`, branch count `1 ≤ R ≤ 64`, prefix
length `1 ≤ P ≤ 16384` and question length `1 ≤ S ≤ 256`. Supported
`(Hq, Hkv)` pairs are `(8, 2)`, `(16, 4)` and `(24, 4)`.

Inputs must be contiguous with 16-byte aligned data pointers. CUDA inputs run
on their own device and must all share that device. If all inputs are on CPU,
the Python wrapper transfers them to the strongest GPU, ranked by compute
capability, SM count and memory. `FORKATTENTION_DEVICE=cuda:0` overrides that
selection. Each call returns a fresh contiguous BF16 tensor on the GPU.

For a query at batch index `b`, branch `r`, token `t` and query head `h`,
the conceptual computation is

```text
kv = h // (Hq // Hkv)
K  = concatenate(shared_k[b, kv], branch_k[b, r, kv, :t+1])
V  = concatenate(shared_v[b, kv], branch_v[b, r, kv, :t+1])
p  = softmax(query[b, r, t, h] @ K.T / 16)
out[b, r, t, h] = round_bf16(p @ V)
```

The caller guarantees finite inputs, query and key magnitudes at most 64,
value magnitudes at most 1024 and `sum(abs(query * key)) ≤ 65536` for each
visible pair. The kernels trust these numerical bounds. Metadata checks reject
invalid devices, shapes, dtypes, layouts and alignments before launch.

## Kernels

Use the optional `backend=` argument to force a supported implementation.
Automatic dispatch chooses `fast` where available and otherwise `portable`.

| Backend | Hardware | Tile and arithmetic |
|---|---|---|
| `portable` | SM75+ | 16 query rows, 8 K/V tokens, FP32 CUDA-core arithmetic |
| `starter` | SM80+, 99 KiB per block | Fixed 4-warp, 64-row, 64-token synchronous tensor-core implementation |
| `fast` | SM80+, at least 66 KiB per block | 64 or 128 query rows and 16, 32 or 64 K/V tokens, double-buffered asynchronous loads |

A block holds rows from one branch and KV head. It visits the shared prefix,
then visits the private suffix with a separate causal cutoff per query row.
All paths use online softmax, FP32 maxima, denominators and numerators. The
portable kernel expands aligned BF16 vectors into shared FP32 tiles, reusing
each tile across eight warps. Each lane maintains eight output channels for
two query rows. The tensor-core paths use `ldmatrix` and `mma.sync` with BF16
operands and FP32 accumulation. Softmax weights are rounded to BF16 only for
the tensor-core value product. Output rounding is nearest-even.

The fast kernel prefetches K/V with `cp.async`. A block barrier protects
stage reuse. Its dynamic shared memory is
`(query_rows + 4 × kv_tokens) × 264 × 2` bytes. Dispatch checks the device's
opt-in capacity before choosing a tile.

### Prefix partitioning

`fa.partitions(B, R, P, S, Hq, Hkv, device=None, backend=None)` returns the
partition count and aligned prefix length used by the native launch planner.
When row tiles alone supply fewer than two blocks per SM, the planner requests
up to `max(1, P // 256)` partitions, rounding lengths up to 64 tokens. Only
the last partition handles the question. A single partition writes the result
directly. For multiple partitions, a second kernel rescales partial numerators
and denominators using their maxima and combines them in FP32.

The planner accounts for padded query rows separately for each backend.
A split uses `partitions × padded_rows × 258 × 4` bytes. The planner reduces
the count until storage fits `max(input_bytes, starter_temporary_bytes) + 1 MiB`,
excluding the output. Both kernels use the current PyTorch CUDA stream.

## Validation

```bash
./bolt.sh test --cpu
./bolt.sh test --gpu
./bolt.sh test --gpu -k p16384
./bolt.sh test --full
./bolt.sh test --sanitizer
```

Explicit GPU validation (`--gpu`, `--full` or `--sanitizer`) fails if no CUDA
device is visible. Use `--cpu` for CPU-only validation. The default test run
skips unavailable hardware and reports the skipped tests.

The CPU suite checks the FP64 oracle against direct calculations and tests
fixtures that expose precision loss. GPU tests cover supported backends,
irregular lengths, head grouping, isolation, alignment, split and unsplit
execution, workspace limits, non-default streams, input reuse and output
lifetime. A CUDA profiler check verifies one launch for unsplit calls and two
for split calls with deterministic algorithms and memory filling enabled.
Both correctness and sanitizer runs exercise the 128-row fast kernel on
compatible GPUs. The sanitizer command runs memcheck and racecheck and
requires `compute-sanitizer` on PATH or in `.tools/bin`.

The full suite adds two-seed coverage of every fixture family at all 24
benchmark shapes. It can take substantially longer than the development
suite, especially on GPUs with limited FP64 throughput. It checks all rows up
to 65,536 rows per call. Larger cases include first, middle and last tokens
of every branch across all heads, plus a random sample of 8,192 rows.

The oracle works in chunks of query rows and visible tokens. A first pass
computes the FP64 reference and absolute-value sums. A second pass uses the
completed reference to measure score sensitivity. With sums over visible
tokens and the original stored BF16 inputs, the per-channel check is

```text
Ms[n] = sum_d abs(query[d] * K[n,d])
W[d]  = sum_n p[n] * abs(V[n,d])
Dn[d] = sum_n p[n] * (1 + Ms[n]/16) * abs(V[n,d] - ref[d])
U[d]  = 2^-126 * (1 + sum_n (1 + abs(V[n,d])))
abs(out[d] - ref[d]) <= U[d] + 2^-7 * (abs(ref[d]) + W[d]) + 2^-14 * Dn[d]
```

## Benchmarks

```bash
./bolt.sh cases --quick
./bolt.sh cases --perf
./bolt.sh bench --quick
./bolt.sh bench --backend portable --output t4.json
./bolt.sh bench --full --compare --output comparison.json
```

Each batch stages fresh BF16 inputs for up to 64 calls and at most 1 GiB.
CUDA events measure each call after a separate L2 flush. The batch mean is
one sample. The reported latency is the median of the repetition medians.
This estimates GPU execution time without auditing launch overhead or
unrelated GPU activity. Use an idle GPU for comparisons.

| Mode | Shapes | Repetitions | Samples per repetition |
|---|---:|---:|---:|
| Default | 24 | 1 | 10 |
| `--quick` | 2 | 3 | 20 |
| `--full` | 24 | 3 | 60 |

The default warmup is two batches per repetition. Override it with `--warmup`.
Use `--samples` and `--repetitions` for custom runs. JSON includes the
measurement settings, latency, throughput, tile geometry and workspace sizes.
Effective FLOPs count only visible pairs, using
`4 × 256 × B × R × Hq × (S × P + S × (S+1)/2)`.

On compatible GPUs, `--compare` measures the fixed synchronous starter and
the chosen kernel on the same inputs. Overall speedup is the equal-weight
geometric mean of the per-case starter-to-candidate latency ratios. On T4
the command reports that the BF16 starter is unavailable and measures
portable latency alone.

### Tesla T4 results

Median latency in milliseconds on a Tesla T4 (40 SMs), using the portable
backend, PyTorch 2.9.1+cu130 and the default benchmark settings. The columns
give the batch size and query/KV head counts.

| Workload | P, R, S | B=1 8/2 | B=8 8/2 | B=1 16/4 | B=8 16/4 | B=1 24/4 | B=8 24/4 |
|---|---|---:|---:|---:|---:|---:|---:|
| QuALITY | 6144, 16, 96 | 37.59 | 297.20 | 73.94 | 589.04 | 110.00 | 885.58 |
| MultiRC | 384, 48, 48 | 3.65 | 29.20 | 7.34 | 58.44 | 10.96 | 87.35 |
| One state | 2048, 64, 96 | 49.03 | 395.69 | 98.96 | 785.68 | 148.08 | 1179.85 |
| Agent history | 16384, 8, 64 | 34.71 | 261.96 | 65.56 | 532.91 | 99.84 | 795.71 |

The geometric mean latency was 111.56 ms. Effective throughput ranged from
1.98 to 2.15 TFLOP/s. All 24 shapes had enough independent query tiles
to run without a partition workspace on this GPU.

The SM80 and SM90 tensor-core kernels are cross-compiled. Correctness,
asynchronous staging and speedup over the synchronous starter still need
measurement on native BF16 hardware. The provisional H100 optimization
goal is a 2.2× geometric-mean speedup.

## Development

| Command | Action |
|---|---|
| `./bolt.sh build` | Rebuild when source, headers, lockfile or architecture targets change |
| `./bolt.sh build --force` | Recompile all native objects |
| `./bolt.sh clean` | Remove build products and Python caches |
| `./bolt.sh clean --all` | Also remove the project environment and local tools |
| `./bolt.sh help` | List commands and environment variables |

The Python wrapper and reference utilities live in `forkattention/`.
The C++ binding and shared planner are in `csrc/api.cpp`. The CUDA sources
implement the portable kernel, tensor-core variants and partition merge.
Tests are under `tests/` and the timing script is `benchmarks/bench.py`.
