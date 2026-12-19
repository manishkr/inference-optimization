# XOR-Trellis fused GEMV

Compute `y = x Wᵀ` for one to four activation rows directly from compressed
weights. The CUDA kernels reconstruct weights in registers, reuse them across
the batch and write BF16 outputs. The compressed representation costs **2.25
bits per weight** including scales.

The trellis and palettes follow [Que et al., XOR-Trellis](https://arxiv.org/abs/2610.00432).
The byte layout, circular tile boundaries and unsigned scale encoding below
define this implementation's storage format. The operator handles inference
only. Quantization, trellis search and autograd are outside its scope.

## Setup

Use Linux with an NVIDIA driver supporting CUDA 13. The setup command installs
uv locally if needed, syncs the locked Python 3.12 environment and builds the
extension with PyTorch 2.9.1+cu130 and the CUDA 13.2 compiler wheels.

```bash
cd xor-trellis-fused-gemv
./bolt.sh setup
./bolt.sh info
./bolt.sh test --cpu
./bolt.sh test --gpu
./bolt.sh bench --quick --compare
```

The default build includes SM75, SM80 and SM90 binaries and SM90 PTX. Set
`XOR_TRELLIS_CUDA_ARCHS="80;86;90"` to change targets. The highest selected
target also supplies PTX. Set `XOR_TRELLIS_DEVICE=cuda:1` to override automatic
device selection, which ranks visible devices by compute capability, SM count
and memory capacity.

## Operator

```python
import torch
import xor_trellis as xt

device = xt.best_device()
x = torch.ones((3, 96), device=device, dtype=torch.bfloat16)
packed = torch.full((3, 6, 64), 255, device=device, dtype=torch.uint8)
scales = torch.full((48, 3), 120, device=device, dtype=torch.uint8)
y = xt.xor_trellis_gemv(x, packed, scales)  # [3, 48], every output is 192

print(xt.backend(device), xt.available_backends(device))
print(xt.partitions(3, 48, 96, device=device, backend="portable"))
```

| Tensor | Shape | dtype |
|---|---|---|
| x | [B, K] | bfloat16 |
| packed_weights | [N/16, K/16, 64] | uint8 |
| scales | [N, K/32] | uint8 |
| y | [B, N] | bfloat16 |

B ranges from 1 to 4. N is a multiple of 16 in [16, 32768] and K is a
multiple of 32 in [32, 32768]. Supply contiguous tensors with 16-byte-aligned
data pointers on one CUDA device. Aligned storage offsets are valid.
The Python wrapper also accepts three CPU inputs and transfers them to
`best_device()`. Mixed devices are rejected.

Each call returns a new contiguous CUDA tensor. Kernels run on the current
PyTorch stream. The operator keeps no input-derived state between calls.

## Packed format

For weight (n, k), read tile `packed_weights[n//16, k//16]` as 16 little-endian
uint32 words. Each word represents a row of 16 two-bit transitions, read from
its most significant bit. State t **ends** at transition t. Bits 15 through 2
contain the preceding seven transitions, oldest first. Bits 1 and 0 contain
the current branch. At the start of a tile, history wraps to that tile's end.

```text
t       = 16 * (n % 16) + (k % 16)
bit(z)  = (words[z // 32] >> (31 - z % 32)) & 1
state   = sum(bit((2*t - 14 + u) % 512) << (15-u) for u in range(16))
history = state >> 2
branch  = state & 3
parity(v) = popcount(v) & 1
p0 = parity(history & 0x1089)
p1 = parity(history & 0x2112)
q0 = parity(history & 0x0A24)
q1 = parity(history & 0x2441)
palette = p0 | (p1 << 1)
entry   = branch ^ (q0 | (q1 << 1))
W[n,k]  = palettes[palette][entry] * ue5m3(scales[n,k//32])
```

| Palette | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| P0 | −6 | −1.5 | 0 | 2 |
| P1 | −4 | −1 | 0.5 | 3 |
| P2 | −3 | −0.5 | 1 | 4 |
| P3 | −2 | 0 | 1.5 | 6 |

Each 32-column group in one row shares an unsigned UE5M3 scale. The exponent
bias is 15. With `e = code >> 3` and `m = code & 7`, the scale is
`m × 2^-17` for e=0 and `(8+m) × 2^(e-18)` otherwise. Exponent 31 is
finite. Codes 0, 1, 120 and 255 represent 0, 2⁻¹⁷, 1 and 122880 respectively.
The CUDA bit conversion relies on preserving FP32 subnormals during decoding.
Build without fast math or flush-to-zero.

## Numerics

The caller guarantees finite x with each entry zero or **2⁻²⁴ ≤ |x| ≤ 2¹⁶**.
NaNs, infinities and values outside this domain are unsupported. Kernels do
not scan inputs to enforce numerical preconditions. These bounds are part of
the operator contract even when the exact output fits in BF16. For example,
an activation of 2¹²⁶ times an unscaled payload of −6 overflows FP32 before
group scaling. Even a zero scale can then produce NaN.

The largest unscaled product is 393216. With a maximum scale of 122880,
the sum of absolute products stays below 2⁵¹ even at K=32768. The smallest
nonzero product has magnitude 2⁻⁴². BF16 inputs in this range are multiples
of 2⁻³¹, and scaled weights are multiples of 2⁻¹⁸. Even after cancellation,
a nonzero exact sum has magnitude at least 2⁻⁴⁹, within the normal BF16 range.

All backends accumulate in FP32 and round the final result to nearest BF16
with ties to even. For each output, the FP64 oracle uses the stored values
to compute the following bound.

```text
ref = sum_k x[b,k] W[n,k]
A   = sum_k abs(x[b,k] W[n,k])
abs(y[b,n] - ref) <= 2^-8 abs(ref) + 2^-26 max(K, 16384) A
```

The first term allows final BF16 rounding. The second accounts for accumulation
error even when large terms cancel. A zero A requires exact zero output.

## CUDA backends

Pass `backend="starter"`, `"portable"` or `"fast"` to force a backend.
Automatic dispatch selects fast on compatible native BF16 builds and portable
otherwise. An unavailable selection raises an error.

- **Starter (SM75+)** assigns one warp to each output row. Each lane reads the
  current and preceding word, reconstructs a state with a funnel shift and
  computes four parities with population counts. A shared palette supplies
  the payload. Warp shuffles reduce the FP32 sums.
- **Portable (SM75+)** assigns eight warps to a strip of 16 rows. Warp shuffles
  supply adjacent words. Bit-sliced XOR operations produce 16 palette indices
  in parallel. Paired lookups feed FP32 dot products using shared activation
  tiles of up to 1024 columns. Each warp prefetches its next group. Scaling
  follows the local dot products.
- **Fast (SM80+)** uses the same bit-sliced reconstruction and a replicated
  lookup table. Lanes exchange packed BF16 payloads and permute activations
  to match two m16n8k16 tensor-core operations per 32-column group. Group
  scales and accumulation across groups use FP32.

`partitions(batch, n, k, *, device=None, backend=None)` returns the count P
and maximum number of groups in a partition. The starter uses P=1.
For G=K/32, optimized kernels use
`P = min(16, G, ceil(4 × SM_count / (N/16)))`.
Partition p covers the half-open group interval
`[floor(pG/P), floor((p+1)G/P))`. With P=1 the kernel writes directly to
the output. Otherwise a second kernel sums FP32 partials in ascending order.
The workspace then takes 4 × P × B × N bytes, at most 64 bytes per output.

## Validation

```bash
./bolt.sh cases --quick
./bolt.sh cases --perf
./bolt.sh test --all --full
./bolt.sh test --sanitizer
```

The CPU tests compare explicit bit extraction against a vectorized decoder,
including fixed word-boundary and wrap-around vectors. The state sweep cuts
264 overlapping tiles from a cyclic order-eight de Bruijn sequence over four
symbols. Tile starts are 249 transitions apart. After circular packing, the
test verifies all 65536 states occur. Eight calls with B=4 one-hot inputs
inspect every weight at N=2112, K=32 with unit scales.

The default GPU suite covers short, irregular and boundary shapes, the state
sweep, forced partitions, input preservation, deterministic outputs, aligned
views, non-default streams and CUDA graph replay. Full testing adds two seeds
across all timed shapes with cancellation, rounding and range fixtures.
The oracle computes explicit FP64 products and reductions in bounded row
strips. The sanitizer command requires Compute Sanitizer on PATH and runs
memcheck and racecheck on small stream and partition tests.

## Benchmarks

```bash
./bolt.sh bench --quick --compare
./bolt.sh bench --backend portable
./bolt.sh bench --full --compare --output comparison.json
```

| Mode | Cases | Repetitions | Batches per repetition |
|---|---:|---:|---:|
| Default | 24 | 1 | 10 |
| Quick | 2 | 3 | 20 |
| Full | 24 | 3 | 60 |

The quick run uses (B,N,K) = (1,4096,4096) and (4,28672,8192).
The full grid combines eight Llama projection shapes with B=1,2,4.
Each repetition has two untimed warmup batches per case. Override settings
with `--warmup`, `--samples` and `--repetitions`.

Each batch stages fresh inputs for at most 64 calls and 1 GiB. Scale codes
are sampled from the empirical distribution of group maxima of Gaussian
weights with row-wise spread and outliers. The schedule uses seed 7541,
randomizes backend order and gives both kernels the same input seeds.
CUDA events time individual eager calls after separate L2 eviction. Use an
idle GPU. This measures device time and excludes input generation and cache
eviction.

Each batch contributes the **median** of individual call latencies. Case
latency is the median of the repetition medians. JSON records these medians,
the median absolute deviation of batch samples in each repetition, launch
geometry, workspace size and hardware and toolchain versions.

For latency t in seconds, effective compressed bandwidth is
`(9 × N × K / 32) / t / 10⁹` GB/s and dense equivalent throughput is
`2 × B × N × K / t / 10¹²` TFLOP/s. Speedup divides starter latency by
selected backend latency. Each case has equal weight in the geometric mean.
The acceptance target is an overall portable speedup above 1× on T4.

### Tesla T4 results

Measured with `./bolt.sh bench --full --compare` on a Tesla T4 (SM75, 40 SMs),
driver 580.178.04, PyTorch 2.9.1+cu130 and nvcc 13.2.86. The benchmark
was paused during separate GPU validation in the first repetition.
Each cell shows portable latency in microseconds and speedup over the
fused starter. All timed cases used a single partition and zero workspace.

| N | K | B=1 | B=2 | B=4 |
|---:|---:|---:|---:|---:|
| 4096 | 4096 | 104.45 (2.229×) | 118.56 (1.983×) | 148.93 (1.662×) |
| 14336 | 4096 | 345.95 (2.099×) | 399.65 (1.882×) | 489.48 (1.736×) |
| 4096 | 14336 | 339.21 (2.429×) | 391.58 (2.159×) | 495.64 (1.858×) |
| 11008 | 4096 | 271.63 (1.998×) | 310.07 (1.791×) | 395.32 (1.569×) |
| 4096 | 11008 | 245.66 (2.552×) | 287.15 (2.221×) | 372.78 (1.857×) |
| 8192 | 8192 | 395.00 (2.129×) | 454.48 (1.942×) | 561.17 (1.759×) |
| 28672 | 8192 | 1424.17 (1.976×) | 1646.27 (1.769×) | 2011.16 (1.695×) |
| 8192 | 28672 | 1435.62 (2.063×) | 1629.73 (1.908×) | 2007.21 (1.718×) |
| Geometric mean speedup | | 2.176× | 1.951× | 1.729× |

Overall portable speedup was **1.944×** with **zero regressions**.
Effective throughput ranged from 31.7 to 51.6 GB/s.

The starter and portable backends passed runtime validation on SM75.
Compute Sanitizer reported zero memory errors and zero race hazards in the
small-case suite. The SM80 and SM90 binaries were cross-compiled. Native
BF16 tensor-core correctness and performance still require a compatible GPU.

## Development

Use `./bolt.sh build` for incremental builds or `./bolt.sh build --force`
to recompile every native object. The build fingerprints the native sources,
headers, build scripts, architecture override, dependency lockfile and
toolchain overrides (`CUDA_HOME`, `CUDA_PATH`, `CC`, `CXX`, `PYTORCH_NVCC`,
`NVCC_PREPEND_FLAGS`, `NVCC_APPEND_FLAGS`). Use a forced rebuild if a compiler
changes in place. Benchmark JSON includes the build's compiler command and
version. The driver field is null when `nvidia-smi` is unavailable.
The extension lives in `.build/lib`. Run `./bolt.sh clean` to remove build
products and Python caches or `./bolt.sh clean --all` to remove the local
environment and tools as well. See `./bolt.sh help` for all commands.
