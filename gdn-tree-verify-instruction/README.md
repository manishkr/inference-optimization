# Gated DeltaNet tree verification

Compute the post-update output of every node in a speculative decoding tree.
The CUDA operator shares key projections across groups of value heads and
solves the recurrence in depth order. It implements forward inference only.
See [SpecPilot](https://arxiv.org/abs/2611.02501v1) for the hybrid-model
setting and [TreeWY](https://arxiv.org/abs/2608.20961v2) for related work on
compact tree verification.

## Quick start

On Linux with a CUDA 13 capable NVIDIA driver, run the following commands
from this directory. Setup installs uv locally if needed, syncs a locked
Python 3.12 environment with PyTorch 2.9.1+cu130, CUDA 13.2 compiler wheels
and Ninja, and builds the extension.

```bash
./bolt.sh setup
./bolt.sh info
./bolt.sh test --cpu
./bolt.sh test --gpu
./bolt.sh bench --quick --compare
```

```python
import torch
import gdn_tree_verify as gdn

device = gdn.best_device()
s = torch.zeros(1, 32, 128, 128, device=device)
parent = torch.tensor([-1, 0, 0, 1, 1, 2, 2, 3], dtype=torch.int32, device=device)
q = torch.zeros(1, 16, 8, 128, dtype=torch.bfloat16, device=device)
q[..., 0] = 1
v = torch.ones(1, 32, 8, 128, dtype=q.dtype, device=device)
gate = torch.ones(1, 32, 8, device=device)
y = gdn.gdn_tree_verify(s, parent, q, q, v, gate, gate)
assert torch.equal(y, v)
print(gdn.backend(device), gdn.available_backends(device))
```

## Contract

| Argument | Shape | Type | Value bounds |
|---|---|---|---|
| initial_state | [1, HV, 128, 128] | FP32 | Absolute value at most 1 |
| parent | [N] | int32 | −1 ≤ parent[i] < i |
| q, k | [1, 16, N, 128] | BF16 | Euclidean norm at most 1.01 per vector |
| v | [1, HV, N, 128] | BF16 | Absolute value at most 1 |
| alpha, beta | [1, HV, N] | FP32 | [0, 1] |
| output | [1, HV, N, 128] | BF16 | Fresh contiguous CUDA tensor |

HV is 16, 32 or 48. N is 8, 16, 32 or 64. All floating inputs must be
finite. Norms refer to the stored BF16 components interpreted in FP64.
Zero vectors are valid and the operator never renormalizes inputs. A parent of
−1 starts an independent root at depth 1. Maximum depth is 16. The caller
guarantees the value bounds, parent order and depth. The binding checks tensor
metadata without reading device values back to the host.

Supply contiguous strided tensors on one CUDA device. Element-aligned offset
views and read-only aliases are supported. Calls preserve inputs and earlier
outputs and run on the current stream. Captured CUDA graphs can replay with
different inputs and trees at the same addresses. As usual, replay overwrites
the graph's own output buffer. An all-CPU argument list is validated and copied
to the strongest visible GPU, ranked by compute capability, SM count and
memory. Set `GDN_TREE_VERIFY_DEVICE=cuda:1` to override CPU transfer selection.
Mixed devices raise an error.

## Recurrence

For value head h, use q and k from head `h // (HV // 16)`. Each value head
has its own state, gates and values. Rows of a state are key coordinates and
columns are value coordinates. P is the parent's updated state or the initial
state S0 for a root.

```text
u[i] = beta[i] * (v[i] - alpha[i] * k[i]ᵀ P)
S[i] = alpha[i] * P + outer(k[i], u[i])
y[i] = q[i]ᵀ S[i]
```

The compact implementation expands P along its path. Let A(i) contain strict
ancestors, d[i] be the product of alpha from root through i, and c[i,j] be
the product after j through i on that path, including c[i,i] = 1.

```text
u[i] = beta[i] * (v[i] - d[i] * k[i]ᵀ S0
                  - sum(j in A(i)) c[i,j] * (k[i]ᵀ k[j]) * u[j])
y[i] = d[i] * q[i]ᵀ S0
       + sum(j in A(i) or j=i) c[i,j] * (q[i]ᵀ k[j]) * u[j]
```

Direct products handle zero gates. Siblings can solve concurrently. Only
the outputs are returned. State commit, token acceptance and autograd are
outside the operator.

## CUDA kernels

Pass `backend=` to force an available implementation. The default is
`portable`. All traversal metadata and projections are rebuilt inside each call.

| Backend | Launches | Algorithm |
|---|---:|---|
| reference | 2 | Depth schedule, then explicit FP32 states for one column per block |
| starter | 4 | Grouped Gram matrices and paths, three state parts, separate Q/K projections, depth solve |
| portable | 2 | Combined Gram and packed projection producer, then eight-warp solve |
| fast | 1 | SM80+ native BF16 whole-call fusion with 32-column tiles and path-only Gram storage |

Portable computes both projections from the same 16 × 64 state tile, splitting
the state into two parts inline. Each solve block owns one head and 32 output
columns. It stages pseudo-values in shared memory and synchronizes between
depth batches. At HV=48, N=32 it also caches the dense coefficients and Gram
matrices. Other shapes read coefficients from global memory. Dispatch depends
only on metadata. The 16-row MMA tiles zero-fill inactive N=8 rows and mask
stores. Traversal visits only real nodes.

At N=64 the T4 dense solve used 57,952 bytes of shared memory and 36 registers
per thread. It admitted one resident block per SM. The path-only coefficient
cache used 12,640 bytes and 36 registers. Global coefficients used 8,544 bytes
and 34 registers. Both lighter variants admitted four blocks per SM. These
are occupancy limits from the CUDA runtime. The portable producer used 55
registers per thread, 15,616 bytes of static shared memory, zero dynamic
shared memory and zero local bytes per thread. Its 128-thread blocks admitted
four resident blocks per SM. Use `./bolt.sh bench --tune`
to compare all three. At the largest shape measured temporary allocation was
4,469,248 bytes for portable and 10,760,704 bytes for starter.

## Precision and tests

SM80+ uses BF16 tensor-core inputs. On SM75 each operand is scaled by 2¹⁴
before FP16 conversion. Each state part is reconstructed in FP32 and
subtracted before the next conversion. FP32 products are rescaled by 2⁻²⁸.
Very small operands can still underflow. Gates, path products and pseudo-values
use FP32. Only the final output is rounded to BF16.

For two BF16 state parts the maximum reconstruction error per entry is 2⁻¹⁸.
The resulting projection error is at most 1.01 × √128 × 2⁻¹⁸ ≈ 4.36 × 10⁻⁵.
The exact state update multiplies a column error by α(I − βkkᵀ), whose
spectral norm is at most one under the input bounds. This controls propagation
of initial error. Rounded Gram products, projections and solves require
independent checks.

```bash
./bolt.sh cases --perf
./bolt.sh test --all --full
./bolt.sh test --sanitizer
```

The full suite uses seeds 100 and 2026. An independent FP64 oracle explicitly
updates parent matrices. Every result must be finite and satisfy

```text
abs(float(output) - ref) <= 2^-14 + (2^-8 + 2^-16) * abs(ref)
```

Zero queries and simultaneous zero state and values require exact zeros.
Tests cover all head counts and sizes, relabeled forests, repeated and
near-unit keys, cancellation, resets, small operands, rounding boundaries
and deliberately degraded arithmetic. A three-node cancellation case tests
the product of two ancestor gates independently of Gram rounding. Grouping
controls change only the Q/K mapping while preserving each value head.
Diagnostic tests compare projections,
Gram matrices, path coefficients, decay and pseudo-values, recording errors
before and after final rounding. Contract tests include aliased offset views,
concurrent streams, changing graph inputs, output retention, graph node counts
and peak allocated bytes excluding inputs and output. Limits are eight kernel
launches and 16 MiB scratch per call. Sanitizer tests require NVIDIA Compute
Sanitizer on PATH. They exercise offset and aliased inputs at HV=16 with
N=8 and N=64, plus the production dense solve at HV=48, N=32.

On the T4, 606 tests passed and 18 native BF16 tests were skipped. Compute
Sanitizer 2025.3.1 reported zero memory errors and zero race hazards.

## Benchmarks

```bash
./bolt.sh bench --full --compare --output graph.json
./bolt.sh bench --full --compare --mode eager --output eager.json
```

Use an idle GPU. The primary measurement times a single captured operator
invocation per graph replay. Eager mode times one direct call. Each pair
shares fresh inputs and one FP64 reference. The harness randomizes backend
order, sweeps a separate 64 MiB buffer before each call and queues CUDA events
behind a GPU sleep. Input generation, cache eviction and validation are
outside the timed span. All timed outputs are checked.

With base seed 7541, sample independent Gaussian directions for unit keys
and queries of norm 1/√128 before BF16 storage. Sample state entries uniformly
in [−0.25, 0.25], values in [−1, 1], alpha in [0.8, 1] and beta in [0, 1].
Randomly relabel each tree in valid topological order. Node zero is a root.
For later nodes i, Binary uses (i−1)//2, Trunk-8 uses min(i−1,6), Trunk-16
uses min(i−1,14) and Forest-16 starts a new chain every 16 nodes.

Each of three repetitions uses two warmups then 60 samples in full mode or
20 otherwise. Quick mode covers two cases. Case latency is the median of
repetition medians. The geometric mean weights all 16 starter/portable ratios
equally. JSON includes raw samples, median absolute deviations, maximum error,
worst normalized error coordinates, launch counts, workspace, kernel resources
and environment details. The `kernels` array lists each launch in order with
threads per block, registers and local bytes per thread, static and dynamic
shared bytes per block and the resident block limit per SM. The top-level
resource fields still describe the last kernel.

Before each replay the harness fills the captured output with NaNs outside
the timing interval. Metadata, numerical and resource checks remain active
with optimized Python. The first failing numerical sample stops the run.
With `--output`, its `validation_error` report includes the case, backend,
repetition, sample index, failing element count and worst coordinates.
Nonfinite error magnitudes appear as JSON null.

### Tesla T4 results

Measured on a Tesla T4 with driver 580.178.04, PyTorch 2.9.1+cu130 and nvcc
13.2.86. Times are microseconds. Speedup uses graph replay.

| HV | N | Family | Starter | Portable | Speedup | Portable eager |
|---:|---:|---|---:|---:|---:|---:|
| 32 | 32 | binary | 161.52 | 73.82 | 2.188× | 73.97 |
| 32 | 32 | trunk8 | 170.42 | 79.54 | 2.143× | 79.50 |
| 32 | 32 | trunk16 | 199.14 | 94.21 | 2.114× | 94.21 |
| 32 | 32 | forest16 | 193.71 | 89.82 | 2.157× | 89.78 |
| 32 | 64 | binary | 299.76 | 140.30 | 2.137× | 140.75 |
| 32 | 64 | trunk8 | 306.06 | 145.44 | 2.104× | 145.74 |
| 32 | 64 | trunk16 | 337.78 | 169.98 | 1.987× | 169.98 |
| 32 | 64 | forest16 | 331.49 | 159.12 | 2.083× | 158.85 |
| 48 | 32 | binary | 283.49 | 108.54 | 2.612× | 108.90 |
| 48 | 32 | trunk8 | 299.01 | 117.66 | 2.541× | 118.13 |
| 48 | 32 | trunk16 | 347.47 | 138.77 | 2.504× | 139.26 |
| 48 | 32 | forest16 | 336.72 | 130.16 | 2.587× | 130.51 |
| 48 | 64 | binary | 473.41 | 215.04 | 2.201× | 217.25 |
| 48 | 64 | trunk8 | 477.97 | 223.23 | 2.141× | 221.66 |
| 48 | 64 | trunk16 | 532.77 | 261.04 | 2.041× | 263.66 |
| 48 | 64 | forest16 | 526.32 | 252.94 | 2.081× | 251.97 |

Portable achieved **2.218×** geometric-mean graph speedup and **2.216×**
eager speedup. The minimum graph speedup was 1.987×. The maximum ratio of
absolute error to the allowed error in the graph run was 0.731. Both runs
verified every output of 5,760 measured calls each.

The build includes SM75, SM80 and SM90 binaries plus PTX for the highest
target. SM80 and SM90 were cross-compiled. Native BF16 correctness, runtime
resources and performance on those devices remain unverified. Whole-call
fusion is available by explicit selection only.

## Development

Use `./bolt.sh build` for incremental builds, `./bolt.sh build --force` after
changing compilers in place, and `GDN_TREE_VERIFY_CUDA_ARCHS="80;86;90"` to
override build targets. The extension lives in `.build/lib`. Use
`./bolt.sh clean` for build products or `./bolt.sh clean --all` to also
remove the virtual environment and local tools. See `./bolt.sh help` for
all commands.
