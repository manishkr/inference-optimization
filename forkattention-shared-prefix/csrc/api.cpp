#include <ATen/cuda/EmptyTensor.h>
#include <torch/csrc/utils/pybind.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include "backends.h"

namespace {
using namespace fa;
using i64 = int64_t;
struct Device {
  int sms, smem;
  bool portable, native;
};

Device hardware(int index) {
  static std::mutex lock;
  static std::map<int, Device> cache;
  std::lock_guard<std::mutex> guard(lock);
  if (auto it = cache.find(index); it != cache.end()) return it->second;
  TORCH_CHECK(index >= 0 && index < c10::cuda::device_count(), "invalid CUDA device ", index);
  int major, minor, sms, smem;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, index));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, index));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, index));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, index));
  constexpr int builds[] = {FORK_ARCHS};
  const int cc = major * 10 + minor;
  // A compatible cubin wins over JIT. Only the highest target also has PTX.
  int image = 0, highest = 0;
  for (int target : builds) {
    if (target / 10 == major && target <= cc) image = std::max(image, target);
    highest = std::max(highest, target);
  }
  if (!image && cc >= highest) image = highest;
  return cache[index] = Device{sms, smem, image >= 75, image >= 80};
}

std::vector<std::string> available(int index) {
  Device d = hardware(index);
  std::vector<std::string> names;
  if (d.native && d.smem >= 66 * 1024) names.emplace_back("fast");
  if (d.native && d.smem >= 99 * 1024) names.emplace_back("starter");
  if (d.portable) names.emplace_back("portable");
  return names;
}

std::string choose(int index, const std::string& requested = "") {
  auto names = available(index);
  TORCH_CHECK(!names.empty(), "no compatible CUDA image for device ", index,
              ". Rebuild with FORKATTENTION_CUDA_ARCHS set for this device");
  if (requested.empty()) return names.front();
  TORCH_CHECK(std::find(names.begin(), names.end(), requested) != names.end(), "backend '", requested,
              "' unavailable on cuda:", index,
              " (check compiled architectures, compute capability and shared memory)");
  return requested;
}

Shape shape(i64 b, i64 r, i64 p, i64 s, i64 hq, i64 hkv) {
  TORCH_CHECK(b >= 1 && b <= 8 && r >= 1 && r <= 64 && p >= 1 && p <= 16384 && s >= 1 && s <= 256,
              "expected B=1..8, R=1..64, P=1..16384, S=1..256");
  TORCH_CHECK((hq == 8 && hkv == 2) || ((hq == 16 || hq == 24) && hkv == 4),
              "expected (Hq, Hkv) of (8,2), (16,4) or (24,4)");
  return {int(b), int(r), int(hq), int(hkv), int(p), int(s)};
}

i64 product(std::initializer_list<i64> dims) {
  i64 n = 1;
  for (i64 d : dims) {
    TORCH_CHECK(d > 0 && n <= std::numeric_limits<i64>::max() / d, "size overflow");
    n *= d;
  }
  return n;
}

i64 ceildiv(i64 a, i64 b) { return (a + b - 1) / b; }

// All dimensions have been range-checked before conversion to grid dimensions.
// Only partition counts, tile counts and per-head row counts narrow to int.
Part split(Shape s, int rows, int sms, int requested = 0) {
  i64 tiles = ceildiv(i64(s.S) * s.Hq / s.Hkv, rows);
  i64 blocks = product({s.B, s.Hkv, s.R, tiles});
  i64 want = requested ? requested : ceildiv(2LL * sms, blocks);
  want = std::min<i64>(want, std::max(1, s.P / 256));
  i64 length = ceildiv(ceildiv(s.P, want), 64) * 64;
  return {int(ceildiv(s.P, length)), int(length), rows, int(tiles), int(product({s.R, tiles, rows}))};
}

i64 bytes(Shape s, Part p) {
  return p.nparts == 1 ? 0 : product({s.B, s.Hkv, p.rows_pad, p.nparts, D + 2, 4});
}

struct Plan {
  Part part;
  std::string backend;
  int warps, tokens;
  i64 temp, limit, starter;
};

Plan plan(Shape s, int index, const std::string& requested, int forced = 0, int variant = 0) {
  const auto name = choose(index, requested);
  const Device d = hardware(index);
  TORCH_CHECK(forced >= 0 && forced <= 64, "invalid split override");
  TORCH_CHECK(variant >= 0 && variant <= 4 && (!variant || name == "portable"),
              "invalid portable tile override");
  const Part baseline = split(s, 64, d.sms);
  const i64 starter = bytes(s, baseline);
  const i64 input = product({s.B, D, 2, i64(s.R) * s.S * s.Hq + 2LL * s.Hkv * (s.P + s.R * s.S)});
  const i64 cap = std::max(input, starter) + (1LL << 20);
  int rows = 64, warps = 4, tokens = 64;
  if (name == "portable") {
    warps = (variant == 1 || variant == 2) ? 4 : 8;
    rows = warps * (variant == 1 ? 1 : 2);
    tokens = variant == 4 ? 16 : 8;
  } else if (name == "fast") {
    const i64 blocks128 = product({s.B, s.Hkv, s.R, ceildiv(s.S * s.Hq / s.Hkv, 128)});
    if (d.smem >= 132 * 1024 && blocks128 >= d.sms && s.S * s.Hq / s.Hkv >= 128) {
      rows = 128;
      warps = 8;
      tokens = d.smem >= 198 * 1024 ? 64 : 32;
    } else {
      tokens = d.smem >= 165 * 1024 ? 64 : (d.smem >= 99 * 1024 ? 32 : 16);
    }
  }
  Part pt = split(s, rows, d.sms, forced);
  while (bytes(s, pt) > cap) pt = split(s, rows, d.sms, pt.nparts - 1);
  return {pt, name, warps, tokens, bytes(s, pt), cap, starter};
}

void check(const at::Tensor& x, const char* name, at::Device device, at::IntArrayRef dims) {
  TORCH_CHECK(x.device() == device && x.is_cuda(), name, " must be on ", device);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, name, " must have dtype bfloat16");
  TORCH_CHECK(x.sizes() == dims, name, " must have shape ", dims);
  TORCH_CHECK(x.layout() == at::kStrided && x.is_contiguous() && !x.is_neg(), name,
              " must be contiguous, dense and unmodified by view flags");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, name, " must be 16-byte aligned");
}

at::Tensor attention(const at::Tensor& q, const at::Tensor& sk, const at::Tensor& sv,
                     const at::Tensor& bk, const at::Tensor& bv, const std::string& backend, int forced,
                     int variant) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 5 && sk.dim() == 4,
              "expected CUDA query [B,R,S,Hq,256] and shared_k [B,Hkv,P,256]");
  Shape s = shape(q.size(0), q.size(1), sk.size(2), q.size(2), q.size(3), sk.size(1));
  auto device = q.device();
  check(q, "query", device, {s.B, s.R, s.S, s.Hq, D});
  check(sk, "shared_k", device, {s.B, s.Hkv, s.P, D});
  check(sv, "shared_v", device, sk.sizes());
  check(bk, "branch_k", device, {s.B, s.R, s.Hkv, s.S, D});
  check(bv, "branch_v", device, bk.sizes());

  const c10::cuda::CUDAGuard guard(device);
  const Plan cfg = plan(s, device.index(), backend, forced, variant);
  // Use PyTorch's CUDA allocator directly. The public empty operator can launch
  // deterministic fills. We write every output and every partial read by merge.
  at::Tensor out = at::detail::empty_cuda(q.sizes(), q.options());
  Params p{s,
           cfg.part,
           q.data_ptr(),
           sk.data_ptr(),
           sv.data_ptr(),
           bk.data_ptr(),
           bv.data_ptr(),
           out.data_ptr(),
           nullptr,
           nullptr,
           nullptr};
  at::Tensor workspace;
  if (cfg.temp) {
    const i64 n = cfg.temp / (4 * (D + 2));
    workspace = at::detail::empty_cuda({cfg.temp / 4}, q.options().dtype(at::kFloat));
    p.numerator = workspace.data_ptr<float>();
    p.maximum = p.numerator + n * D;
    p.denominator = p.maximum + n;
  }
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
  if (cfg.backend == "portable")
    portable(p, cfg.warps, cfg.tokens, stream);
  else
    tensorcore(p, cfg.tokens, cfg.backend == "fast", stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (cfg.temp) {
    merge(p, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attention", &attention);
  m.def("available_backends", &available);
  m.def("backend", [](int d) { return choose(d); });
  m.def("plan", [](i64 b, i64 r, i64 p, i64 s, i64 hq, i64 hkv, int device, std::string backend,
                   int forced, int variant) {
    const Plan c = plan(shape(b, r, p, s, hq, hkv), device, backend, forced, variant);
    return pybind11::make_tuple(c.part.nparts, c.part.part_len, c.temp, c.limit, c.starter, c.part.TR,
                                c.tokens);
  });
}
