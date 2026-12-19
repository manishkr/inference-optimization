#include "backends.h"
#include <ATen/cuda/EmptyTensor.h>
#include <algorithm>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
#include <mutex>
#include <torch/csrc/utils/pybind.h>

namespace {
using i64 = int64_t;
struct Device {
  int sms;
  bool portable, native;
};

Device hardware(int index) {
  static std::mutex lock;
  static std::map<int, Device> cache;
  std::lock_guard<std::mutex> guard(lock);
  if (auto it = cache.find(index); it != cache.end())
    return it->second;
  TORCH_CHECK(index >= 0 && index < c10::cuda::device_count(),
              "invalid CUDA device ", index);
  int major, minor, sms;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, index));
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, index));
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, index));
  constexpr int builds[] = {XT_ARCHS};
  const int cc = major * 10 + minor;
  // A compatible cubin wins over JIT. Only the highest target also has PTX.
  int image = 0, highest = 0;
  for (int target : builds) {
    if (target / 10 == major && target <= cc)
      image = std::max(image, target);
    highest = std::max(highest, target);
  }
  if (!image && cc >= highest)
    image = highest;
  return cache[index] = Device{sms, image >= 75, image >= 80};
}

std::vector<std::string> available(int index) {
  Device d = hardware(index);
  std::vector<std::string> names;
  if (d.native)
    names.emplace_back("fast");

  if (d.portable) {
    names.emplace_back("portable");
    names.emplace_back("starter");
  }
  return names;
}

std::string choose(int index, const std::string &requested = "") {
  auto names = available(index);
  TORCH_CHECK(!names.empty(), "no compatible CUDA image for device ", index,
              ". Rebuild with XOR_TRELLIS_CUDA_ARCHS set for this device");
  if (requested.empty())
    return names.front();
  TORCH_CHECK(
      std::find(names.begin(), names.end(), requested) != names.end(),
      "backend '", requested, "' unavailable on cuda:", index,
      " (check compiled architectures and compute capability)");
  return requested;
}
struct Plan {
  std::string name;
  int parts, width, bytes;
};
Plan plan(i64 b, i64 n, i64 k, int device, const std::string &name,
          int forced) {
  TORCH_CHECK(b >= 1 && b <= 4 && n >= 16 && n <= 32768 && n % 16 == 0 &&
                  k >= 32 && k <= 32768 && k % 32 == 0,
              "invalid B, N or K");
  auto selected = choose(device, name);
  int groups = k / 32, strips = n / 16, cap = std::min(16, groups);
  TORCH_CHECK(forced >= 0 && forced <= cap &&
                  (selected != "starter" || forced <= 1),
              "invalid partition count");
  int p = forced ? forced
          : selected == "starter"
              ? 1
              : std::min(cap, (4 * hardware(device).sms + strips - 1) / strips);
  return {selected, p, (groups + p - 1) / p, p == 1 ? 0 : int(4 * b * n * p)};
}
at::Tensor gemv(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s,
                const std::string &name, int forced) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && w.dim() == 3 && s.dim() == 2,
              "expected CUDA x[B,K], weights[N/16,K/16,64], scales[N,K/32]");
  for (auto t : {&x, &w, &s}) {
    TORCH_CHECK(t->device() == x.device() && t->layout() == at::kStrided &&
                    t->is_contiguous() && !t->is_neg(),
                "expected contiguous inputs on one device");
    TORCH_CHECK(uintptr_t(t->data_ptr()) % 16 == 0,
                "expected 16-byte alignment");
  }
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
                  w.scalar_type() == at::kByte && s.scalar_type() == at::kByte,
              "expected bfloat16, uint8, uint8");
  c10::cuda::CUDAGuard guard(x.device());
  auto cfg =
      plan(x.size(0), s.size(0), x.size(1), x.get_device(), name, forced);
  int b = x.size(0), n = s.size(0), k = x.size(1);
  TORCH_CHECK(w.size(0) == n / 16 && w.size(1) == k / 16 && w.size(2) == 64 &&
                  s.size(1) == k / 32,
              "incompatible shapes");
  auto y = at::detail::empty_cuda({b, n}, x.options());
  at::Tensor tmp;
  if (cfg.bytes)
    tmp = at::detail::empty_cuda({cfg.parts, b, n},
                                 x.options().dtype(at::kFloat));
  Args a{(const uint32_t *)w.data_ptr(),
         s.data_ptr<uint8_t>(),
         (const uint16_t *)x.data_ptr(),
         (uint16_t *)y.data_ptr(),
         n,
         k,
         b,
         cfg.bytes ? tmp.data_ptr<float>() : nullptr};
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto launch = cfg.name == "starter" ? starter
                : cfg.name == "fast"  ? fast
                                      : portable;
  launch(a, b, cfg.parts, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (cfg.bytes) {
    merge(a, b, cfg.parts, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return y;
}
} // namespace
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemv", &gemv);
  m.def("backend", [](int d) { return choose(d); });
  m.def("available_backends", &available);
  m.attr("archs") = std::vector<int>{XT_ARCHS};
  m.def("plan",
        [](i64 b, i64 n, i64 k, int d, const std::string &name, int forced) {
          auto p = plan(b, n, k, d, name, forced);
          return pybind11::make_tuple(p.parts, p.width, p.bytes, 64 * b * n);
        });
}
