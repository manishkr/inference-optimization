#include "backends.h"
#include <ATen/cuda/EmptyTensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>
using T = at::Tensor;
std::vector<T> verify(std::vector<T> a, int mode, bool debug) {
  TORCH_CHECK(a.size() == 7 && mode >= 0 && mode <= 5, "invalid arguments");
  auto s = a[0];
  TORCH_CHECK(s.is_cuda() && s.dim() == 4 && a[1].dim() == 1,
              "expected CUDA state and rank-one parents");
  c10::cuda::CUDAGuard guard(s.device());
  int64_t h = s.size(1), n = a[1].size(0);
  TORCH_CHECK((h == 16 || h == 32 || h == 48) &&
                  (n == 8 || n == 16 || n == 32 || n == 64),
              "unsupported HV or N");
  auto check = [&](int i, at::ScalarType type, at::IntArrayRef dims) {
    auto t = a[i];
    TORCH_CHECK(t.device() == s.device() && t.layout() == at::kStrided &&
                    t.is_contiguous() && t.scalar_type() == type &&
                    t.sizes() == dims,
                "invalid argument ", i);
  };
  check(0, at::kFloat, {1, h, 128, 128});
  check(1, at::kInt, {n});
  for (int i : {2, 3, 4})
    check(i, at::kBFloat16, {1, i == 4 ? h : 16, n, 128});
  for (int i : {5, 6})
    check(i, at::kFloat, {1, h, n});
  T y = at::detail::empty_cuda(a[4].sizes(), a[4].options());
  int64_t size = h * n * 128;
  int64_t count = mode == Reference ? 82
                  : mode == Fused
                      ? 0
                      : 2 * size + (32 + h) * n * n + h * n + 82 +
                            (mode == Starter ? size + 3 * h * 128 * 64 : 0);
  TORCH_CHECK(count * 4 <= 16777216, "workspace limit");
  T tmp = at::detail::empty_cuda({count}, s.options());
  std::vector<T> result{y};
  float *diag = nullptr;
  if (debug) {
    TORCH_CHECK(mode != Reference && mode != Fused, "compact diagnostics only");
    result.push_back(tmp);
    result.push_back(at::detail::empty_cuda({2, size}, s.options()));
    diag = result.back().data_ptr<float>();
  }
  run({int(h), int(n), s.data_ptr<float>(), a[1].data_ptr<int>(),
       (BF *)a[2].data_ptr(), (BF *)a[3].data_ptr(), (BF *)a[4].data_ptr(),
       a[5].data_ptr<float>(), a[6].data_ptr<float>(), (BF *)y.data_ptr(),
       diag},
      Mode(mode), tmp.data_ptr<float>(), c10::cuda::getCurrentCUDAStream());
  return result;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("verify", &verify);
  m.def("resources", [](int mode, int n) {
    pybind11::list result;
    for (auto r : resources(Mode(mode), n)) {
      pybind11::dict row;
      row["name"] = r.name;
      row["threads"] = r.threads;
      row["registers"] = r.regs;
      row["static_shared_bytes"] = r.static_bytes;
      row["dynamic_shared_bytes"] = r.dynamic_bytes;
      row["shared_bytes"] = r.static_bytes + r.dynamic_bytes;
      row["local_bytes"] = r.local_bytes;
      row["blocks_per_sm"] = r.blocks;
      result.append(row);
    }
    return result;
  });
  m.attr("archs") = std::vector<int>{GDN_ARCHS};
}
