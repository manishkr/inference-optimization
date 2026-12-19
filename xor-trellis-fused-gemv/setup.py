import os
from pathlib import Path

from build import wheel_cuda_home

if "CUDA_HOME" not in os.environ and (home := wheel_cuda_home()):
    os.environ["CUDA_HOME"] = str(home)

from setuptools import setup  # noqa: E402
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension  # noqa: E402

ARCHS = [a.strip() for a in os.environ.get("XOR_TRELLIS_CUDA_ARCHS", "75;80;90").split(";") if a.strip()]
if not ARCHS or any(not a.isdecimal() or int(a) < 75 or str(int(a)) != a for a in ARCHS):
    raise ValueError("XOR_TRELLIS_CUDA_ARCHS must contain SM numbers >= 75, e.g. 75;80;90")
ARCHS = sorted(set(ARCHS), key=int)
HIGHEST = ARCHS[-1]
GENCODE = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in ARCHS]
GENCODE.append(f"-gencode=arch=compute_{HIGHEST},code=compute_{HIGHEST}")

extension = CUDAExtension(
    "_xor_trellis",
    ["csrc/api.cpp", "csrc/gemv_tensorcore.cu", "csrc/gemv_portable.cu", "csrc/gemv_starter.cu", "csrc/merge.cu"],
    depends=["csrc/params.h", "csrc/common.cuh", "csrc/backends.h"],
    extra_compile_args={
        "cxx": ["-DXT_ARCHS=" + ",".join(ARCHS), "-O3", "-g0", "-std=c++17"],
        "nvcc": [
            "-O3",
            "-std=c++17",
            "--threads", "1",
            "-lineinfo",
            *GENCODE,
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
    },
)

cuda_lib = Path(CUDA_HOME) / "lib"
if not (cuda_lib / "libcudart.so").exists():
    versioned = sorted(cuda_lib.glob("libcudart.so.*"))
    if versioned:
        extension.libraries = [lib for lib in extension.libraries if lib != "cudart"]
        extension.extra_link_args = [f"-l:{versioned[0].name}"]

setup(
    name="xor_trellis",
    version="0.1.0",
    packages=[],
    ext_modules=[extension],
    cmdclass={"build_ext": BuildExtension},
)
