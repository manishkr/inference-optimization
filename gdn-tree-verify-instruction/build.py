"""Build the CUDA extension into .build/lib, skipping the build when sources are unchanged."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / ".build"
COMPILER = TARGET / "compiler.json"
BUILD_ENV = (
    "GDN_TREE_VERIFY_CUDA_ARCHS",
    "CUDA_HOME",
    "CUDA_PATH",
    "CC",
    "CXX",
    "PYTORCH_NVCC",
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
)


def compiler_metadata():
    """Read the compiler recorded with the last successful extension build."""
    return json.loads(COMPILER.read_text())


def record_compiler(env):
    # Use the actual Ninja command, including any PyTorch compiler wrapper.
    lines = (TARGET / "temp/build.ninja").read_text().splitlines()
    command = next(
        line.removeprefix("nvcc = ") for line in lines if line.startswith("nvcc = ")
    )
    version = subprocess.check_output(
        [*shlex.split(command), "--version"], cwd=ROOT, env=env, text=True
    ).strip()
    COMPILER.write_text(json.dumps({"nvcc_command": command, "nvcc": version}) + "\n")


def wheel_cuda_home():
    """CUDA toolkit installed from pip wheels into the environment, if present."""
    try:
        import nvidia
    except ImportError:
        return None
    for root in nvidia.__path__:
        home = Path(root) / "cu13"
        if (home / "bin" / "nvcc").exists():
            return home
    return None


def toolchain():
    return json.dumps({key: os.getenv(key) for key in BUILD_ENV})


def fingerprint():
    digest = hashlib.sha256()
    digest.update(toolchain().encode())
    for path in [
        ROOT / "build.py",
        ROOT / "setup.py",
        ROOT / "uv.lock",
        *sorted((ROOT / "csrc").rglob("*")),
    ]:
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def build(force=False):
    TARGET.mkdir(parents=True, exist_ok=True)
    stamp = TARGET / "source.sha256"
    overrides = TARGET / "toolchain.sha256"
    tools = hashlib.sha256(toolchain().encode()).hexdigest()
    changed = not overrides.exists() or overrides.read_text().strip() != tools
    current = fingerprint()
    libraries = list((TARGET / "lib").glob("_gdn_tree_verify*.so"))
    if (
        force
        or changed
        or not COMPILER.exists()
        or len(libraries) != 1
        or not stamp.exists()
        or stamp.read_text().strip() != current
    ):
        # Ninja cannot see flags injected through the nvcc environment.
        stamp.unlink(missing_ok=True)
        if force or changed:
            overrides.unlink(missing_ok=True)
            for obj in (TARGET / "temp").rglob("*.o"):
                obj.unlink()
        for old in libraries:
            old.unlink()
        env = {**os.environ, "MAX_JOBS": os.environ.get("MAX_JOBS", "2")}
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        subprocess.run(
            [
                sys.executable,
                "setup.py",
                "build_ext",
                "--build-temp",
                str(TARGET / "temp"),
                "--build-lib",
                str(TARGET / "lib"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        record_compiler(env)
        overrides.write_text(tools + "\n")
        stamp.write_text(current + "\n")
    return TARGET / "lib"


if __name__ == "__main__":
    print(build(force="--force" in sys.argv[1:]))
