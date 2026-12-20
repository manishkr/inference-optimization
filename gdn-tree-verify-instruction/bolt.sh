#!/usr/bin/env bash
# Developer entry point: environment setup, build, tests, benchmark.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TOOLS_DIR="${BOLT_TOOLS_DIR:-$ROOT/.tools}"
UV_VERSION="0.7.12"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
export PYTHONDONTWRITEBYTECODE=1
export UV_LINK_MODE=hardlink

info() { printf '[INFO] %s\n' "$*"; }
ok() { printf '[OK] %s\n' "$*"; }
die() { printf '[ERROR] %s\n' "$*" >&2; exit "${2:-1}"; }

find_uv() {
    if [[ -n "${UV:-}" ]]; then
        printf '%s\n' "$UV"
    elif [[ -x "$TOOLS_DIR/bin/uv" ]]; then
        printf '%s\n' "$TOOLS_DIR/bin/uv"
    elif command -v uv >/dev/null 2>&1; then
        command -v uv
    fi
}

uv_cmd() {
    local uv
    uv=$(find_uv)
    [[ -n "$uv" ]] || die "uv not found; run ./bolt.sh setup first"
    RUST_LOG=warn "$uv" "$@"
}

install_uv() {
    [[ -n "$(find_uv)" ]] && return
    local target
    case "$(uname -s)/$(uname -m)" in
        Linux/x86_64) target=x86_64-unknown-linux-gnu ;;
        Linux/aarch64) target=aarch64-unknown-linux-gnu ;;
        *) die "unsupported platform $(uname -s)/$(uname -m)" ;;
    esac
    info "Installing uv $UV_VERSION into $TOOLS_DIR/bin"
    mkdir -p "$TOOLS_DIR/bin"
    curl --proto '=https' --tlsv1.2 -fsSL --retry 3 \
        "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$target.tar.gz" |
        tar -xz -C "$TOOLS_DIR/bin" --strip-components=1 "uv-$target/uv"
}

python_run() {
    [[ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]] || die "environment missing; run ./bolt.sh setup first"
    (cd "$ROOT" && uv_cmd run --project "$ROOT" --frozen --no-sync python "$@")
}

cmd_setup() {
    command -v nvidia-smi >/dev/null 2>&1 || info "nvidia-smi not found; GPU tests and benchmarks need an NVIDIA driver"
    install_uv
    local cache
    cache=$(uv_cmd cache dir)
    mkdir -p "$cache"
    [[ "$(stat -c %d "$cache")" == "$(stat -c %d "$ROOT")" ]] ||
        die "Set UV_CACHE_DIR to a directory on the project filesystem for hardlink installs"
    df -h "$ROOT"
    info "Syncing Python environment from uv.lock"
    uv_cmd sync --project "$ROOT" --locked --managed-python
    cmd_build
    df -h "$ROOT"
    ok "Ready. Try ./bolt.sh info, ./bolt.sh test, ./bolt.sh bench --quick"
}

cmd_build() {
    local force=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --force) force=(--force) ;;
            *) die "unknown build option: $1" 2 ;;
        esac
        shift
    done
    info "Building CUDA extension"
    python_run "$ROOT/build.py" "${force[@]}"
}

cmd_test() {
    if [[ "${1:-}" == --sanitizer ]]; then
        shift
        # Check in the caller's environment. Compute Sanitizer can remove an
        # empty CUDA_VISIBLE_DEVICES when starting its child process.
        python_run -c 'import sys, torch
if not torch.cuda.is_available():
    sys.exit("Sanitizer validation requires a visible CUDA device. Check the driver and CUDA_VISIBLE_DEVICES.")'
        export PATH="$TOOLS_DIR/bin:$PATH"
        command -v compute-sanitizer >/dev/null || die "Compute Sanitizer is unavailable. Install it and add it to PATH." 2
        cmd_build
        cd "$ROOT"
        local tool
        for tool in memcheck racecheck; do
            compute-sanitizer --tool "$tool" --error-exitcode 1 "$UV_PROJECT_ENVIRONMENT/bin/python" \
                -m pytest -p no:cacheprovider --require-cuda tests/test_contract.py -k sanitizer "$@"
        done
        return
    fi
    local paths=() args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --cpu) paths+=(tests/test_oracle.py tests/test_cli.py) ;;
            --gpu) paths+=(tests/test_correctness.py tests/test_contract.py); args+=(--require-cuda) ;;
            --all) paths+=(tests) ;;
            *) args+=("$1") ;;
        esac
        shift
    done
    [[ ${#paths[@]} -gt 0 ]] || paths=(tests)
    python_run -m pytest -p no:cacheprovider "${paths[@]}" "${args[@]}"
}

cmd_bench() {
    python_run "$ROOT/benchmarks/bench.py" "$@"
}

cmd_cases() {
    local kind=correctness
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --quick) kind=quick ;;
            --perf) kind=performance ;;
            --correctness) kind=correctness ;;
            *) die "unknown cases option: $1" 2 ;;
        esac
        shift
    done
    python_run -c "
from gdn_tree_verify.testing import correctness_cases, performance_cases, quick_cases
cases = {'quick': quick_cases, 'performance': performance_cases,
         'correctness': correctness_cases}['$kind']()
print('\n'.join(c.name for c in cases))
print(f'# {len(cases)} $kind cases')"
}

cmd_info() {
    python_run -c "
import platform, sys, torch, gdn_tree_verify
from build import compiler_metadata
try:
    meta = compiler_metadata()
    nvcc = meta['nvcc'].split('release ')[-1].split(',')[0]
    nvcc += ' (' + meta['nvcc_command'] + ')'
except FileNotFoundError:
    nvcc = 'no recorded build'
print(f'python      {platform.python_version()}')
print(f'torch       {torch.__version__} (CUDA {torch.version.cuda})')
print(f'nvcc        {nvcc}')
if not torch.cuda.is_available():
    sys.exit('no CUDA device available')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'cuda:{i}      {p.name}, sm_{p.major}{p.minor}, {p.multi_processor_count} SMs, {p.total_memory / 2**30:.1f} GiB')
best = gdn_tree_verify.best_device()
print(f'selected    {best} ({torch.cuda.get_device_name(best)})')
try:
    print(f'backend     {gdn_tree_verify.backend(best)} (available: {\", \".join(gdn_tree_verify.available_backends(best))})')
except RuntimeError as error:
    print(f'backend     unknown: {error}')"
}

cmd_clean() {
    local all=0
    [[ "${1:-}" == --all ]] && all=1
    info "Removing build output"
    rm -rf -- "$ROOT/.build" "$ROOT/.pytest_cache"
    find "$ROOT" -path "$ROOT/.venv" -prune -o -name __pycache__ -type d -exec rm -rf -- {} +
    if (( all )); then
        info "Removing Python environment and local tools"
        rm -rf -- "$ROOT/.venv" "$ROOT/.tools"
    fi
    ok "Clean"
}

cmd_help() {
    cat <<EOF
Usage: ./bolt.sh COMMAND [OPTIONS]

Commands:
  setup                 Install uv if missing, sync the locked environment, build
  build [--force]       Build the CUDA extension (skipped when sources are unchanged)
  test [MODE] [ARGS]    Run the test suite; extra ARGS go to pytest
  bench [OPTIONS]       Measure latency on the selected GPU
  cases [KIND]          List test cases
  info                  Show toolchain, GPUs, selected GPU and backend
  clean [--all]         Remove build output (--all: also .venv and local tools)
  help                  Show this help

Test modes:
  --cpu                 Fixture, oracle and device-ranking checks (no GPU needed)
  --gpu                 Correctness against the FP64 oracle and runtime checks
  --all                 Everything (default)
  --full                Correctness cases with both seeds and precision fixtures
  --sanitizer           Run Compute Sanitizer memcheck and racecheck
  -k EXPR, -x, -v ...   Any pytest option

Benchmark options:
  --quick               Two representative performance cases
  --full                16 cases, 3 repetitions of 60 batches
  --backend NAME        Force reference, starter, portable or fast (default: automatic)
  --compare             Also time the starter and report the speedup
  --mode graph|eager    Timing mode (default graph)
  --tune                Compare dense, path and global solve variants
  --seed N              Input seed (default 7541)
  --samples N           Timed batches per repetition (default 20)
  --repetitions N       Repetitions per case (default 3)
  --warmup N            Untimed batches per repetition (default 2)
  --output PATH         Write results as JSON

Case kinds:
  --correctness         Default correctness cases
  --quick               Two quick cases
  --perf                16 benchmark cases

Environment:
  GDN_TREE_VERIFY_DEVICE      Use this device instead of the strongest GPU (e.g. cuda:1)
  GDN_TREE_VERIFY_CUDA_ARCHS  Target architectures for build (default "75;80;90")
  UV                      Path to a uv binary to use
  BOLT_TOOLS_DIR          Where setup installs uv (default .tools)

Examples:
  ./bolt.sh setup
  ./bolt.sh test --cpu
  ./bolt.sh test --gpu -k "n64"
  ./bolt.sh test --full
  ./bolt.sh bench --quick
  ./bolt.sh bench --compare --output results.json
EOF
}

command_name="${1:-help}"
[[ $# -gt 0 ]] && shift
case "$command_name" in
    setup) cmd_setup "$@" ;;
    build) cmd_build "$@" ;;
    test) cmd_test "$@" ;;
    bench) cmd_bench "$@" ;;
    cases) cmd_cases "$@" ;;
    info) cmd_info "$@" ;;
    clean) cmd_clean "$@" ;;
    help|-h|--help) cmd_help ;;
    *) cmd_help >&2; exit 2 ;;
esac
