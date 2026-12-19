"""Time fused XOR-Trellis GEMV with fresh inputs and a cold L2 cache."""

import argparse
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import xor_trellis as xt
from xor_trellis.testing import performance_cases, quick_cases, random_inputs


def driver_version():
    """The driver can be usable even in containers without nvidia-smi."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return next((line.strip() for line in output.splitlines() if line.strip()), None)


def batch_size(case):
    return min(64, max(1, (1 << 30) // case.input_bytes))


def measure(case, backend, device, flush, events, seed):
    count = batch_size(case)
    rng = torch.Generator(device=device).manual_seed(seed)
    inputs = [random_inputs(case, rng, device) for _ in range(count)]
    # Create all input tensors before the timed sequence. Holding results prevents
    # allocator reuse from serializing independent measurements.
    outputs = []
    torch.cuda._sleep(1_000_000)
    for args, (start, end) in zip(inputs, events):
        flush.zero_()
        start.record()
        outputs.append(xt.xor_trellis_gemv(*args, backend=backend))
        end.record()
    events[count - 1][1].synchronize()
    return statistics.median(a.elapsed_time(b) * 1000 for a, b in events[:count])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--backend", choices=("portable", "fast", "starter"))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--samples", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples = (
        args.samples
        if args.samples is not None
        else (60 if args.full else 20 if args.quick else 10)
    )
    reps = (
        args.repetitions
        if args.repetitions is not None
        else (3 if args.full or args.quick else 1)
    )
    if min(samples, reps) < 1 or args.warmup < 0:
        parser.error("samples and repetitions must be positive and warmup nonnegative")
    build.build()
    device = xt.best_device()
    torch.cuda.set_device(xt._device_index(device))
    chosen = args.backend or xt.backend(device)
    available = xt.available_backends(device)
    if chosen not in available:
        parser.error(
            f"{chosen} unavailable on {device}, available backends are {available}"
        )
    compare = args.compare and chosen != "starter" and "starter" in available
    if args.compare and not compare:
        print(
            "Starter unavailable on this GPU, running latency only."
            if "starter" not in available
            else "Starter already selected, running latency only."
        )
    backends = [chosen, "starter"] if compare else [chosen]
    cases = performance_cases()
    if args.quick:
        subset = {c.dims for c in quick_cases()[-2:]}
        cases = [c for c in cases if c.dims in subset]
    props = torch.cuda.get_device_properties(device)
    flush = torch.empty(
        max(2 * props.L2_cache_size, 1 << 24), device=device, dtype=torch.uint8
    )
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(64)
    ]
    config = {
        "device": props.name,
        "backend": chosen,
        "compared": compare,
        "samples": samples,
        "repetitions": reps,
        "warmup": args.warmup,
        "max_calls": 64,
        "max_input_bytes": 1 << 30,
        "flush_bytes": flush.numel(),
        "seed": 7541,
        "torch": torch.__version__,
    }
    config.update(
        compute_capability=torch.cuda.get_device_capability(device),
        sms=props.multi_processor_count,
        architectures=xt._extension().archs,
        driver=driver_version(),
        **build.compiler_metadata(),
        cuda=torch.version.cuda,
        warmup_batches=args.warmup,
    )
    print(json.dumps(config), flush=True)
    schedule = random.Random(config["seed"])
    results = {(c, name): [[] for _ in range(reps)] for c in cases for name in backends}
    for rep in range(reps):
        order = list(cases)
        schedule.shuffle(order)
        # Interleave the full run so thermal drift is spread across all cases.
        # Short development runs keep batches grouped to minimize allocation churn.
        if args.full:
            batches = [(c, j) for j in range(-args.warmup, 0) for c in order]
            measured = [(c, j) for c in order for j in range(samples)]
            schedule.shuffle(measured)
            batches.extend(measured)
        else:
            batches = [(c, j) for c in order for j in range(-args.warmup, samples)]
        for case, j in batches:
            names = backends[:]
            schedule.shuffle(names)
            seed = (
                config["seed"]
                + (rep * len(cases) + cases.index(case)) * (samples + args.warmup)
                + j
            )
            for name in names:
                us = measure(case, name, device, flush, events, seed)
                if j >= 0:
                    results[case, name][rep].append(us)
            current = results[case, chosen][rep]
            if len(current) == samples:
                print(
                    f"rep {rep + 1}/{reps}  {case.name:<39} "
                    f"{statistics.median(current):12.2f} us",
                    flush=True,
                )

    rows = []
    for c in cases:
        medians = [statistics.median(batch) for batch in results[c, chosen]]
        us = statistics.median(medians)
        parts, width, temp, cap = xt._extension().plan(
            *c.dims, xt._device_index(device), chosen, 0
        )

        def mad(name, centers, c=c):
            return [
                statistics.median(abs(v - center) for v in batch)
                for center, batch in zip(centers, results[c, name])
            ]

        row = {
            "case": c.name,
            "dims": c.dims,
            "calls": batch_size(c),
            "input_bytes": c.input_bytes,
            "median_us": us,
            "repetition_medians_us": medians,
            "mad_us": mad(chosen, medians),
            "tflops": c.flops / us / 1e6,
            "effective_gbps": c.weight_bytes / us / 1e3,
            "temporary_bytes": temp,
            "temporary_limit": cap,
            "partitions": parts,
            "groups_per_part": width,
        }
        if compare:
            base = [statistics.median(batch) for batch in results[c, "starter"]]
            baseline = statistics.median(base)
            row.update(
                starter_medians_us=base,
                starter_mad_us=mad("starter", base),
                starter_us=baseline,
                speedup=baseline / us,
            )
        rows.append(row)
        print(
            f"{c.name:<39} {us:12.2f} us  {row['tflops']:6.3f} TFLOP/s  {temp:10d} B"
            f"  {row['effective_gbps']:6.2f} GB/s  P={parts}  MAD={statistics.median(row['mad_us']):.2f} us"
            + (f"  {row['speedup']:.3f}x" if compare else "")
        )
    summary = {"geomean_us": statistics.geometric_mean(r["median_us"] for r in rows)}
    if compare:
        summary["geomean_speedup"] = statistics.geometric_mean(
            r["speedup"] for r in rows
        )
        summary["regressions"] = [r["case"] for r in rows if r["speedup"] < 1]
        summary["by_batch"] = {
            b: statistics.geometric_mean(
                r["speedup"] for r in rows if r["dims"][0] == b
            )
            for b in sorted({r["dims"][0] for r in rows})
        }
    print(json.dumps(summary))
    if args.output:
        args.output.write_text(
            json.dumps({**config, **summary, "cases": rows}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
