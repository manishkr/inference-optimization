"""Time shared-prefix attention with fresh inputs and a cold L2 cache."""
import argparse
import json
from pathlib import Path
import random
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build  # noqa: E402
import forkattention as fa  # noqa: E402
from forkattention.testing import performance_cases, quick_cases, random_inputs  # noqa: E402


def batch_size(case):
    return min(64, max(1, (1 << 30) // case.input_bytes))


def measure(case, backend, device, flush, events, seed):
    count = batch_size(case)
    rng = torch.Generator(device=device).manual_seed(seed)
    inputs = [random_inputs(case, rng, device) for _ in range(count)]
    # Create all input tensors before the timed sequence. Holding results prevents
    # allocator reuse from serializing independent measurements.
    outputs = []
    torch.cuda._sleep(10_000_000)
    for args, (start, end) in zip(inputs, events):
        flush.zero_()
        start.record()
        outputs.append(fa.fork_attention(*args, backend=backend))
        end.record()
    events[count-1][1].synchronize()
    return statistics.fmean(a.elapsed_time(b)*1000 for a, b in events[:count])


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
    samples = args.samples if args.samples is not None else (60 if args.full else 20 if args.quick else 10)
    reps = args.repetitions if args.repetitions is not None else (3 if args.full or args.quick else 1)
    if min(samples, reps) < 1 or args.warmup < 0:
        parser.error("samples and repetitions must be positive and warmup nonnegative")
    build.build()
    device = fa.best_device()
    torch.cuda.set_device(fa._device_index(device))
    chosen = args.backend or fa.backend(device)
    available = fa.available_backends(device)
    if chosen not in available:
        parser.error(f"{chosen} unavailable on {device}, available backends are {available}")
    compare = args.compare and chosen != "starter" and "starter" in available
    if args.compare and not compare:
        print("Native BF16 starter unavailable on this GPU, running latency only."
              if "starter" not in available else "Starter already selected, running latency only.")
    backends = [chosen, "starter"] if compare else [chosen]
    cases = performance_cases()
    if args.quick:
        subset = {c.dims for c in quick_cases()[-2:]}
        cases = [c for c in cases if c.dims in subset]
    props = torch.cuda.get_device_properties(device)
    flush = torch.empty(max(2 * props.L2_cache_size, 1 << 24), device=device, dtype=torch.uint8)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(64)]
    config = dict(device=props.name, backend=chosen, compared=compare, samples=samples,
                  repetitions=reps, warmup=args.warmup, max_calls=64, max_input_bytes=1 << 30,
                  flush_bytes=flush.numel(), seed=7541, torch=torch.__version__)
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
            seed = config["seed"] + (rep * len(cases) + cases.index(case)) * (samples + args.warmup) + j
            for name in names:
                us = measure(case, name, device, flush, events, seed)
                if j >= 0:
                    results[case, name][rep].append(us)
            current = results[case, chosen][rep]
            if len(current) == samples:
                print(f"rep {rep + 1}/{reps}  {case.name:<39} "
                      f"{statistics.median(current):12.2f} us", flush=True)

    rows = []
    for c in cases:
        medians = [statistics.median(batch) for batch in results[c, chosen]]
        us = statistics.median(medians)
        parts, length, temp, cap, starter_temp, rows_per_tile, tokens = fa._extension().plan(
            *c.dims, fa._device_index(device), chosen, 0, 0)
        row = dict(case=c.name, calls=batch_size(c), input_bytes=c.input_bytes,
                   median_us=us, repetition_medians_us=medians, tflops=c.flops / us / 1e6,
                   temporary_bytes=temp, temporary_limit=cap, starter_temporary_bytes=starter_temp,
                   partitions=parts, partition_length=length, query_tile=rows_per_tile, kv_tile=tokens)
        if compare:
            base = [statistics.median(batch) for batch in results[c, "starter"]]
            baseline = statistics.median(base)
            row.update(starter_medians_us=base, starter_us=baseline, speedup=baseline/us)
        rows.append(row)
        print(f"{c.name:<39} {us:12.2f} us  {row['tflops']:6.3f} TFLOP/s  {temp:10d} B"
              + (f"  {row['speedup']:.3f}x" if compare else ""))
    summary = {"geomean_us": statistics.geometric_mean(r["median_us"] for r in rows)}
    if compare:
        summary["geomean_speedup"] = statistics.geometric_mean(r["speedup"] for r in rows)
    print(json.dumps(summary))
    if args.output:
        args.output.write_text(json.dumps({**config, **summary, "cases": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
