"""Paired cold-cache CUDA latency measurements."""

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build
import gdn_tree_verify as gdn
from gdn_tree_verify.testing import (
    NumericalError,
    check,
    inputs,
    oracle,
    performance_cases,
    profile_call,
    quick_cases,
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    grid = p.add_mutually_exclusive_group()
    for flag in ("quick", "full"):
        grid.add_argument("--" + flag, action="store_true")
    p.add_argument("--mode", choices=["graph", "eager"], default="graph")
    p.add_argument("--compare", action="store_true")
    p.add_argument(
        "--tune", action="store_true", help="Measure dense, path and global solves"
    )
    p.add_argument("--backend", choices=["starter", "reference", "portable", "fast"])
    p.add_argument("--output")
    p.add_argument("--seed", type=int, default=7541)
    p.add_argument("--samples", type=int)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repetitions", type=int, default=3)
    a = p.parse_args()
    if a.samples is None:
        a.samples = 60 if a.full else 20
    if min(a.warmup, a.samples, a.repetitions) < 1:
        p.error("counts must be positive")
    return a


def prepare(args, name, tune):
    if tune:
        mode = gdn._MODES.index(name)

        def call():
            return gdn._extension().verify(args, mode, False)[0]
    else:
        mode = gdn._select(args[0].device, len(args[1]), name, args[0].size(1))

        def call():
            return gdn.gdn_tree_verify(*args, backend=name)

    graph, y, meta = profile_call(call, args[0].device, mode, len(args[1]))
    meta.update(variant=gdn._MODES[mode], samples_us=[], rho=-1, failures=0, max_abs=0)
    return call, graph, y, meta


def measure(a, case, device, cache):
    args = inputs(case, a.seed, device)
    names = (
        ["dense", "path", "global"] if a.tune else [a.backend or gdn.backend(device)]
    )
    if a.compare and "starter" not in names:
        names.append("starter")
    plans = {name: prepare(args, name, a.tune) for name in names}
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    seed = a.seed + performance_cases().index(case) * 1000000
    rng = random.Random(seed)
    for rep in range(a.repetitions):
        for *_, meta in plans.values():
            meta["samples_us"].append([])
        for i in range(-a.warmup, a.samples):
            fresh = inputs(case, seed + rep * (a.samples + a.warmup) + i, device)
            for dst, src in zip(args, fresh):
                dst.copy_(src)
            ref = oracle(args)
            rng.shuffle(names)
            for name in names:
                call, graph, out, meta = plans[name]
                if a.mode == "graph":
                    out.fill_(float("nan"))
                cache.add_(1)
                torch.cuda._sleep(2000000)
                start.record()
                if a.mode == "graph":
                    graph.replay()
                else:
                    out = call()
                end.record()
                end.synchronize()
                try:
                    report = check(out, ref)
                except NumericalError as exc:
                    failure = dict(
                        exc.report,
                        case=case.name,
                        backend=name,
                        repetition=rep,
                        sample=i,
                    )
                    if a.output:
                        for field in ("max_abs", "rho"):
                            if not math.isfinite(failure[field]):
                                failure[field] = None
                        Path(a.output).write_text(
                            json.dumps({"validation_error": failure}, indent=2) + "\n"
                        )
                    raise NumericalError(failure) from exc
                if i < 0:
                    continue
                meta["failures"] += report["failures"]
                meta["samples_us"][-1].append(start.elapsed_time(end) * 1000)
                if report["rho"] > meta["rho"]:
                    meta.update(
                        rho=report["rho"], worst=report["worst"], worst_sample=[rep, i]
                    )
                meta["max_abs"] = max(meta["max_abs"], report["max_abs"])
    results = {}
    for name, (*_, meta) in plans.items():
        samples = meta["samples_us"]
        medians = list(map(statistics.median, samples))
        meta.update(
            median_us=statistics.median(medians),
            medians_us=medians,
            mad_us=[
                statistics.median(abs(t - m) for t in batch)
                for m, batch in zip(medians, samples)
            ],
            effective_samples=sum(map(len, samples)),
        )
        results[name] = meta
    if a.compare:
        for meta in results.values():
            meta["speedup"] = results["starter"]["median_us"] / meta["median_us"]
    print(
        case.name, {k: round(v["median_us"], 2) for k, v in results.items()}, flush=True
    )
    return results


def main():
    a = arguments()
    build.build()
    device = gdn.best_device()
    torch.cuda.set_device(device)
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout.splitlines()
    info = {
        "options": vars(a),
        "gpu": torch.cuda.get_device_name(),
        "sm": torch.cuda.get_device_capability(),
        "driver": driver[:1],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "compiler": build.compiler_metadata(),
        "archs": gdn._extension().archs,
    }
    cache = torch.zeros(64 * 1024**2, dtype=torch.uint8, device=device)
    grid = quick_cases() if a.quick else performance_cases()
    rows = {c.name: measure(a, c, device, cache) for c in grid}
    info["cases"] = rows
    if a.compare:
        info["speedups"] = {
            k: math.exp(
                statistics.mean(math.log(r[k]["speedup"]) for r in rows.values())
            )
            for k in next(iter(rows.values()))
        }
        print("Geometric mean", info["speedups"])
    if a.output:
        Path(a.output).write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
