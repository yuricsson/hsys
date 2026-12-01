"""Reading of benchmark results and the theoretical performance model."""

import json
import statistics
from dataclasses import dataclass

BYTES_PER_ELEMENT = 12  # two floats are read and one is written
SECONDS = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0}
SMALL_SIZE = 512  # up to this size the GPU time is dominated by the launch


@dataclass
class Results:
    sizes: list
    gpu: list  # seconds, median over repetitions
    cpu: list  # seconds, median over repetitions
    context: dict
    repetitions: int
    gpu_range: list  # (fastest, slowest) repetition for every size
    fits: dict  # Google Benchmark O(n) fit: name -> (seconds per n, RMS)

    @property
    def speedup(self):
        return [c / g for c, g in zip(self.cpu, self.gpu)]


def bandwidth(n, seconds):
    """Effective memory bandwidth in GB/s."""
    return BYTES_PER_ELEMENT * n / seconds / 1e9


def load(path):
    with open(path, encoding="utf-8") as file:
        report = json.load(file)

    samples = {"cuda_vecadd": {}, "eigen_vecadd": {}}
    fits = {name: [None, None] for name in samples}
    for entry in report["benchmarks"]:
        if entry.get("error_occurred"):
            raise SystemExit(f"benchmark failed: {entry['name']}: "
                             f"{entry.get('error_message')}")
        # Aggregates (median, BigO, ...) are recomputed or not needed here.
        if entry.get("run_type", "iteration") != "iteration":
            name = entry.get("run_name", entry["name"]).split("/")[0]
            name = name.removesuffix("_BigO").removesuffix("_RMS")
            if name in fits and "real_coefficient" in entry:
                fits[name][0] = (entry["real_coefficient"]
                                 * SECONDS[entry["time_unit"]])
            if name in fits and "rms" in entry:
                fits[name][1] = entry["rms"]
            continue
        parts = entry.get("run_name", entry["name"]).split("/")
        if parts[0] in samples:
            seconds = entry["real_time"] * SECONDS[entry["time_unit"]]
            samples[parts[0]].setdefault(int(parts[1]), []).append(seconds)

    gpu, cpu = samples["cuda_vecadd"], samples["eigen_vecadd"]
    sizes = sorted(set(gpu) & set(cpu))
    if not sizes:
        raise SystemExit(f"no paired CUDA/Eigen measurements in {path}")
    return Results(
        sizes=sizes,
        gpu=[statistics.median(gpu[n]) for n in sizes],
        cpu=[statistics.median(cpu[n]) for n in sizes],
        context=report.get("context", {}),
        repetitions=min(len(gpu[n]) for n in sizes),
        gpu_range=[(min(gpu[n]), max(gpu[n])) for n in sizes],
        fits={name: tuple(fit) for name, fit in fits.items()
              if None not in fit},
    )


def fit_model(results):
    """Fits T(n) = T0 + 12 n / B to the GPU measurements.

    T0 is the median time of the small sizes, B follows from the largest size.
    Returns (T0 in seconds, B in bytes per second).
    """
    small = [t for n, t in zip(results.sizes, results.gpu) if n <= SMALL_SIZE]
    latency = statistics.median(small or results.gpu[:1])
    n, total = results.sizes[-1], results.gpu[-1]
    if total <= latency:
        raise SystemExit("the largest size is not slower than a bare launch; "
                         "the model cannot be fitted")
    return latency, BYTES_PER_ELEMENT * n / (total - latency)


def model_time(n, latency, rate):
    return latency + BYTES_PER_ELEMENT * n / rate
