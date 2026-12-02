"""Generate PR04 charts and a table using Google Benchmark median times."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work3" / "report"))
from plot_pr03 import BLUE, GRAY, ORANGE, SIZES, figure


def benchmark_times(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    times = {}
    for row in data["benchmarks"]:
        match = re.match(r"bench_product/(Shmem|WMMA)/(\d+)(?:/|$)", row["name"])
        if match is None or row.get("aggregate_name") != "median" or row.get("error_occurred"):
            continue
        if row["time_unit"] != "ms":
            raise ValueError(f"Expected milliseconds in {row['name']}")
        strategy, n = match.groups()
        times[strategy, int(n)] = row["real_time"]
    return times


def sample_times(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return {
        (strategy, int(row["n"])): float(row[column])
        for row in rows
        for strategy, column in (("Shmem", "shmem_ms"), ("WMMA", "wmma_ms"))
    }


def draw_results(times, output, label):
    output.mkdir(parents=True, exist_ok=True)
    shmem = [times["Shmem", n] for n in SIZES]
    has_wmma = all(("WMMA", n) in times for n in SIZES)
    wmma = [times["WMMA", n] for n in SIZES] if has_wmma else []
    speedup = [a / b for a, b in zip(shmem, wmma)]

    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("n", "shmem_ms", "wmma_ms", "speedup"))
        for i, n in enumerate(SIZES):
            writer.writerow((n, shmem[i], wmma[i] if has_wmma else "",
                             speedup[i] if has_wmma else ""))

    min_exp = math.floor(math.log10(min(shmem + wmma) / 1.4))
    max_exp = math.ceil(math.log10(max(shmem + wmma) * 1.6))
    series = [("Shmem", BLUE, shmem, True)]
    if has_wmma:
        series.append(("WMMA", ORANGE, wmma, True))
    figure(output / "time.png", series, [10**p for p in range(min_exp, max_exp + 1)],
           f"{label} • Время, мс (лог. шкала)",
           lambda value: (math.log10(value) - min_exp) / (max_exp - min_exp), format_tick)

    if has_wmma:
        step = 1 if max(speedup) <= 10 else 10 ** math.floor(math.log10(max(speedup) / 5))
        limit = (math.ceil(max(1, max(speedup)) / step) + 1) * step
        figure(output / "speedup.png",
               [("Shmem / WMMA", ORANGE, speedup, True),
                ("Равное время", GRAY, [1] * len(SIZES), False)],
               [i * step for i in range(round(limit / step) + 1)],
               f"{label} • Ускорение, раз", lambda value: value / limit, format_tick)


def format_tick(value):
    return f"{value:g}".replace(".", ",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", type=Path, help="Google Benchmark JSON")
    source.add_argument("--sample", type=Path, help="CSV transcribed from the sample report")
    parser.add_argument("--label", required=True, help="GPU and data source for chart axes")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.benchmark:
        times = benchmark_times(args.benchmark)
    else:
        times = sample_times(args.sample)
    draw_results(times, args.destination, args.label)
