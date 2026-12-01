"""Build the PR03 figures and summary table from the Google Benchmark JSON."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys

from PIL import Image, ImageDraw, ImageFont

SIZES = (16, 32, 64, 128, 256, 512, 1024)
BLUE = "#234e79"
ORANGE = "#a54119"
GRAY = "#666666"


def benchmark_rows(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    times = {}
    for entry in data["benchmarks"]:
        if entry.get("aggregate_name") != "median":
            continue
        match = re.match(r"BM_Matmul/(naive|shmem)/(\d+)(?:/|$)", entry["name"])
        if match is None:
            continue
        algorithm, n = match.groups()
        if entry["time_unit"] != "ms":
            raise ValueError(f"Expected milliseconds: {entry['name']}")
        times[algorithm, int(n)] = entry["real_time"]

    rows = []
    for n in SIZES:
        naive = times["naive", n]
        shmem = times["shmem", n]
        gflop_per_ms = 2 * n**3 / 1e6
        rows.append((n, naive, shmem, naive / shmem,
                     gflop_per_ms / naive, gflop_per_ms / shmem))
    return rows


def figure(path, series, y_ticks, y_label, project_y, tick_format):
    width, height = 1400, 620
    left, right, top, bottom = 150, 1352, 82, 508
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    typeface = "arial.ttf" if sys.platform == "win32" else "DejaVuSans.ttf"
    regular = ImageFont.truetype(typeface, 28)
    label = ImageFont.truetype(typeface, 31)

    def xy(n, value):
        x = left + (math.log2(n) - math.log2(SIZES[0])) / 6 * (right - left)
        y = bottom - project_y(value) * (bottom - top)
        return x, y

    draw.text((left, 24), y_label, font=label, fill="black")
    for value in y_ticks:
        _, y = xy(16, value)
        draw.line((left, y, right, y), fill="#e1e4e6", width=2)
        draw.text((left - 15, y), tick_format(value), anchor="rm",
                  font=regular, fill="black")
    for n in SIZES:
        x, _ = xy(n, y_ticks[0])
        draw.line((x, top, x, bottom), fill="#e1e4e6", width=2)
        draw.text((x, bottom + 12), str(n), anchor="mt", font=regular, fill="black")

    draw.line((left, top, left, bottom, right, bottom), fill="black", width=3)
    draw.text(((left + right) / 2, 584), "Размер матрицы N (лог. шкала)",
              anchor="mm", font=label, fill="black")

    legend_x = left + 24
    for name, color, values, show_points in series:
        points = [xy(n, v) for n, v in zip(SIZES, values)]
        draw.line(points, fill=color, width=5, joint="curve")
        if show_points:
            for x, y in points:
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
        draw.line((legend_x, top + 23, legend_x + 39, top + 23), fill=color, width=5)
        draw.text((legend_x + 50, top + 23), name, anchor="lm", font=regular, fill="black")
        legend_x += 78 + draw.textlength(name, font=regular)

    image.save(path)


def render(rows, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("n", "naive_ms", "shmem_ms", "speedup", "naive_gflops", "shmem_gflops"))
        writer.writerows(rows)

    naive = [row[1] for row in rows]
    shmem = [row[2] for row in rows]
    speedup = [row[3] for row in rows]
    min_exponent = math.floor(math.log10(min(naive + shmem)))
    max_exponent = math.ceil(math.log10(1.6 * max(naive + shmem)))
    figure(destination / "complexity.png",
           [("Наивный", BLUE, naive, True), ("Блочный", ORANGE, shmem, True)],
           [10**p for p in range(min_exponent, max_exponent + 1)],
           "Время, мс (лог. шкала)",
           lambda value: (math.log10(value) - min_exponent) / (max_exponent - min_exponent),
           lambda value: f"{value:g}".replace(".", ","))

    step = 0.25 if max(speedup) <= 2 else 0.5
    k = math.ceil(max(1, max(speedup)) / step) + 1
    limit = k * step
    figure(destination / "speedup.png",
           [("Ускорение", BLUE, speedup, True), ("Равное время", GRAY, [1] * 7, False)],
           [i * step for i in range(k + 1)], "Ускорение, раз",
           lambda value: value / limit, lambda value: f"{value:g}".replace(".", ","))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_json", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(benchmark_rows(args.benchmark_json), args.destination)
