"""Build the two report charts from a Google Benchmark JSON run."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

import plotly.graph_objects as go
import plotly.io as pio

SIZES = (16, 32, 64, 128, 256, 512, 1024)
TO_MS = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}


def chart(y_title):
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white", width=850, height=355,
        margin=dict(l=95, r=23, t=33, b=64),
        font=dict(family="Arial", size=18, color="#263344"),
        legend=dict(orientation="h", x=0, y=1.025, yanchor="bottom"),
    )
    fig.update_xaxes(title="Размер N", type="log", tickmode="array", tickvals=SIZES,
                     showgrid=True, gridcolor="#e5e9ef", zeroline=False)
    fig.update_yaxes(title=y_title, type="log", gridcolor="#e5e9ef", zeroline=False)
    return fig


def add_series(fig, name, values, color, dash="solid", symbol="circle"):
    fig.add_trace(go.Scatter(
        x=SIZES, y=values, mode="lines+markers", name=name,
        line=dict(color=color, width=3, dash=dash), marker=dict(size=8, symbol=symbol),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = json.loads(args.bench.read_text(encoding="utf-8"))["benchmarks"]
    measurements = {}
    for run in runs:
        if run.get("error_occurred"):
            raise ValueError(f"{run['name']}: {run.get('error_message')}")
        if run["run_type"] != "iteration":
            continue
        method, size, *_ = run["run_name"].split("/")
        milliseconds = run["real_time"] * TO_MS[run["time_unit"]]
        if not math.isfinite(milliseconds) or milliseconds <= 0:
            raise ValueError(f"{run['name']}: invalid duration")
        measurements.setdefault((method, int(size)), []).append(milliseconds)
    gpu = [median(measurements["matmul_cuda", n]) for n in SIZES]
    cpu = [median(measurements["matmul_eigen", n]) for n in SIZES]

    complexity = chart("Время, мс")
    complexity.update_yaxes(
        tickmode="array", tickvals=[0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
        ticktext=["0,0001", "0,001", "0,01", "0,1", "1", "10", "100"],
    )
    add_series(complexity, "CUDA (GPU)", gpu, "#0b6580")
    add_series(complexity, "Eigen (CPU)", cpu, "#a33c23", symbol="square")
    add_series(complexity, "Ориентир N³",
               [cpu[-1] * (n / SIZES[-1]) ** 3 for n in SIZES],
               "#626b75", "dot", "x")

    speedup = chart("Ускорение, раз")
    speedup.update_yaxes(
        tickmode="array", tickvals=[0.1, 0.2, 0.5, 1, 2, 5, 10],
        ticktext=["0,1", "0,2", "0,5", "1", "2", "5", "10"],
    )
    add_series(speedup, "Eigen / CUDA", [c / g for c, g in zip(cpu, gpu)], "#0b6580")
    speedup.add_hline(y=1, line_color="#626b75", line_dash="dot")
    speedup.update_layout(showlegend=False)

    static_js = os.environ.get("HSYS_PLOTLY_JS")
    if static_js:
        pio.kaleido.scope.plotlyjs = static_js
        pio.kaleido.scope.mathjax = None
    args.output.mkdir(parents=True, exist_ok=True)
    for name, figure in (("complexity", complexity), ("speedup", speedup)):
        figure.write_image(args.output / f"{name}.png", scale=2)


if __name__ == "__main__":
    main()
