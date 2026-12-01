"""Builds the real complexity and speedup plots from the benchmark JSON.

Plotly is used when available; matplotlib is the fallback for PNG export.
"""

import argparse
from pathlib import Path

from results import fit_model, load, model_time

COMPLEXITY = "complexity"
SPEEDUP = "speedup"


def figures(results):
    """Description of both plots, independent of the plotting library."""
    latency, rate = fit_model(results)
    theory = [model_time(n, latency, rate) for n in results.sizes]
    return {
        COMPLEXITY: {
            "title": "Real complexity: сложение векторов",
            "y_title": "Время, мкс",
            "y_log": True,
            "series": [
                ("operator+ Vector (CUDA)", [t * 1e6 for t in results.gpu],
                 False),
                ("Eigen::VectorXf (CPU)", [t * 1e6 for t in results.cpu],
                 False),
                ("Модель GPU: T0 + 12n/B", [t * 1e6 for t in theory], True),
            ],
        },
        SPEEDUP: {
            "title": "Speedup: CUDA относительно Eigen",
            "y_title": "Ускорение, раз",
            "y_log": True,
            "series": [
                ("Eigen / CUDA", results.speedup, False),
                ("Граница S = 1", [1.0] * len(results.sizes), True),
            ],
        },
    }


def draw_plotly(spec, sizes, base):
    import plotly.graph_objects as go

    figure = go.Figure()
    for name, values, dashed in spec["series"]:
        figure.add_trace(go.Scatter(
            x=sizes, y=values, name=name, mode="lines+markers",
            line={"dash": "dash" if dashed else "solid"}))
    figure.update_layout(
        title=spec["title"], template="plotly_white", width=1000, height=600,
        font={"size": 18},
        legend={"orientation": "h", "y": -0.2})
    figure.update_xaxes(title="Размер вектора n", type="log",
                        exponentformat="power")
    figure.update_yaxes(title=spec["y_title"],
                        type="log" if spec["y_log"] else "linear",
                        exponentformat="power")
    figure.write_html(f"{base}.html", include_plotlyjs="cdn")
    figure.write_image(f"{base}.png", scale=2)


def draw_matplotlib(spec, sizes, base):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(10, 6))
    for name, values, dashed in spec["series"]:
        axes.plot(sizes, values, "--" if dashed else "-", marker="o",
                  label=name)
    axes.set_xscale("log")
    if spec["y_log"]:
        axes.set_yscale("log")
    axes.set_title(spec["title"])
    axes.set_xlabel("Размер вектора n")
    axes.set_ylabel(spec["y_title"])
    axes.grid(True, which="major", alpha=0.4)
    axes.legend()
    figure.tight_layout()
    figure.savefig(f"{base}.png", dpi=200)
    plt.close(figure)


def make_plots(results, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, spec in figures(results).items():
        base = directory / key
        try:
            draw_plotly(spec, results.sizes, base)
        except Exception as error:  # missing package or image export engine
            print(f"plotly export failed ({error}); using matplotlib")
            draw_matplotlib(spec, results.sizes, base)
        paths[key] = Path(f"{base}.png")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", help="Google Benchmark JSON output")
    parser.add_argument("--out", default="results", help="output directory")
    args = parser.parse_args()
    for path in make_plots(load(args.benchmarks), args.out).values():
        print(path)


if __name__ == "__main__":
    main()
