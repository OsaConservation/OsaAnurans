"""Headless plots of saved development metrics."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

AP = "#206394"
F1 = "#087865"


def _axis(ax, labels):
    ax.set_xlim(0, 1)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dfe6eb")
    ax.spines[["top", "right", "left"]].set_visible(False)


def _save(fig, directory, name):
    path = directory / name
    title = json.loads((directory / "metrics.json").read_text(encoding="utf-8")).get(
        "title", f"{directory.name}   ·   Development folds"
    )
    fig.supxlabel(
        f"{title}   ·   Mean ± 1 SD across three seeds",
        fontsize=10,
    )
    FigureCanvasAgg(fig).print_figure(path, dpi=150, bbox_inches="tight")
    fig.clear()
    print(path)


def _label(row):
    if not row.get("eligible", True):
        return row["trial"] + " (unranked)"
    if row.get("intermittent_mixers"):
        return row["trial"] + " (intermittent)"
    return row["trial"]


def plot_comparison(directory):
    data = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows = data["ranking"]
    fig = Figure(figsize=(10, 2 + len(rows) * 0.84), layout="constrained")
    ax = fig.subplots()
    _axis(ax, [_label(row) for row in rows])
    ax.set_title("Species classification across probes", loc="left", pad=18, weight="bold")
    for key, color, label, shift in [
        ("macro_average_precision", AP, "Macro AP", -0.2),
        ("macro_f1", F1, "Macro F1", 0.2),
    ]:
        for i, row in enumerate(rows):
            value = row[key]
            y = i + shift
            ax.barh(
                y,
                value or 0,
                height=0.32,
                color=color,
                xerr=row[key + "_std"] or 0,
                capsize=3,
                label=label if i == 0 else None,
            )
            ax.text(1.015, y, "N/A" if value is None else f"{value:.3f}", va="center")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    _save(fig, directory, "overall-metrics.png")

    species = data["species"]
    columns = min(3, len(rows))
    count = (len(rows) + columns - 1) // columns
    fig = Figure(
        figsize=(5 * columns, count * (1.3 + 0.29 * len(species)) + 1), layout="constrained"
    )
    fig.suptitle("F1 by species", weight="bold")
    for i, row in enumerate(rows):
        ax = fig.add_subplot(count, columns, i + 1)
        _axis(ax, species)
        ax.set_ylim(len(species) - 0.5, -0.5)
        ax.set_title(_label(row), loc="left", weight="bold", fontsize=10)
        for y, code in enumerate(species):
            item = data["per_class"][row["trial"]][code]
            if item["f1"] is None:
                ax.text(0.02, y, "N/A", color="#637281", va="center")
                continue
            ax.errorbar(
                item["f1"], y, xerr=item["f1_std"], fmt="o", color=F1, capsize=3, clip_on=False
            )
    _save(fig, directory, "per-class-f1.png")
