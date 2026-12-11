from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve

from .reporting import read_summary, read_table

REGIME_STYLE = {
    "quiet": ("Quiet", "#265879", "o"),
    "thermal": ("Thermal drift", "#a66a1b", "s"),
    "intercept_resend": ("Intercept-resend", "#a22f32", "^"),
    "pns": ("PNS", "#2e795f", "D"),
    "blinding": ("Blinding", "#76518c", "v"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "mathtext.fontset": "dejavusans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.labelcolor": "#243342",
    "axes.edgecolor": "#536475",
    "text.color": "#243342",
    "xtick.color": "#44576a",
    "ytick.color": "#44576a",
    "grid.color": "#e3e8ed",
    "grid.linewidth": 0.55,
    "legend.frameon": False,
}


def _number(row: dict[str, str], field: str) -> float:
    value = row.get(field)
    return float(value) if value else np.nan


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path, backend="agg", dpi=300, bbox_inches="tight", pad_inches=0.08,
                   facecolor="white", metadata={"Software": "SPECTER-QKD"})


def _reference(axis: Axes, value: float, label: str) -> None:
    axis.axhline(value, color="#728497", linestyle=(0, (4, 3)), linewidth=0.85, zorder=1)
    axis.annotate(label, xy=(1.0, value), xycoords=axis.get_yaxis_transform(),
                  xytext=(6, 0), textcoords="offset points", va="center",
                  fontsize=8.5, color="#4c5f72", annotation_clip=False)


def _plot_time_series(rows: list[dict[str, str]], summary: dict, path: Path) -> None:
    fig = Figure(figsize=(8.8, 5.35), layout="constrained")
    qber, bell = fig.subplots(2, 1, sharex=True)
    for regime, (label, color, marker) in REGIME_STYLE.items():
        points = [row for row in rows if row["regime"] == regime]
        time = [_number(row, "time_ms") for row in points]
        qber.plot(time, [_number(row, "bb84_qber") for row in points], label=label,
                  color=color, marker=marker, markersize=3, linewidth=1.3)
        bell.plot(time, [_number(row, "e91_s") for row in points],
                  color=color, marker=marker, markersize=3, linewidth=1.3)

    threshold = summary["classifier"]["static"]["threshold"]
    _reference(qber, threshold, f"{threshold:.0%} QBER alarm")
    qber.set(ylabel="BB84 QBER", ylim=(0, None))
    qber.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    _reference(bell, 2, "Local bound")
    _reference(bell, 2 * np.sqrt(2), "Tsirelson bound")
    bell.set(ylabel="E91 CHSH $|S|$", xlabel="Simulated gate time (ms)")
    for axis in (qber, bell):
        axis.set_axisbelow(True)
        axis.grid(axis="y")
        axis.margins(x=0.04)
    fig.legend(*qber.get_legend_handles_labels(), loc="outside upper center", ncols=5, fontsize=9)
    _save(fig, path)


def _confusion_panel(axis: Axes, matrix: list[list[int]], title: str) -> None:
    counts = np.asarray(matrix)
    fractions = counts / counts.sum(axis=1, keepdims=True)
    axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    for row, column in np.ndindex(counts.shape):
        color = "white" if fractions[row, column] >= 0.70 else "#0c131a"
        axis.text(column, row - 0.11, f"{counts[row, column]:,}", ha="center", va="center",
                  fontsize=13, fontweight="semibold", color=color)
        axis.text(column, row + 0.12, f"{fractions[row, column]:.1%}", ha="center", va="center",
                  fontsize=9, color=color)
    axis.set(xticks=[0, 1], xticklabels=["Benign", "Eve"], yticks=[0, 1], yticklabels=["Benign", "Eve"],
             xlabel="Prediction", ylabel="Observed", title=title)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)


def _plot_classifier(rows: list[dict[str, str]], summary: dict, path: Path) -> None:
    fig = Figure(figsize=(10.4, 3.75), layout="constrained")
    roc, static_panel, ml_panel = fig.subplots(1, 3, width_ratios=[1.25, 1, 1])
    active = np.array([int(row["active"]) for row in rows])
    roc.plot([0, 1], [0, 1], color="#9aa8b4", linewidth=0.9, linestyle="--", zorder=0)
    for key, field, label, color, marker in (
        ("static", "static_score", "Static QBER", "#a66a1b", "s"),
        ("fingerprinter", "ml_score", "Gradient boosting", "#265879", "o"),
    ):
        metrics = summary[key]
        fpr, tpr, _ = roc_curve(active, [_number(row, field) for row in rows])
        roc.plot(fpr, tpr, label=f"{label} ({metrics['roc_auc']:.3f})", color=color, linewidth=1.65)
        roc.scatter(metrics["false_positive_rate"], metrics["true_positive_rate"], marker=marker,
                    s=30, color=color, edgecolor="white", linewidth=0.7, zorder=3, clip_on=False)
    roc.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", title="ROC")
    roc.set_box_aspect(1)
    roc.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    roc.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    roc.set_axisbelow(True)
    roc.grid(axis="y")
    roc.legend(loc="lower right", fontsize=8, title="ROC AUC", title_fontsize=8, frameon=True,
               facecolor="white", edgecolor="none", framealpha=1)

    static = summary["static"]
    ml = summary["fingerprinter"]
    _confusion_panel(static_panel, static["confusion"], f"Static QBER\nQBER ≥ {static['threshold']:.0%}")
    _confusion_panel(ml_panel, ml["confusion"], f"Gradient boosting\nEve score ≥ {ml['threshold']:.2f}")
    ml_panel.set_ylabel("")
    _save(fig, path)


def _plot_rates(rows: list[dict[str, str]], path: Path) -> None:
    fig = Figure(figsize=(8.8, 5.2), layout="constrained")
    rate, zero = fig.subplots(2, 1, sharex=True, height_ratios=[3.25, 1.15])
    distances = sorted({int(row["distance_km"]) for row in rows})
    positive = []
    for index, (regime, (label, color, marker)) in enumerate(REGIME_STYLE.items()):
        selected = [row for row in rows if row["regime"] == regime]
        km = np.array([_number(row, "distance_km") for row in selected])
        values = np.array([_number(row, "rate_per_gate") for row in selected])
        positive.extend(values[values > 0])
        rate.plot(km, np.where(values > 0, values, np.nan), label=label, color=color,
                  marker=marker, markersize=4, linewidth=1.5)
        is_zero = values == 0
        zero.scatter(km[is_zero], np.full(is_zero.sum(), index), marker=marker, s=22, color=color)

    rate.set(yscale="log", ylabel="Asymptotic BB84 rate\n(secret bits per gate)")
    if positive:
        rate.set_ylim(min(positive) / 1.6, max(positive) * 1.6)
    else:
        rate.set_ylim(1e-6, 1)
    rate.grid(axis="y", which="major")
    rate.tick_params(axis="y", which="minor", length=2)
    rate.set_axisbelow(True)
    fig.legend(*rate.get_legend_handles_labels(), loc="outside upper center", ncols=5, fontsize=9)

    zero.set(yticks=range(len(REGIME_STYLE)), yticklabels=[style[0] for style in REGIME_STYLE.values()],
             ylim=(len(REGIME_STYLE) - 0.5, -0.5), xticks=distances, xlabel="Fiber distance (km)")
    zero.set_title("Zero-rate estimates", loc="left", fontsize=10)
    zero.tick_params(axis="y", labelsize=8, length=0)
    zero.spines["left"].set_visible(False)
    zero.grid(axis="x")
    zero.set_axisbelow(True)
    rate.set_xlim(distances[0] - 4, distances[-1] + 4)
    _save(fig, path)


def render_figures(results: Path, output: Path) -> None:
    summary = read_summary(results)
    output.mkdir(parents=True, exist_ok=True)
    with rc_context(STYLE):
        _plot_time_series(read_table(results / "time_series.csv"), summary, output / "qber_chsh.png")
        _plot_classifier(read_table(results / "classifier_scores.csv"), summary["classifier"],
                         output / "classifier_comparison.png")
        _plot_rates(read_table(results / "key_rates.csv"), output / "secret_key_rate.png")
