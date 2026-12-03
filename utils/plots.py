"""Figures for the Combine sample and outlier scores."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from . import summaries
from .detect import UNICORN_SHARE, UNICORN_TYPES
from .prepare import DRILLS, POSITION_GROUPS

TYPE_COLOR = {
    "Freak": "#B35C00",
    "Odd build": "#7156A4",
    "Red flag": "#BA4355",
    "Typical": "#A0ACB8",
}
TYPE_LABEL = {
    "Freak": "Favorable outlier",
    "Odd build": "Unusual build",
    "Red flag": "Unfavorable outlier",
    "Typical": "Typical",
}
TYPE_MARKER = {"Freak": "^", "Odd build": "D", "Red flag": "v", "Typical": "o"}
POSITION_LABEL = {
    "QB": "Quarterbacks",
    "RB": "Running backs",
    "WR": "Wide receivers",
    "TE": "Tight ends",
    "OT": "Offensive tackles",
    "IOL": "Interior offensive linemen",
    "DT": "Defensive tackles",
    "EDGE": "Edge rushers",
    "LB": "Linebackers",
    "CB": "Cornerbacks",
    "S": "Safeties",
}
DRILL_LABELS = dict(zip(DRILLS, ("40", "Bench", "Vertical", "Broad", "3-cone", "Shuttle"), strict=True))
INK = "#22303C"


def use_style() -> None:
    """Apply common settings to the notebook figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )


def sample_overview(prospects: pd.DataFrame, missing: pd.DataFrame) -> Figure:
    """Show weight and 40 time alongside drill missingness by position."""
    fig, (scatter, heatmap) = plt.subplots(
        1, 2, figsize=(12, 4.6), width_ratios=(1, 1.1), layout="constrained"
    )
    palette = plt.get_cmap("tab20")
    colors = palette([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 3])
    for group, color in zip(POSITION_GROUPS, colors, strict=True):
        rows = prospects.loc[prospects["grp"] == group]
        scatter.scatter(rows["wt"], rows["forty"], s=5, color=color, alpha=0.4, label=group)
    scatter.invert_yaxis()
    scatter.set(
        title="Weight and 40-yard dash time by position",
        xlabel="Weight (lb)",
        ylabel="40-yard dash time (s)",
    )
    scatter.legend(ncols=2, fontsize=8, markerscale=2)

    matrix = missing.loc[POSITION_GROUPS, DRILLS].to_numpy()
    image = heatmap.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    heatmap.set_xticks(range(len(DRILLS)), [DRILL_LABELS[drill] for drill in DRILLS])
    heatmap.set_yticks(range(len(POSITION_GROUPS)), POSITION_GROUPS)
    heatmap.grid(False)
    for (row, col), value in np.ndenumerate(matrix):
        heatmap.text(
            col,
            row,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if value > 55 else INK,
        )
    heatmap.set_title("Missing drill results by position")
    fig.colorbar(image, ax=heatmap, shrink=0.9, format="{x:.0f}%")
    return fig


def chi2_qq(scored: pd.DataFrame, groups: tuple[str, ...] = ("WR", "DT", "CB")) -> Figure:
    """Compare full-workout distances with a chi-square reference."""
    fig, axes = plt.subplots(
        1, len(groups), figsize=(3.8 * len(groups), 3.7), squeeze=False, layout="constrained"
    )
    for ax, group in zip(axes[0], groups, strict=True):
        reference = summaries.chi2_qq(scored, group)
        theoretical, observed = reference["theoretical"], reference["observed"]
        ax.scatter(theoretical, observed, s=9, color="#2A6F97", alpha=0.75)
        limit = theoretical.max()
        ax.plot([0, limit], [0, limit], color=INK, linewidth=1, linestyle="--")
        ax.axhline(observed.quantile(1 - UNICORN_SHARE), color=TYPE_COLOR["Freak"], linewidth=1)
        ax.set(
            title=POSITION_LABEL.get(group, group),
            xlabel="Chi-square quantile",
            ylabel="Observed squared distance",
        )
    axes[0, 0].legend(
        handles=[
            Line2D([], [], color=INK, linestyle="--", label="Chi-square reference"),
            Line2D(
                [], [], color=TYPE_COLOR["Freak"],
                label=f"Observed {100 * (1 - UNICORN_SHARE):.0f}th percentile",
            ),
        ],
        fontsize=8,
    )
    return fig


def _scatter_types(ax: Axes, rows: pd.DataFrame) -> None:
    typical = rows.loc[~rows["unicorn"]]
    ax.scatter(typical["wt"], typical["forty"], s=6, color=TYPE_COLOR["Typical"], alpha=0.4)
    for kind in UNICORN_TYPES:
        flagged = rows.loc[rows["utype"] == kind]
        ax.scatter(
            flagged["wt"],
            flagged["forty"],
            s=35,
            color=TYPE_COLOR[kind],
            marker=TYPE_MARKER[kind],
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )


def unicorn_scatter(
    scored: pd.DataFrame, groups: tuple[str, ...] = ("WR", "EDGE", "CB"), n_labels: int = 2
) -> Figure:
    """Show flagged prospects in weight and 40 time for the selected positions."""
    fig, axes = plt.subplots(
        1, len(groups), figsize=(4.1 * len(groups), 4.4),
        sharey=True, squeeze=False, layout="constrained",
    )
    for ax, group in zip(axes[0], groups, strict=True):
        rows = scored.loc[scored["grp"] == group]
        _scatter_types(ax, rows)
        labels = rows.loc[rows["unicorn"]].nlargest(n_labels, "md_pct")
        for row in labels.itertuples():
            x_offset = 5 if row.wt < rows["wt"].median() else -5
            ax.annotate(
                row.player_name,
                (row.wt, row.forty),
                xytext=(x_offset, 6),
                textcoords="offset points",
                ha="left" if x_offset > 0 else "right",
                fontsize=8,
                color=INK,
            )
        ax.set(title=POSITION_LABEL.get(group, group), xlabel="Weight (lb)")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_ylabel("40-yard dash (seconds, faster at top)")
    fig.suptitle("Combine prospects by weight and sprint time", fontweight="bold")
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=TYPE_COLOR[kind],
                marker=TYPE_MARKER[kind],
                linestyle="none",
                label=TYPE_LABEL[kind],
            )
            for kind in (*UNICORN_TYPES, "Typical")
        ],
        loc="outside lower center",
        ncols=4,
    )
    return fig


def draft_selection(selection: pd.DataFrame) -> Figure:
    """Show draft rates and median pick numbers for the four prospect groups."""
    fig, (rate, pick) = plt.subplots(1, 2, figsize=(10.1, 3.4), layout="constrained")
    rows = selection.index
    colors = [TYPE_COLOR[group] for group in rows]
    labels = [
        f"{TYPE_LABEL[group]} (n={count:,})"
        for group, count in selection["prospects"].items()
    ]
    y = np.arange(len(rows))

    rates = selection["draft_rate"].to_numpy() * 100
    rate.barh(y, rates, color=colors, height=0.55)
    for row, value in enumerate(rates):
        rate.text(value + 2, row, f"{value:.1f}%", va="center", color=INK)
    rate.set(
        yticks=y, yticklabels=labels, xlim=(0, 115),
        xlabel="Share of prospects drafted (%)", title="How often were they drafted?",
    )
    rate.grid(axis="y", visible=False)
    rate.invert_yaxis()

    medians = selection["median_pick"].to_numpy()
    pick.scatter(medians, y, color=colors, s=70, zorder=3)
    for row, value in enumerate(medians):
        pick.annotate(f"{value:g}", (value, row), xytext=(7, 0), textcoords="offset points", va="center")
    pick.set(
        yticks=y, yticklabels=[], xlim=(1, max(medians) + 32),
        xlabel="Median overall pick (earlier to the left)",
        title="How early did drafted prospects go?",
    )
    pick.tick_params(axis="y", length=0)
    pick.set_ylim(rate.get_ylim())
    return fig


def value_benchmark(curve: pd.DataFrame, by_round: pd.DataFrame) -> Figure:
    """Show held-out draft predictions by pick and compare them with observed WAV by round."""
    fig, (value, check) = plt.subplots(1, 2, figsize=(10.6, 3.6), layout="constrained")
    value.plot(curve["draft_ovr"], curve["expected_wav"], color="#2A6F97", linewidth=2.2)
    last_pick = int(curve["draft_ovr"].max())
    value.set(
        title="Expected career value by pick", xlabel="Overall draft pick", ylabel="Expected WAV",
        xlim=(1, last_pick), xticks=[1, *range(50, last_pick + 1, 50)],
    )

    rounds = by_round.index.astype(int)
    check.plot(rounds, by_round["actual"], color=INK, marker="o", markersize=4, label="Actual")
    check.plot(
        rounds, by_round["expected"], color="#2A6F97", linestyle="--",
        marker="s", markersize=7, markerfacecolor="none", label="Expected from other classes",
    )
    check.set(title="Actual and expected WAV by round", xlabel="Draft round", ylabel="Mean WAV", xticks=rounds)
    check.legend()
    return fig


def _label_gap_directions(ax: Axes, outlier_label: str) -> None:
    for x, label in [
        (0.25, "← Typical players ahead"),
        (0.75, f"{outlier_label} ahead →"),
    ]:
        ax.text(
            x, 1.02, label, transform=ax.transAxes,
            ha="center", va="bottom", color=INK, fontsize=9,
        )


def career_value_gaps(summary: pd.DataFrame) -> Figure:
    """Plot the mean excess-WAV difference from typical prospects and its interval."""
    groups = list(UNICORN_TYPES)
    rows = summary.loc[groups]
    fig, ax = plt.subplots(figsize=(8.2, 3.1), layout="constrained")
    ax.axvline(0, color="#677480", linewidth=1, linestyle="--")
    for y, group in enumerate(groups):
        row = rows.loc[group]
        color = TYPE_COLOR[group]
        ax.hlines(y, row["lower"], row["upper"], color=color, linewidth=2)
        ax.scatter(row["gap"], y, s=65, color=color, zorder=3)
    ax.set(
        yticks=range(len(groups)),
        yticklabels=[TYPE_LABEL[group] for group in groups],
        ylim=(len(groups) - 0.5, -0.5),
        xlabel="Gap in WAV relative to expectations\nLines show 95% intervals",
    )
    ax.set_title("Career value compared with typical prospects", pad=24)
    _label_gap_directions(ax, "Outliers")
    return fig


def career_value_by_position(summary: pd.DataFrame) -> Figure:
    """Plot favorable outliers' career-value gaps relative to typical players at each position."""
    rows = summary.reindex(POSITION_GROUPS)
    y = np.arange(len(rows))
    color = TYPE_COLOR["Freak"]

    fig, ax = plt.subplots(figsize=(9.4, 4.9), layout="constrained")
    ax.axvline(0, color="#677480", linewidth=1, linestyle="--")
    ax.hlines(y, rows["lower"], rows["upper"], color=color, linewidth=2)
    ax.scatter(rows["gap"], y, s=48, color=color, zorder=3)
    ax.set(
        yticks=y,
        yticklabels=[POSITION_LABEL[position] for position in rows.index],
        ylim=(len(rows) - 0.5, -0.5),
        xlabel="Gap in WAV relative to expectations\nLines show 95% intervals",
    )
    ax.set_title("Favorable outliers vs. typical prospects by position", pad=24)
    _label_gap_directions(ax, "Favorable outliers")

    ax.text(
        1.10, 1.02, "Outliers with WAV", transform=ax.transAxes,
        ha="center", va="bottom", color=INK, fontsize=9,
    )
    counts = rows["recorded"].fillna(0).astype(int)
    for row, count in zip(y, counts, strict=True):
        ax.text(
            1.10, row, str(count), transform=ax.get_yaxis_transform(),
            ha="center", va="center", color=INK,
        )
    return fig
