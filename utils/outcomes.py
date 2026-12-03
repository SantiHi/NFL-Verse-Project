"""Draft selection and career value for the Combine sample."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from .detect import TYPES
from .prepare import FIRST_DRAFT_CLASS

LAST_DRAFT_CLASS = 2022
REFERENCE_YEAR = 2011
BOOTSTRAP_SEED = 424
BOOTSTRAP_DRAWS = 40_000
DRAFT_STAGES = ("Round 1", "Rounds 2–3", "Rounds 4–7")

TYPICAL = "Typical"


def draft_selection(prospects: pd.DataFrame, group: str | list[str] = "utype") -> pd.DataFrame:
    """Count selections and summarize pick number among drafted prospects."""
    return prospects.groupby(group, observed=True).agg(
        prospects=("drafted", "size"),
        drafted=("drafted", "sum"),
        draft_rate=("drafted", "mean"),
        median_pick=("draft_ovr", "median"),
    )


def eligible_picks(scored: pd.DataFrame, last_year: int = LAST_DRAFT_CLASS) -> pd.DataFrame:
    """Return the drafted Combine prospects in the career-value analysis."""
    eligible = scored["drafted"] & scored["draft_year"].between(FIRST_DRAFT_CLASS, last_year)
    return scored.loc[eligible].copy()


def draft_stage(rounds: pd.Series) -> pd.Series:
    """Group round numbers into the three stages used in the career comparison."""
    return pd.cut(rounds, [0, 1, 3, 7], labels=DRAFT_STAGES)


def _benchmark_features(picks: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "log_pick": np.log(picks["draft_ovr"]),
            "year": (picks["draft_year"] - REFERENCE_YEAR) / 10,
            "grp": picks["grp"],
        },
        index=picks.index,
    )


def _benchmark_model(flexible: bool) -> Pipeline:
    pick_term = SplineTransformer(n_knots=4, include_bias=False) if flexible else "passthrough"
    year_term = (
        SplineTransformer(n_knots=4, include_bias=False, extrapolation="linear")
        if flexible else "passthrough"
    )
    terms = ColumnTransformer(
        [
            ("pick", pick_term, ["log_pick"]),
            ("year", year_term, ["year"]),
            ("position", OneHotEncoder(handle_unknown="error"), ["grp"]),
        ]
    )
    return make_pipeline(terms, Ridge(alpha=1.0))


def _class_benchmarks(
    data: pd.DataFrame,
    actual: pd.Series,
    classes: pd.Series,
    flexible: bool = True,
) -> Iterator[tuple[int, pd.Series, Pipeline]]:
    """Fit one benchmark per held-out class."""
    observed = actual.notna()
    for year in sorted(classes.unique()):
        held_out = classes.eq(year)
        training = observed & ~held_out
        model = _benchmark_model(flexible).fit(data.loc[training], actual.loc[training])
        yield int(year), held_out, model


def grade_picks(
    picks: pd.DataFrame, *, missing_as_zero: bool = False, flexible: bool = True
) -> pd.DataFrame:
    """Predict each class from other classes and keep any missing actual WAV explicit."""
    actual = picks["w_av"].fillna(0) if missing_as_zero else picks["w_av"]
    data = _benchmark_features(picks)
    expected = pd.Series(index=picks.index, dtype=float)
    for _, held_out, model in _class_benchmarks(data, actual, picks["draft_year"], flexible):
        expected.loc[held_out] = model.predict(data.loc[held_out])
    return picks.assign(actual_wav=actual, expected_wav=expected, excess_wav=actual - expected)


def expected_curve(picks: pd.DataFrame) -> pd.DataFrame:
    """Average held-out predictions with the same mix of positions and years at each pick."""
    recorded = picks.loc[picks["w_av"].notna()]
    mix = recorded.groupby(["grp", "draft_year"]).size().rename("weight").reset_index()
    mix["weight"] = mix["weight"] / mix["weight"].sum()
    pick_numbers = pd.DataFrame({"draft_ovr": np.arange(1, 1 + int(recorded["draft_ovr"].max()))})
    data = _benchmark_features(picks)
    predictions = []
    for year, _, model in _class_benchmarks(data, picks["w_av"], picks["draft_year"]):
        grid = pick_numbers.merge(mix.loc[mix["draft_year"].eq(year)], how="cross")
        if grid.empty:
            continue
        grid["weighted_wav"] = grid["weight"] * model.predict(_benchmark_features(grid))
        predictions.append(grid[["draft_ovr", "weighted_wav"]])
    grid = pd.concat(predictions, ignore_index=True)
    return grid.groupby("draft_ovr", as_index=False)["weighted_wav"].sum().rename(
        columns={"weighted_wav": "expected_wav"}
    )


def calibration(graded: pd.DataFrame, by: str) -> pd.DataFrame:
    """Compare actual and held-out expected WAV on the same recorded outcomes."""
    observed = graded.loc[graded["actual_wav"].notna()]
    return observed.groupby(by).agg(
        players=("excess_wav", "size"),
        actual=("actual_wav", "mean"),
        expected=("expected_wav", "mean"),
        error=("excess_wav", "mean"),
    )


def accuracy(graded: pd.DataFrame) -> dict[str, float]:
    """Summarize held-out prediction errors for picks with observed WAV."""
    errors = graded["excess_wav"].dropna()
    return {"MAE": errors.abs().mean(), "RMSE": np.sqrt(errors.pow(2).mean())}


def career_summary(graded: pd.DataFrame, draws: int = BOOTSTRAP_DRAWS) -> pd.DataFrame:
    """Compare career outcomes with typical prospects, resampling whole draft classes."""
    observed = graded.dropna(subset=["excess_wav"]).assign(
        beat_expected=lambda players: players["excess_wav"].gt(0)
    )
    eligible = graded.groupby("utype").size().reindex(TYPES, fill_value=0)
    summary = observed.groupby("utype").agg(
        recorded=("actual_wav", "size"),
        actual=("actual_wav", "mean"),
        expected=("expected_wav", "mean"),
        excess=("excess_wav", "mean"),
        beat_rate=("beat_expected", "mean"),
    ).reindex(TYPES)
    summary.insert(0, "eligible", eligible)
    summary["recorded"] = summary["recorded"].fillna(0).astype(int)
    summary["gap"] = summary["excess"] - summary.loc[TYPICAL, "excess"]
    summary["beat_gap"] = summary["beat_rate"] - summary.loc[TYPICAL, "beat_rate"]
    summary[["lower", "upper", "beat_lower", "beat_upper"]] = np.nan

    if summary.loc[TYPICAL, "recorded"] == 0:
        return summary
    comparable = summary.index[summary["recorded"].gt(0)]

    by_class = observed.groupby(["draft_year", "utype"]).agg(
        count=("excess_wav", "size"),
        excess=("excess_wav", "sum"),
        beats=("beat_expected", "sum"),
    ).unstack(fill_value=0)
    counts = by_class["count"].loc[:, comparable].to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(0, len(counts), size=(draws, len(counts)))
    n = counts[samples].sum(axis=1)
    typical = comparable.get_loc(TYPICAL)
    for metric, columns in [
        ("excess", ["lower", "upper"]),
        ("beats", ["beat_lower", "beat_upper"]),
    ]:
        totals = by_class[metric].loc[:, comparable].to_numpy()[samples].sum(axis=1)
        means = np.divide(totals, n, out=np.full(totals.shape, np.nan), where=n > 0)
        gaps = means - means[:, [typical]]
        valid = np.isfinite(gaps).any(axis=0)
        if valid.any():
            summary.loc[comparable[valid], columns] = np.nanquantile(
                gaps[:, valid], [0.025, 0.975], axis=0
            ).T
    return summary


def career_by_group(graded: pd.DataFrame, group: str) -> pd.DataFrame:
    """Compare outliers with typical prospects within each position or draft stage."""
    tables = {
        label: career_summary(picks)
        for label, picks in graded.groupby(group, observed=True)
    }
    return pd.concat(tables, names=[group, "utype"])
