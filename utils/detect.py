"""Rank unusual Combine profiles using robust Mahalanobis distance within position."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, rankdata
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from .features import DRIVER_LABEL, SEED, SIZE_FEATURES, feature_columns

UNICORN_SHARE = 0.15   # share of the highest rarity ranks flagged within each position
ATHLETIC_CUT = 0.75    # athleticism composite (SD) that separates Freak / Odd build / Red flag
MCD_SUPPORT = 0.85     # share of players the robust covariance is fitted on
CORE_FEATURES = SIZE_FEATURES + ["adj_forty"]
TYPES = ["Freak", "Odd build", "Red flag", "Typical"]
UNICORN_TYPES = TYPES[:3]


def robust_mahalanobis(X: np.ndarray, support: float = MCD_SUPPORT, seed: int = SEED) -> tuple[np.ndarray, MinCovDet]:
    """Squared robust Mahalanobis distance of every row of X, plus the fitted MCD model."""
    mcd = MinCovDet(support_fraction=support, random_state=seed).fit(X)
    return mcd.mahalanobis(X), mcd


def percentile_rank(values) -> np.ndarray:
    """Return fractional ranks, using the average rank for ties."""
    return rankdata(values) / len(values)


def _combine_views(full: np.ndarray, core: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    score = np.maximum(full, core)
    return score, percentile_rank(score)


def biggest_driver(X: np.ndarray, mcd: MinCovDet, names: list[str]) -> np.ndarray:
    """Which feature contributes most to each player's distance: (x-μ)_j · [Σ⁻¹(x-μ)]_j."""
    centred = X - mcd.location_
    contribution = centred * (centred @ mcd.get_precision())
    return np.array(names)[contribution.argmax(axis=1)]


def unicorn_type(unicorn: pd.Series, ath_z: pd.Series, athletic_cut: float = ATHLETIC_CUT) -> pd.Series:
    """Typical for everyone not flagged; Freak, Red flag or Odd build by the athleticism composite."""
    kind = np.select([~unicorn, ath_z >= athletic_cut, ath_z <= -athletic_cut],
                     ["Typical", "Freak", "Red flag"], default="Odd build")
    return pd.Series(kind, index=unicorn.index)


def classify_outliers(
    prospects: pd.DataFrame,
    ranks: pd.Series,
    share: float = UNICORN_SHARE,
    athletic_cut: float = ATHLETIC_CUT,
) -> pd.DataFrame:
    """Apply the same rarity and athleticism rules to any detector's within-position ranks."""
    flagged = ranks.loc[prospects.index].gt(1 - share)
    return prospects.assign(
        unicorn=flagged,
        utype=unicorn_type(flagged, prospects["ath_z"], athletic_cut),
    )


def score_prospects(prospects: pd.DataFrame, unicorn_share: float = UNICORN_SHARE,
                    athletic_cut: float = ATHLETIC_CUT, support: float = MCD_SUPPORT,
                    seed: int = SEED) -> pd.DataFrame:
    """Score every prospect within position and flag the highest-ranked profiles.

    Takes the table from features.adjust_drills() and returns it with these columns added:
      d2_full, d2_core          squared robust Mahalanobis distances
      pct_full, pct_core        percentile ranks within position
      chi2_p_full, chi2_p_core  nominal chi-square reference tail areas
      driver, n_features        largest full-view contributor and number of full-view inputs
      md_score, md_pct          maximum view percentile and its within-position rank
      unicorn, utype            outlier flag and category
    """
    scores = []
    for _, group in prospects.groupby("grp"):
        views = {"full": feature_columns(group), "core": CORE_FEATURES}
        group_scores = pd.DataFrame(index=group.index)
        for view, columns in views.items():
            measurements = group[columns].to_numpy()
            distance, mcd = robust_mahalanobis(measurements, support, seed)
            group_scores[f"d2_{view}"] = distance
            group_scores[f"pct_{view}"] = percentile_rank(distance)
            group_scores[f"chi2_p_{view}"] = chi2.sf(distance, df=len(columns))
            if view == "full":
                group_scores["driver"] = biggest_driver(measurements, mcd, columns)
                group_scores["n_features"] = len(columns)
        group_scores["md_score"], group_scores["md_pct"] = _combine_views(
            group_scores["pct_full"].to_numpy(), group_scores["pct_core"].to_numpy()
        )
        scores.append(group_scores)

    scored = prospects.join(pd.concat(scores))
    scored["driver"] = scored["driver"].map(DRIVER_LABEL)
    return classify_outliers(scored, scored["md_pct"], unicorn_share, athletic_cut)


def alternate_ranks(prospects: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Rank Isolation Forest and Local Outlier Factor scores on the same two sets of measurements."""
    def isolation_forest(values: np.ndarray) -> np.ndarray:
        model = IsolationForest(n_estimators=500, random_state=seed).fit(values)
        return -model.score_samples(values)

    def local_outlier_factor(values: np.ndarray, neighbors: int) -> np.ndarray:
        count = min(neighbors, len(values) - 1)
        model = LocalOutlierFactor(n_neighbors=count).fit(values)
        return -model.negative_outlier_factor_

    detectors = {
        "Isolation Forest": isolation_forest,
        "Local Outlier Factor (35 neighbors)": lambda values: local_outlier_factor(values, 35),
        "Local Outlier Factor (20 neighbors)": lambda values: local_outlier_factor(values, 20),
    }
    rankings = []
    for _, group in prospects.groupby("grp"):
        full = group[feature_columns(group)].to_numpy()
        core = group[CORE_FEATURES].to_numpy()
        ranked = {}
        for name, score in detectors.items():
            _, ranked[name] = _combine_views(percentile_rank(score(full)), percentile_rank(score(core)))
        rankings.append(pd.DataFrame(ranked, index=group.index))
    return pd.concat(rankings).reindex(prospects.index)
