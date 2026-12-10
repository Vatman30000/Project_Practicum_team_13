from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats.contingency import association
from sklearn.metrics import mean_squared_error


def permutation_importance(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    groups: list[tuple[str, ...]],
    *,
    repeats: int,
    random_state: int,
) -> tuple[float, dict[tuple[str, ...], dict]]:
    """Оценивает ΔRMSE после перестановки входов уже обученного pipeline."""
    if repeats < 2:
        raise ValueError("Для оценки разброса нужны как минимум два повтора")

    baseline = float(np.sqrt(mean_squared_error(y, pipeline.predict(X))))
    rng = np.random.default_rng(random_state)
    orders = [rng.permutation(len(X)) for _ in range(repeats)]
    results = {}
    for columns in dict.fromkeys(groups):
        permuted = X.copy()
        deltas = []
        for order in orders:
            for column in columns:
                # Позиционная замена сохраняет dtype и индекс validation.
                permuted[column] = X[column].array.take(order)
            rmse = np.sqrt(mean_squared_error(y, pipeline.predict(permuted)))
            deltas.append(float(rmse - baseline))
        results[columns] = {
            "mean": float(np.mean(deltas)),
            "std": float(np.std(deltas, ddof=1)),
            "deltas": deltas,
        }
    return baseline, results


def _rank_eta(ranks: pd.Series, labels: pd.Series) -> float:
    """Корреляционное отношение между рангами числа и категориями."""
    means = ranks.groupby(labels, observed=True).transform("mean")
    between = ((means - ranks.mean()) ** 2).sum()
    total = ((ranks - ranks.mean()) ** 2).sum()
    return float(np.sqrt(between / total))


def _cramers_v(left: pd.Series, right: pd.Series) -> float:
    counts = pd.crosstab(left, right)
    return float(association(counts, method="cramer"))


def association_matrix(X_train: pd.DataFrame, categorical: list[str]) -> pd.DataFrame:
    """|ρ Спирмена|, η на рангах или V Крамера в зависимости от типов."""
    numeric = X_train.drop(columns=categorical)
    ranks = numeric.rank()
    spearman = ranks.corr().abs()
    matrix = pd.DataFrame(np.eye(len(X_train.columns)), index=X_train.columns, columns=X_train.columns)
    varying = X_train.nunique().gt(1)
    for left, right in combinations(X_train.columns, 2):
        if not (varying[left] and varying[right]):
            value = 0.0
        elif left in categorical and right in categorical:
            value = _cramers_v(X_train[left], X_train[right])
        elif left in ranks and right in ranks:
            value = spearman.at[left, right]
        else:
            number, category = (left, right) if left in ranks else (right, left)
            value = _rank_eta(ranks[number], X_train[category])
        matrix.at[left, right] = matrix.at[right, left] = np.clip(value, 0, 1)
    return matrix


def correlation_groups(
    X_train: pd.DataFrame, categorical: list[str], *, min_association: float
) -> tuple[pd.DataFrame, np.ndarray, list[tuple[str, ...]]]:
    """Complete linkage по 1 − связь. Константы остаются отдельными входами."""
    if not 0 < min_association <= 1:
        raise ValueError("min_association должен лежать в (0, 1]")
    matrix = association_matrix(X_train, categorical)
    if len(matrix) < 2:
        return matrix, np.empty((0, 4)), [(column,) for column in matrix.columns]

    tree = linkage(squareform(1 - matrix.to_numpy()), method="complete")
    labels = fcluster(tree, t=1 - min_association, criterion="distance")
    groups = {}
    for label, column in zip(labels, matrix.columns):
        groups.setdefault(label, []).append(column)
    return matrix, tree, [tuple(columns) for columns in groups.values()]
