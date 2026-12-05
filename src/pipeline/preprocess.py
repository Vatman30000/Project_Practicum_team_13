from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import CATEGORY_LEVELS
from .data import _validate_values

_OHE_FAMILIES = {"linear", "tree", "xgb", "lgb"}

_SCALED_FAMILIES = {"linear"}


class _InputColumns(TransformerMixin, BaseEstimator):
    def __init__(self, num_cols, cat_cols):
        self.num_cols = num_cols
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        _validate_values(X, self.num_cols, self.cat_cols)
        self.feature_names_in_ = X.columns.to_numpy()
        # Сохраняем порядок обучения, в том числе у CatBoost с отобранными входами.
        self.columns_ = X.columns[X.columns.isin(self.num_cols + self.cat_cols)].to_numpy()
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        _validate_values(X, self.num_cols, self.cat_cols)
        return X.loc[:, self.columns_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        return self.columns_.copy()


def build_preprocessor(
    family: str,
    num_cols: list[str],
    cat_cols: list[str],
) -> object:
    """Возвращает трансформер признаков для заданного семейства модели."""
    if family not in _OHE_FAMILIES and family != "catboost":
        raise ValueError(f"Неизвестное семейство предобработки: {family!r}")

    selection = _InputColumns(list(num_cols), list(cat_cols))
    if family == "catboost":
        if not num_cols and not cat_cols:
            return FunctionTransformer(feature_names_out="one-to-one")
        return selection

    categories = [CATEGORY_LEVELS[col] for col in cat_cols]

    num_transform: object
    if family in _SCALED_FAMILIES:
        num_transform = StandardScaler()
    else:
        num_transform = "passthrough"

    cat_kwargs = dict(categories=categories, sparse_output=False)
    if family == "linear":
        cat_kwargs["drop"] = "first"

    transform = ColumnTransformer(
        transformers=[
            ("num", num_transform, num_cols),
            ("cat", OneHotEncoder(**cat_kwargs), cat_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("validate", selection), ("transform", transform)])


__all__ = ["build_preprocessor"]
