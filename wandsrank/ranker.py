"""Supervised rankers over the engineered features.

kinds
  logreg  multinomial logistic regression (Exact/Partial/Irrelevant), scored by expected gain
  lgbm    LightGBM LGBMRanker, LambdaMART objective, early stopping on validation NDCG@10
  hgb     sklearn HistGradientBoosting regressor on the gain (pointwise). Used automatically
          when LightGBM is not installed; it is NOT a learning-to-rank objective.
"""
from __future__ import annotations

import numpy as np


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:
        return False


def group_sizes(qids) -> np.ndarray:
    """Group sizes for rows sorted so each query is contiguous."""
    qids = np.asarray(qids)
    if qids.size == 0:
        return np.zeros(0, dtype=int)
    change = np.flatnonzero(qids[1:] != qids[:-1]) + 1
    bounds = np.concatenate([[0], change, [qids.size]])
    return np.diff(bounds)


class Ranker:
    def __init__(self, kind: str = "auto", seed: int = 0, params: dict | None = None):
        if kind == "auto":
            kind = "lgbm" if lightgbm_available() else "hgb"
        if kind == "lgbm" and not lightgbm_available():
            kind = "hgb"
        self.kind, self.seed, self.params = kind, seed, params or {}
        self.model = None
        self.feature_names: list[str] = []

    @property
    def label(self) -> str:
        return {"logreg": "LogReg", "lgbm": "LambdaMART", "hgb": "GBDT-pointwise"}[self.kind]

    def fit(self, X, y, groups, Xv=None, yv=None, groups_v=None):
        self.feature_names = list(X.columns)
        Xn, yn = X.to_numpy(float), np.asarray(y, int)
        if self.kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.model = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=self.seed)
            ).fit(np.nan_to_num(Xn), yn)
        elif self.kind == "lgbm":
            import lightgbm as lgb
            p = dict(
                objective="lambdarank", n_estimators=600, learning_rate=0.05, num_leaves=15,
                min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=1.0, random_state=self.seed, verbose=-1,
            )
            p.update(self.params)
            self.model = lgb.LGBMRanker(**p)
            kw = {}
            if Xv is not None and len(Xv):
                kw = dict(
                    eval_set=[(Xv, np.asarray(yv, int))], eval_group=[groups_v], eval_at=[10],
                    callbacks=[lgb.early_stopping(40, verbose=False)],
                )
            self.model.fit(X, yn, group=groups, **kw)
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            p = dict(max_depth=4, learning_rate=0.08, max_iter=300, random_state=self.seed)
            p.update(self.params)
            self.model = HistGradientBoostingRegressor(**p).fit(Xn, yn.astype(float))
        return self

    def score(self, X) -> np.ndarray:
        if self.kind == "logreg":
            proba = self.model.predict_proba(np.nan_to_num(X.to_numpy(float)))
            classes = self.model.classes_.astype(float)
            return proba @ (2.0 ** classes - 1.0)  # expected exponential gain
        if self.kind == "lgbm":
            return self.model.predict(X)
        return self.model.predict(X.to_numpy(float))

    def importance(self):
        """DataFrame of feature importances (LightGBM gain / |LogReg coef| mean), or None."""
        import pandas as pd
        if self.kind == "lgbm":
            imp = self.model.booster_.feature_importance(importance_type="gain")
            return pd.DataFrame({"feature": self.feature_names, "importance": imp}).sort_values(
                "importance", ascending=False
            )
        if self.kind == "logreg":
            coef = np.abs(self.model[-1].coef_).mean(axis=0)
            return pd.DataFrame({"feature": self.feature_names, "importance": coef}).sort_values(
                "importance", ascending=False
            )
        return None
