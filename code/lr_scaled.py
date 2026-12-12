"""Ordinary least squares on standardised inputs, with coefficients reported in the data's own units.

scikit-learn >= 1.9 silently drops a column whose variance is below ~1e-6 of the largest one
(here: generation shares beside population or GDP). Standardising first keeps every column,
and the fitted values equal those of ordinary least squares on the raw inputs.
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


class ScaledLR:
    def fit(self, X, y):
        X = np.asarray(X, float)
        self.sc = StandardScaler().fit(X)
        self.lr = LinearRegression().fit(self.sc.transform(X), y)
        self.coef_ = self.lr.coef_ / self.sc.scale_
        self.intercept_ = float(self.lr.intercept_ - np.sum(self.coef_ * self.sc.mean_))
        return self

    def predict(self, X):
        return self.lr.predict(self.sc.transform(np.asarray(X, float)))

def _score(self, X, y):
    from sklearn.metrics import r2_score
    return float(r2_score(y, self.predict(X)))
ScaledLR.score = _score
