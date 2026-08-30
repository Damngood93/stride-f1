"""
deg_model.py

MonotonicDegModel: wraps sklearn's IsotonicRegression to guarantee
degradation (seconds/lap) never decreases as tyre_age increases,
which is physically required (tyres don't un-wear).
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression


class MonotonicDegModel:
    def __init__(self, increasing=True):
        self.model = IsotonicRegression(increasing=increasing, out_of_bounds="clip")
        self._fitted = False

    def fit(self, tyre_ages, degradation_values):
        tyre_ages = np.asarray(tyre_ages).ravel()
        degradation_values = np.asarray(degradation_values).ravel()
        self.model.fit(tyre_ages, degradation_values)
        self._fitted = True
        return self

    def predict(self, X):
        X = np.asarray(X).ravel()
        return self.model.predict(X)

    def predict_single(self, tyre_age):
        return float(self.model.predict([tyre_age])[0])
