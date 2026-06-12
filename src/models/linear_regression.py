from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression


class LinearRegressionClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return (preds >= 0.5).astype(int)

    def predict_scores(self, X):
        return self.model.predict(X)
