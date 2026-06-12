from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier


def get_model():
    return Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ])
