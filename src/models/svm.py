from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def get_model():
    return Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("model", SVC(kernel="rbf", probability=True, random_state=42))
    ])
