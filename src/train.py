from src.data_preprocessing import load_data, preprocess_data

from src.models.logistic_regression import get_model as log_reg
from src.models.knn import get_model as knn
from src.models.linear_regression import LinearRegressionClassifier
from src.models.decision_tree import get_model as dt
from src.models.random_forest import get_model as rf
from src.models.svm import get_model as svm


def train_all_models(data_path: str, target_col: str):

    df = load_data(data_path)
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df, target_col)

    models = {
        "logistic_regression": log_reg(),
        "knn": knn(),
        "linear_regression": LinearRegressionClassifier(),
        "decision_tree": dt(),
        "random_forest": rf(),
        "svm": svm()
    }

    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models, X_test, y_test, X_train, y_train
