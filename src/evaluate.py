import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.utils.plot_confusion_matrix import plot_confusion_matrix
from src.utils.advanced_evaluation import (
    plot_roc_curve,
    plot_precision_recall_curve,
    cross_validation
)


def evaluate_models(models, X_test, y_test, X_train, y_train):

    results = []

    for name, model in models.items():

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        plot_confusion_matrix(model, X_test, y_test, name)

        roc_auc, _ = plot_roc_curve(model, X_test, y_test, name)

        ap_score, _ = plot_precision_recall_curve(model, X_test, y_test, name)

        cv_results = cross_validation(model, X_train, y_train)

        results.append({
            "model": name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "avg_precision": ap_score,
            "cv_f1_mean": cv_results["cv_mean_f1"],
            "cv_f1_std": cv_results["cv_std_f1"]
        })

    df = pd.DataFrame(results)
    df.to_csv("results/metrics.csv", index=False)

    return df
