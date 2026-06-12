import os
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
from sklearn.model_selection import cross_val_score


def get_scores(model, X):

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]

    elif hasattr(model, "decision_function"):
        return model.decision_function(X)

    elif hasattr(model, "predict_scores"):
        return model.predict_scores(X)

    else:
        return model.predict(X)


def plot_roc_curve(model, X_test, y_test, model_name, save_path="results/"):

    y_scores = get_scores(model, X_test)

    fpr, tpr, _ = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()

    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, f"roc_{model_name}.png")

    plt.savefig(file_path, bbox_inches="tight")
    plt.close()

    return roc_auc, file_path


def plot_precision_recall_curve(model, X_test, y_test, model_name, save_path="results/"):

    y_scores = get_scores(model, X_test)

    precision, recall, _ = precision_recall_curve(y_test, y_scores)
    ap_score = average_precision_score(y_test, y_scores)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"AP = {ap_score:.3f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.legend()

    os.makedirs(save_path, exist_ok=True)
    file_path = os.path.join(save_path, f"pr_{model_name}.png")

    plt.savefig(file_path, bbox_inches="tight")
    plt.close()

    return ap_score, file_path


def cross_validation(model, X_train, y_train, cv=5):

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    return {
        "cv_mean_f1": scores.mean(),
        "cv_std_f1": scores.std(),
        "all_scores": scores
    }
