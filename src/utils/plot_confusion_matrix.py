import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(model, X_test, y_test, model_name: str, save_path="results/"):

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=["Normal (0)", "Anomaly (1)"],
        yticklabels=["Normal (0)", "Anomaly (1)"]
    )

    plt.title(f"Confusion Matrix (Normalized) - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    os.makedirs(save_path, exist_ok=True)

    file_path = os.path.join(save_path, f"cm_{model_name}.png")
    plt.savefig(file_path, bbox_inches="tight")

    plt.close()

    return file_path
