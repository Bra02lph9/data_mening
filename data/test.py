import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


df = pd.read_csv("processed/blood_cells_filtred.csv")


X = df.drop("anomaly_label", axis=1)
y = df["anomaly_label"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LinearRegression())
])

model.fit(X_train, y_train)

scores = model.predict(X_test)

thresholds = np.linspace(0, 1, 100)

f1_list = []
acc_list = []
prec_list = []
rec_list = []

best_threshold = 0.5
best_f1 = 0

for t in thresholds:
    preds = (scores >= t).astype(int)

    f1 = f1_score(y_test, preds)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)

    f1_list.append(f1)
    acc_list.append(acc)
    prec_list.append(prec)
    rec_list.append(rec)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t


print("\n Best threshold:", round(best_threshold, 3))
print(" Best F1-score:", round(best_f1, 4))

pred_05 = (scores >= 0.5).astype(int)
pred_best = (scores >= best_threshold).astype(int)

print("\n=== 0.5 threshold ===")
print("F1:", f1_score(y_test, pred_05))

print("\n=== optimal threshold ===")
print("F1:", f1_score(y_test, pred_best))


plt.figure(figsize=(10,5))
plt.plot(thresholds, f1_list, label="F1-score")
plt.plot(thresholds, acc_list, label="Accuracy")

plt.axvline(best_threshold, color="red", linestyle="--", label="Best threshold")
plt.axvline(0.5, color="green", linestyle="--", label="0.5 threshold")

plt.title("Threshold tuning - Linear Regression Classifier")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.legend()
plt.grid()
plt.show()
