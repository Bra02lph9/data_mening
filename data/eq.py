import pandas as pd
from imblearn.over_sampling import SMOTE


df = pd.read_csv("processed/blood_cells_filtred.csv")

target = "anomaly_label"

X = df.drop(columns=[target])
y = df[target]

print("\n Original class distribution:")
print(y.value_counts())

smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

print("\n After SMOTE distribution:")
print(pd.Series(y_balanced).value_counts())

df_balanced = pd.DataFrame(X_balanced, columns=X.columns)
df_balanced[target] = y_balanced

df_balanced.to_csv("processed/blood_cells_balanced.csv", index=False)

print("\n Balanced dataset saved as: processed/blood_cells_balanced.csv")
