import pandas as pd


def quick_data_check(df, target_col):
    print("\n Class distribution:")
    print(df[target_col].value_counts(normalize=True))

    print("\n Correlation matrix (numeric features):")
    corr = df.corr(numeric_only=True)
    print(corr)

    print("\n Check high correlation with target (>0.95):")
    if target_col in corr.columns:
        target_corr = corr[target_col].sort_values(ascending=False)
        print(target_corr[target_corr > 0.95])


df = pd.read_csv("processed/blood_cells_filtered.csv")

quick_data_check(df, "anomaly_label")
