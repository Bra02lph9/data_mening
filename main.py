from src.train import train_all_models
from src.evaluate import evaluate_models


def main():

    data_path = "data/processed//blood_cells_filtred.csv"
    target_col = "anomaly_label"

    models, X_test, y_test, X_train, y_train = train_all_models(data_path,
                                                                target_col)

    results = evaluate_models(models, X_test, y_test, X_train, y_train)

    print("\nFINAL RESULTS:\n")
    print(results)


if __name__ == "__main__":
    main()
