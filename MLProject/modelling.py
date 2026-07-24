"""
Kriteria 3 - Entry point MLflow Project untuk CI re-training.
Melatih RandomForest pada dataset preprocessing dan mencatat ke MLflow (autolog).
"""
import os
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "breast_cancer_preprocessing.csv")


def main(n_estimators: int, max_depth: int):
    # Saat dijalankan via `mlflow run`, MLflow sudah membuat run & set tracking uri.
    # Jalankan langsung (python modelling.py) -> kelola run sendiri.
    under_project = "MLFLOW_RUN_ID" in os.environ
    if not under_project:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("breast_cancer_ci")

    mlflow.sklearn.autolog()

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    def _train():
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=(max_depth if max_depth > 0 else None),
            random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        print(f"[CI] accuracy={acc:.4f} f1={f1:.4f}")

    if under_project:
        _train()  # pakai run ambient dari mlflow run
    else:
        with mlflow.start_run(run_name="ci_rf"):
            _train()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_estimators", type=int, default=100)
    ap.add_argument("--max_depth", type=int, default=0)
    args = ap.parse_args()
    main(args.n_estimators, args.max_depth)
