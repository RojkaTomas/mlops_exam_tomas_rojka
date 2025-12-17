import argparse
import json
import os
import shutil

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

import mlflow
import mlflow.sklearn


def flatten_report(report: dict) -> dict:
    out = {}
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                out[f"report/{label}/{k}"] = float(v)
        else:
            out[f"report/{label}"] = float(metrics)
    return out


def read_csv(folder: str, filename: str) -> pd.DataFrame:
    p = os.path.join(folder, filename)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required file: {p}")
    return pd.read_csv(p)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_ready", type=str, required=True)
    parser.add_argument("--test_ready", type=str, required=True)
    parser.add_argument("--target_col", type=str, default="house_affiliation")

    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--min_samples_split", type=int, default=2)
    parser.add_argument("--min_samples_leaf", type=int, default=1)
    parser.add_argument("--random_state", type=int, default=42)

    parser.add_argument("--model_output", type=str, required=True)
    args = parser.parse_args()

    # Load prepared data
    X_train = read_csv(args.train_ready, "X_train.csv")
    y_train_df = read_csv(args.train_ready, "y_train.csv")
    X_test = read_csv(args.test_ready, "X_test.csv")
    y_test_df = read_csv(args.test_ready, "y_test.csv")

    if args.target_col not in y_train_df.columns or args.target_col not in y_test_df.columns:
        raise ValueError(
            f"Target column '{args.target_col}' not found in y files. "
            f"y_train cols: {list(y_train_df.columns)}, y_test cols: {list(y_test_df.columns)}"
        )

    y_train = y_train_df[args.target_col].astype(str)
    y_test = y_test_df[args.target_col].astype(str)

    # Train
    clf = DecisionTreeClassifier(
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=args.random_state,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    # MLflow logging
    try:
        mlflow.set_tracking_uri(mlflow.get_tracking_uri())
    except Exception:
        pass

    # IMPORTANT: do not shadow mlflow name
    with mlflow.start_run() as run:
        mlflow.log_param("max_depth", args.max_depth)
        mlflow.log_param("min_samples_split", args.min_samples_split)
        mlflow.log_param("min_samples_leaf", args.min_samples_leaf)
        mlflow.log_param("random_state", args.random_state)

        mlflow.log_metric("accuracy", acc)

        for k, v in flatten_report(report).items():
            mlflow.log_metric(k, v)

    # Ensure output folder exists and is empty-ish
    os.makedirs(args.model_output, exist_ok=True)

    # Save MLflow model to ROOT of model_output (creates MLmodel at root)
    # If output folder isn't empty, save_model can fail; so clear first.
    for item in os.listdir(args.model_output):
        p = os.path.join(args.model_output, item)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        except Exception:
            pass

    mlflow.sklearn.save_model(clf, path=args.model_output)

    # Also save joblib (optional but useful)
    model_joblib_path = os.path.join(args.model_output, "model.joblib")
    joblib.dump(clf, model_joblib_path)

    # Copy inference metadata for deployment
    feat_json = os.path.join(args.train_ready, "feature_columns.json")
    if os.path.exists(feat_json):
        with open(feat_json, "r", encoding="utf-8") as f:
            cols = json.load(f)
        with open(os.path.join(args.model_output, "feature_columns.json"), "w", encoding="utf-8") as f:
            json.dump(cols, f, ensure_ascii=False, indent=2)

    classes_json = os.path.join(args.train_ready, "label_classes.json")
    if os.path.exists(classes_json):
        with open(classes_json, "r", encoding="utf-8") as f:
            c = json.load(f)
        with open(os.path.join(args.model_output, "label_classes.json"), "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False, indent=2)

    print("✅ Done")
    print("Accuracy:", acc)
    print("MLflow model saved to:", args.model_output)
    print("Joblib saved to:", model_joblib_path)


if __name__ == "__main__":
    main()
