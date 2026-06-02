import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_processing import create_aggregate_features, create_rfm_features


# =========================
# MAIN PIPELINE
# =========================
if __name__ == "__main__":

    # =========================
    # LOAD DATA
    # =========================
    df = pd.read_csv("data/raw/data.csv")

    agg_df = create_aggregate_features(df)
    rfm_df = create_rfm_features(df)

    features = agg_df.merge(rfm_df, on="CustomerId", how="left")
    features = features.fillna(0)


    # =========================
    # CREATE TARGET (KMEANS)
    # =========================
    rfm = rfm_df.copy()

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    # 🔍 IMPORTANT: inspect clusters
    print("\nCluster Summary:")
    print(rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean())

    # ⚠️ choose high risk cluster (based on output above)
    high_risk_cluster = rfm.groupby("Cluster")["Recency"].mean().idxmax()

    rfm["is_high_risk"] = (rfm["Cluster"] == high_risk_cluster).astype(int)


    # =========================
    # MERGE DATA
    # =========================
    data = features.merge(
        rfm[["CustomerId", "is_high_risk"]],
        on="CustomerId",
        how="left"
    )

    X = data.drop(columns=["CustomerId", "is_high_risk"])
    y = data["is_high_risk"]


    # =========================
    # TRAIN-TEST SPLIT
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


    # =========================
    # MLflow Setup
    # =========================
    mlflow.set_experiment("credit-risk-model")


    # =========================
    # LOGISTIC REGRESSION
    # =========================
    with mlflow.start_run(run_name="Logistic Regression"):

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        mlflow.log_param("model_type", "LogisticRegression")

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        mlflow.log_metric("f1", f1_score(y_test, y_pred))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_prob))

        mlflow.sklearn.log_model(model, "logistic_model")


    # =========================
    # RANDOM FOREST
    # =========================
    with mlflow.start_run(run_name="Random Forest"):

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)

        y_pred_rf = rf_model.predict(X_test)
        y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", 100)

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred_rf))
        mlflow.log_metric("precision", precision_score(y_test, y_pred_rf))
        mlflow.log_metric("recall", recall_score(y_test, y_pred_rf))
        mlflow.log_metric("f1", f1_score(y_test, y_pred_rf))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_prob_rf))

        mlflow.sklearn.log_model(rf_model, "random_forest_model")


    # =========================
    # MODEL COMPARISON
    # =========================
    print("\nMODEL COMPARISON")
    print("Logistic Regression ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("Random Forest ROC-AUC:", roc_auc_score(y_test, y_prob_rf))

    if roc_auc_score(y_test, y_prob_rf) > roc_auc_score(y_test, y_prob):
        best_model = rf_model
        print("\nBest Model: Random Forest")
    else:
        best_model = model
        print("\nBest Model: Logistic Regression")


import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_processing import create_aggregate_features, create_rfm_features


# =========================
# MAIN PIPELINE
# =========================
if __name__ == "__main__":

    # =========================
    # LOAD DATA
    # =========================
    df = pd.read_csv("data/raw/data.csv")

    agg_df = create_aggregate_features(df)
    rfm_df = create_rfm_features(df)

    features = agg_df.merge(rfm_df, on="CustomerId", how="left")
    features = features.fillna(0)


    # =========================
    # CREATE TARGET (KMEANS)
    # =========================
    rfm = rfm_df.copy()

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    # 🔍 IMPORTANT: inspect clusters
    print("\nCluster Summary:")
    print(rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean())

    # ⚠️ choose high risk cluster (based on output above)
    high_risk_cluster = rfm.groupby("Cluster")["Recency"].mean().idxmax()

    rfm["is_high_risk"] = (rfm["Cluster"] == high_risk_cluster).astype(int)


    # =========================
    # MERGE DATA
    # =========================
    data = features.merge(
        rfm[["CustomerId", "is_high_risk"]],
        on="CustomerId",
        how="left"
    )

    X = data.drop(columns=["CustomerId", "is_high_risk"])
    y = data["is_high_risk"]


    # =========================
    # TRAIN-TEST SPLIT
    # =========================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


    # =========================
    # MLflow Setup
    # =========================
    mlflow.set_experiment("credit-risk-model")


    # =========================
    # LOGISTIC REGRESSION
    # =========================
    with mlflow.start_run(run_name="Logistic Regression"):

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        mlflow.log_param("model_type", "LogisticRegression")

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred))
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        mlflow.log_metric("f1", f1_score(y_test, y_pred))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_prob))

        mlflow.sklearn.log_model(model, "logistic_model")


    # =========================
    # RANDOM FOREST
    # =========================
    with mlflow.start_run(run_name="Random Forest"):

        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)

        y_pred_rf = rf_model.predict(X_test)
        y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", 100)

        mlflow.log_metric("accuracy", accuracy_score(y_test, y_pred_rf))
        mlflow.log_metric("precision", precision_score(y_test, y_pred_rf))
        mlflow.log_metric("recall", recall_score(y_test, y_pred_rf))
        mlflow.log_metric("f1", f1_score(y_test, y_pred_rf))
        mlflow.log_metric("roc_auc", roc_auc_score(y_test, y_prob_rf))

        mlflow.sklearn.log_model(rf_model, "random_forest_model")


    # =========================
    # MODEL COMPARISON
    # =========================
    print("\nMODEL COMPARISON")
    print("Logistic Regression ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("Random Forest ROC-AUC:", roc_auc_score(y_test, y_prob_rf))

    if roc_auc_score(y_test, y_prob_rf) > roc_auc_score(y_test, y_prob):
        best_model = rf_model
        print("\nBest Model: Random Forest")
    else:
        best_model = model
        print("\nBest Model: Logistic Regression")


import joblib

model_name = (
    "random_forest_model.pkl"
    if roc_auc_score(y_test, y_prob_rf) > roc_auc_score(y_test, y_prob)
    else "logistic_model.pkl"
)

joblib.dump(best_model, model_name)

print(f"Model saved successfully as {model_name}")
        

        