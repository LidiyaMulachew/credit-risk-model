import pandas as pd
import numpy as np


def load_data(file_path):
    """
    Load raw transaction data.
    """
    return pd.read_csv(file_path)

def create_aggregate_features(df):
    """
    Create customer-level aggregate transaction features.
    """

    agg_df = df.groupby("CustomerId").agg(
        Total_Transaction_Amount=("Amount", "sum"),
        Average_Transaction_Amount=("Amount", "mean"),
        Transaction_Count=("Amount", "count"),
        Std_Transaction_Amount=("Amount", "std")
    ).reset_index()

    return agg_df


def create_rfm_features(df):
    """
    Create Recency, Frequency, Monetary features for credit risk.
    """

    df = df.copy()


    df["TransactionStartTime"] = pd.to_datetime(df["TransactionStartTime"])

    snapshot_date = df["TransactionStartTime"].max()

    rfm = df.groupby("CustomerId").agg(
        Recency=("TransactionStartTime", lambda x: (snapshot_date - x.max()).days),
        Frequency=("TransactionId", "count"),
        Monetary=("Amount", "sum")
    ).reset_index()

    return rfm


