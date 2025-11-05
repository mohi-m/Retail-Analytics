"""Feature engineering functions for ML models."""

import pandas as pd
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_rfm_features(
    df, customer_col="Customer ID", date_col="Date", amount_col="Total Amount"
):
    """Calculate RFM (Recency, Frequency, Monetary) features."""
    # Ensure date is datetime
    df[date_col] = pd.to_datetime(df[date_col])

    # Get reference date (latest date in dataset)
    reference_date = df[date_col].max()

    # Calculate RFM
    rfm = (
        df.groupby(customer_col)
        .agg(
            {
                date_col: lambda x: (reference_date - x.max()).days,  # Recency
                "Transaction ID": "count",  # Frequency
                amount_col: "sum",  # Monetary
            }
        )
        .reset_index()
    )

    rfm.columns = [customer_col, "Recency", "Frequency", "Monetary"]

    logger.info(f"RFM features calculated for {len(rfm)} customers")
    return rfm


def create_customer_features(df):
    """
    Create comprehensive customer-level features.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data

    Returns:
    --------
    pd.DataFrame
        Customer features
    """
    # Ensure date is datetime
    df["Date"] = pd.to_datetime(df["Date"])
    reference_date = df["Date"].max()

    customer_features = (
        df.groupby("Customer ID")
        .agg(
            {
                # Basic metrics
                "Transaction ID": "count",
                "Total Amount": ["sum", "mean", "std", "min", "max"],
                "Quantity": ["sum", "mean"],
                "Price per Unit": ["mean", "std"],
                # Date-based metrics
                "Date": [
                    lambda x: (reference_date - x.max()).days,  # Recency
                    lambda x: (x.max() - x.min()).days,  # Customer lifetime
                    lambda x: x.nunique(),  # Number of unique transaction dates
                ],
                # Categorical metrics
                "Product Category": lambda x: x.nunique(),  # Category diversity
                "Gender": "first",
                "Age": "first",
            }
        )
        .reset_index()
    )

    # Flatten column names
    customer_features.columns = [
        "Customer ID",
        "Transaction_Count",
        "Total_Spent",
        "Avg_Transaction_Value",
        "Std_Transaction_Value",
        "Min_Transaction_Value",
        "Max_Transaction_Value",
        "Total_Quantity",
        "Avg_Quantity",
        "Avg_Price_Per_Unit",
        "Std_Price_Per_Unit",
        "Recency_Days",
        "Customer_Lifetime_Days",
        "Unique_Transaction_Days",
        "Category_Diversity",
        "Gender",
        "Age",
    ]

    # Additional derived features
    customer_features["Purchase_Frequency"] = (
        customer_features["Transaction_Count"]
        / (customer_features["Customer_Lifetime_Days"] + 1)
    ) * 30  # Purchases per month

    customer_features["Avg_Days_Between_Purchases"] = customer_features[
        "Customer_Lifetime_Days"
    ] / (customer_features["Transaction_Count"] + 1)

    # Transaction value variability
    customer_features["Transaction_Value_CV"] = customer_features[
        "Std_Transaction_Value"
    ] / (customer_features["Avg_Transaction_Value"] + 1)

    # Customer value score (simplified CLV)
    customer_features["Customer_Value_Score"] = (
        customer_features["Total_Spent"]
        * customer_features["Purchase_Frequency"]
        / (customer_features["Recency_Days"] + 1)
    )

    logger.info(
        f"Created {len(customer_features.columns)} features for {len(customer_features)} customers"
    )
    return customer_features


def create_product_affinity_features(df):
    """
    Create product category affinity features.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data

    Returns:
    --------
    pd.DataFrame
        Product affinity features
    """
    # Category spending per customer
    category_spending = (
        df.groupby(["Customer ID", "Product Category"])["Total Amount"]
        .sum()
        .unstack(fill_value=0)
    )

    # Add prefix
    category_spending.columns = ["Spending_" + col for col in category_spending.columns]
    category_spending = category_spending.reset_index()

    # Category purchase count per customer
    category_count = (
        df.groupby(["Customer ID", "Product Category"]).size().unstack(fill_value=0)
    )
    category_count.columns = ["Count_" + col for col in category_count.columns]
    category_count = category_count.reset_index()

    # Merge
    affinity_features = category_spending.merge(category_count, on="Customer ID")

    # Favorite category (most purchased)
    spending_cols = [
        col for col in affinity_features.columns if col.startswith("Spending_")
    ]
    affinity_features["Favorite_Category"] = (
        affinity_features[spending_cols].idxmax(axis=1).str.replace("Spending_", "")
    )

    logger.info(
        f"Created product affinity features for {len(affinity_features)} customers"
    )
    return affinity_features


def create_time_based_features(df):
    """
    Create time-based behavioral features.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data

    Returns:
    --------
    pd.DataFrame
        Time-based features
    """
    df["Date"] = pd.to_datetime(df["Date"])

    time_features = (
        df.groupby("Customer ID")
        .agg(
            {
                "Is_Weekend": "mean",  # Proportion of weekend purchases
                "Month": lambda x: (
                    x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
                ),  # Preferred month
                "DayOfWeek": lambda x: (
                    x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
                ),  # Preferred day
                "Quarter": lambda x: x.nunique(),  # Number of quarters active
            }
        )
        .reset_index()
    )

    time_features.columns = [
        "Customer ID",
        "Weekend_Purchase_Ratio",
        "Preferred_Month",
        "Preferred_DayOfWeek",
        "Active_Quarters",
    ]

    logger.info(f"Created time-based features for {len(time_features)} customers")
    return time_features


def create_master_feature_set(df):
    """
    Create comprehensive master feature set combining all features.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data

    Returns:
    --------
    pd.DataFrame
        Master feature set
    """
    logger.info("Creating master feature set...")

    # Create individual feature sets
    customer_features = create_customer_features(df)
    affinity_features = create_product_affinity_features(df)
    time_features = create_time_based_features(df)

    # Merge all features
    master_features = customer_features.merge(
        affinity_features, on="Customer ID", how="left"
    )
    master_features = master_features.merge(time_features, on="Customer ID", how="left")

    # Fill missing values
    master_features = master_features.fillna(0)

    logger.info(
        f"Master feature set created with {len(master_features.columns)} features"
    )
    return master_features


def encode_categorical_features(df, categorical_cols):
    """
    Encode categorical features for machine learning.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    categorical_cols : list
        List of categorical column names

    Returns:
    --------
    pd.DataFrame
        Dataframe with encoded features
    """
    df_encoded = df.copy()

    for col in categorical_cols:
        if col in df_encoded.columns:
            # Use one-hot encoding
            dummies = pd.get_dummies(df_encoded[col], prefix=col, drop_first=True)
            df_encoded = pd.concat([df_encoded, dummies], axis=1)
            df_encoded = df_encoded.drop(col, axis=1)
            logger.info(f"Encoded {col}")

    return df_encoded


def scale_features(df, feature_cols, method="standard"):
    """
    Scale numerical features.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    feature_cols : list
        List of features to scale
    method : str
        Scaling method ('standard' or 'minmax')

    Returns:
    --------
    pd.DataFrame, scaler
        Scaled dataframe and fitted scaler
    """
    from sklearn.preprocessing import StandardScaler, MinMaxScaler

    df_scaled = df.copy()

    if method == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])

    logger.info(f"Scaled {len(feature_cols)} features using {method} scaling")
    return df_scaled, scaler


def create_age_groups(df, age_col="Age"):
    """
    Create age group categories.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    age_col : str
        Age column name

    Returns:
    --------
    pd.DataFrame
        Dataframe with age group column
    """
    df_age = df.copy()

    df_age["Age_Group"] = pd.cut(
        df_age[age_col],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-24", "25-34", "35-44", "45-54", "55+"],
    )

    logger.info("Age groups created")
    return df_age


def create_spending_segments(df, monetary_col="Total_Spent"):
    """
    Create customer spending segments.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    monetary_col : str
        Monetary value column name

    Returns:
    --------
    pd.DataFrame
        Dataframe with spending segment
    """
    df_segments = df.copy()

    # Calculate quartiles
    quartiles = df_segments[monetary_col].quantile([0.25, 0.5, 0.75])

    df_segments["Spending_Segment"] = pd.cut(
        df_segments[monetary_col],
        bins=[0, quartiles[0.25], quartiles[0.5], quartiles[0.75], float("inf")],
        labels=["Low", "Medium", "High", "Very High"],
    )

    logger.info("Spending segments created")
    return df_segments


if __name__ == "__main__":
    print("Feature Engineering Module Loaded")
    print("Available functions:")
    print("  - calculate_rfm_features()")
    print("  - create_customer_features()")
    print("  - create_product_affinity_features()")
    print("  - create_time_based_features()")
    print("  - create_master_feature_set()")
