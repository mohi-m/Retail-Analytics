"""
Visualization Module
====================
Functions for creating comprehensive visualizations and dashboards.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_sales_trend(
    df, date_col="Date", amount_col="Total Amount", freq="D", save_path=None
):
    """
    Plot sales trend over time.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data
    date_col : str
        Date column name
    amount_col : str
        Amount column name
    freq : str
        Frequency ('D'=daily, 'W'=weekly, 'M'=monthly)
    save_path : str, optional
        Path to save the figure
    """
    df_agg = (
        df.groupby(pd.Grouper(key=date_col, freq=freq))[amount_col].sum().reset_index()
    )

    plt.figure(figsize=(15, 6))
    plt.plot(df_agg[date_col], df_agg[amount_col], linewidth=2, color="darkblue")
    plt.fill_between(df_agg[date_col], df_agg[amount_col], alpha=0.3)

    # Add trend line
    z = np.polyfit(range(len(df_agg)), df_agg[amount_col], 1)
    p = np.poly1d(z)
    plt.plot(
        df_agg[date_col], p(range(len(df_agg))), "r--", linewidth=2, label="Trend Line"
    )

    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Total Sales ($)", fontsize=12)
    plt.title(f"Sales Trend Over Time ({freq})", fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Sales trend plot saved to {save_path}")

    plt.show()


def plot_category_performance(
    df, category_col="Product Category", amount_col="Total Amount", save_path=None
):
    """
    Plot product category performance.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data
    category_col : str
        Category column name
    amount_col : str
        Amount column name
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Revenue by category
    category_revenue = (
        df.groupby(category_col)[amount_col].sum().sort_values(ascending=False)
    )
    axes[0, 0].barh(
        category_revenue.index,
        category_revenue.values,
        color="steelblue",
        edgecolor="black",
    )
    axes[0, 0].set_xlabel("Total Revenue ($)", fontsize=11)
    axes[0, 0].set_title("Revenue by Product Category", fontsize=13, fontweight="bold")
    axes[0, 0].grid(True, alpha=0.3, axis="x")

    # 2. Transaction count by category
    category_count = df[category_col].value_counts()
    axes[0, 1].bar(
        category_count.index, category_count.values, color="coral", edgecolor="black"
    )
    axes[0, 1].set_xlabel("Product Category", fontsize=11)
    axes[0, 1].set_ylabel("Number of Transactions", fontsize=11)
    axes[0, 1].set_title(
        "Transaction Count by Category", fontsize=13, fontweight="bold"
    )
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis="y")

    # 3. Average transaction value by category
    avg_value = df.groupby(category_col)[amount_col].mean().sort_values(ascending=False)
    axes[1, 0].bar(
        avg_value.index, avg_value.values, color="lightgreen", edgecolor="black"
    )
    axes[1, 0].set_xlabel("Product Category", fontsize=11)
    axes[1, 0].set_ylabel("Average Transaction Value ($)", fontsize=11)
    axes[1, 0].set_title(
        "Average Transaction Value by Category", fontsize=13, fontweight="bold"
    )
    axes[1, 0].tick_params(axis="x", rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis="y")

    # 4. Revenue share (pie chart)
    axes[1, 1].pie(
        category_revenue.values,
        labels=category_revenue.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=sns.color_palette("pastel"),
    )
    axes[1, 1].set_title("Revenue Share by Category", fontsize=13, fontweight="bold")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Category performance plot saved to {save_path}")

    plt.show()


def plot_demographic_analysis(df, save_path=None):
    """
    Plot demographic analysis (age and gender).

    Parameters:
    -----------
    df : pd.DataFrame
        Customer data with demographics
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Age distribution
    axes[0, 0].hist(df["Age"], bins=20, color="skyblue", edgecolor="black", alpha=0.7)
    axes[0, 0].axvline(
        df["Age"].mean(),
        color="red",
        linestyle="--",
        label=f"Mean: {df['Age'].mean():.1f}",
    )
    axes[0, 0].axvline(
        df["Age"].median(),
        color="green",
        linestyle="--",
        label=f"Median: {df['Age'].median():.1f}",
    )
    axes[0, 0].set_xlabel("Age", fontsize=11)
    axes[0, 0].set_ylabel("Frequency", fontsize=11)
    axes[0, 0].set_title("Age Distribution", fontsize=13, fontweight="bold")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3, axis="y")

    # 2. Gender distribution
    gender_counts = df["Gender"].value_counts()
    axes[0, 1].pie(
        gender_counts.values,
        labels=gender_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["lightblue", "lightpink"],
    )
    axes[0, 1].set_title("Gender Distribution", fontsize=13, fontweight="bold")

    # 3. Spending by age group
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-24", "25-34", "35-44", "45-54", "55+"],
    )
    age_spending = df.groupby("Age_Group")["Total_Spent"].mean().sort_values()
    axes[1, 0].barh(
        age_spending.index.astype(str),
        age_spending.values,
        color="orange",
        edgecolor="black",
    )
    axes[1, 0].set_xlabel("Average Total Spent ($)", fontsize=11)
    axes[1, 0].set_title(
        "Average Spending by Age Group", fontsize=13, fontweight="bold"
    )
    axes[1, 0].grid(True, alpha=0.3, axis="x")

    # 4. Spending by gender
    gender_spending = df.groupby("Gender")["Total_Spent"].mean()
    axes[1, 1].bar(
        gender_spending.index,
        gender_spending.values,
        color=["lightblue", "lightpink"],
        edgecolor="black",
    )
    axes[1, 1].set_xlabel("Gender", fontsize=11)
    axes[1, 1].set_ylabel("Average Total Spent ($)", fontsize=11)
    axes[1, 1].set_title("Average Spending by Gender", fontsize=13, fontweight="bold")
    axes[1, 1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Demographic analysis plot saved to {save_path}")

    plt.show()


def plot_cohort_analysis(df, save_path=None):
    """
    Plot cohort analysis heatmap.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data with Date and Customer ID
    save_path : str, optional
        Path to save the figure
    """
    # Create cohort month
    df["OrderMonth"] = df["Date"].dt.to_period("M")
    df["CohortMonth"] = (
        df.groupby("Customer ID")["Date"].transform("min").dt.to_period("M")
    )

    # Calculate cohort index
    df["CohortIndex"] = (df["OrderMonth"] - df["CohortMonth"]).apply(lambda x: x.n)

    # Create cohort data
    cohort_data = (
        df.groupby(["CohortMonth", "CohortIndex"])["Customer ID"]
        .nunique()
        .reset_index()
    )
    cohort_data.rename(columns={"Customer ID": "TotalUsers"}, inplace=True)

    # Create pivot table
    cohort_pivot = cohort_data.pivot(
        index="CohortMonth", columns="CohortIndex", values="TotalUsers"
    )

    # Calculate retention rate
    cohort_size = cohort_pivot.iloc[:, 0]
    retention = cohort_pivot.divide(cohort_size, axis=0) * 100

    # Plot
    plt.figure(figsize=(15, 8))
    sns.heatmap(
        retention,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        cbar_kws={"label": "Retention Rate (%)"},
    )
    plt.xlabel("Cohort Index (Months)", fontsize=12)
    plt.ylabel("Cohort Month", fontsize=12)
    plt.title("Customer Retention Cohort Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Cohort analysis plot saved to {save_path}")

    plt.show()


def plot_rfm_heatmap(rfm_df, save_path=None):
    """
    Plot RFM distribution heatmap.

    Parameters:
    -----------
    rfm_df : pd.DataFrame
        RFM dataframe with Recency, Frequency, Monetary
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Recency
    axes[0].hist(
        rfm_df["Recency"], bins=30, color="steelblue", edgecolor="black", alpha=0.7
    )
    axes[0].set_xlabel("Recency (Days)", fontsize=11)
    axes[0].set_ylabel("Number of Customers", fontsize=11)
    axes[0].set_title("Recency Distribution", fontsize=13, fontweight="bold")
    axes[0].grid(True, alpha=0.3, axis="y")

    # Frequency
    axes[1].hist(
        rfm_df["Frequency"], bins=30, color="coral", edgecolor="black", alpha=0.7
    )
    axes[1].set_xlabel("Frequency (Transactions)", fontsize=11)
    axes[1].set_ylabel("Number of Customers", fontsize=11)
    axes[1].set_title("Frequency Distribution", fontsize=13, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")

    # Monetary
    axes[2].hist(
        rfm_df["Monetary"], bins=30, color="lightgreen", edgecolor="black", alpha=0.7
    )
    axes[2].set_xlabel("Monetary (Total Spent $)", fontsize=11)
    axes[2].set_ylabel("Number of Customers", fontsize=11)
    axes[2].set_title("Monetary Distribution", fontsize=13, fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"RFM heatmap saved to {save_path}")

    plt.show()


def create_dashboard_summary(df, output_path):
    """
    Create summary statistics for dashboard export.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data
    output_path : str
        Path to save CSV file
    """
    summary = {
        "Total Revenue": [df["Total Amount"].sum()],
        "Total Transactions": [len(df)],
        "Unique Customers": [df["Customer ID"].nunique()],
        "Average Transaction Value": [df["Total Amount"].mean()],
        "Average Customer Value": [
            df.groupby("Customer ID")["Total Amount"].sum().mean()
        ],
        "Total Units Sold": [df["Quantity"].sum()],
        "Average Items per Transaction": [df["Quantity"].mean()],
        "Date Range": [f"{df['Date'].min()} to {df['Date'].max()}"],
    }

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(output_path, index=False)
    logger.info(f"Dashboard summary exported to {output_path}")

    return summary_df


def export_tableau_data(df, customer_df, segment_df, output_dir):
    """
    Export data in Tableau-ready format.

    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data
    customer_df : pd.DataFrame
        Customer-level features
    segment_df : pd.DataFrame
        Segment assignments
    output_dir : str
        Directory to save files
    """
    # Transaction-level export
    df.to_csv(f"{output_dir}/transactions.csv", index=False)

    # Customer-level export
    customer_df.to_csv(f"{output_dir}/customers.csv", index=False)

    # Segment export
    segment_df.to_csv(f"{output_dir}/segments.csv", index=False)

    # Aggregated sales by date and category
    sales_agg = (
        df.groupby(["Date", "Product Category"])
        .agg({"Total Amount": "sum", "Quantity": "sum", "Transaction ID": "count"})
        .reset_index()
    )
    sales_agg.columns = [
        "Date",
        "Product Category",
        "Total Revenue",
        "Total Quantity",
        "Transaction Count",
    ]
    sales_agg.to_csv(f"{output_dir}/sales_by_date_category.csv", index=False)

    logger.info(f"Tableau data exported to {output_dir}")


if __name__ == "__main__":
    print("Visualization Module Loaded")
    print("Available functions:")
    print("  - plot_sales_trend()")
    print("  - plot_category_performance()")
    print("  - plot_demographic_analysis()")
    print("  - plot_cohort_analysis()")
    print("  - plot_rfm_heatmap()")
    print("  - create_dashboard_summary()")
    print("  - export_tableau_data()")
