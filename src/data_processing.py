"""Data processing functions for retail sales analysis."""

import pandas as pd
import numpy as np
from datetime import datetime
import sqlite3
import logging

# SQLAlchemy is optional - falls back to sqlite3 if not available
try:
    from sqlalchemy import create_engine

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def load_csv_data(file_path):
    """Load retail sales data from CSV file."""
    try:
        df = pd.read_csv(file_path)
        logger.info(
            f"Loaded {df.shape[0]} rows, {df.shape[1]} columns from {file_path}"
        )
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise


def check_data_quality(df):
    """Run data quality checks and return metrics."""
    quality_report = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "memory_usage": df.memory_usage(deep=True).sum() / 1024**2,
    }

    logger.info(
        f"Data Quality: {quality_report['total_rows']:,} rows, "
        f"{sum(quality_report['missing_values'].values())} missing, "
        f"{quality_report['duplicate_rows']} duplicates"
    )

    return quality_report


def clean_data(df):
    """Clean data by removing duplicates and handling missing values."""
    df_clean = df.copy()

    # Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    if (removed := initial_rows - len(df_clean)) > 0:
        logger.info(f"Removed {removed} duplicates")

    # Handle missing values
    if df_clean.isnull().sum().sum() > 0:
        df_clean = df_clean.dropna(
            subset=["Transaction ID", "Customer ID", "Total Amount"]
        )
        logger.info(f"Removed rows with missing critical values")

    # Fix data types
    for col in ["Transaction ID", "Customer ID", "Age", "Quantity"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(int)

    # Validate ranges
    if "Total Amount" in df_clean.columns:
        df_clean = df_clean[df_clean["Total Amount"] > 0]
    if "Quantity" in df_clean.columns:
        df_clean = df_clean[df_clean["Quantity"] > 0]
    if "Age" in df_clean.columns:
        df_clean = df_clean[(df_clean["Age"] >= 18) & (df_clean["Age"] <= 100)]

    logger.info(f"Cleaning complete: {df_clean.shape[0]} rows")
    return df_clean


def extract_date_features(df, date_column="Date"):
    """Extract date features (year, month, day, quarter, etc.)."""
    df_enhanced = df.copy()
    df_enhanced[date_column] = pd.to_datetime(df_enhanced[date_column])

    df_enhanced["Year"] = df_enhanced[date_column].dt.year
    df_enhanced["Month"] = df_enhanced[date_column].dt.month
    df_enhanced["Month_Name"] = df_enhanced[date_column].dt.month_name()
    df_enhanced["Day"] = df_enhanced[date_column].dt.day
    df_enhanced["DayOfWeek"] = df_enhanced[date_column].dt.dayofweek
    df_enhanced["DayOfWeek_Name"] = df_enhanced[date_column].dt.day_name()
    df_enhanced["Quarter"] = df_enhanced[date_column].dt.quarter
    df_enhanced["Week"] = df_enhanced[date_column].dt.isocalendar().week
    df_enhanced["Is_Weekend"] = df_enhanced["DayOfWeek"].isin([5, 6]).astype(int)

    logger.info("Date features extracted")
    return df_enhanced


def create_database_connection(db_path):
    """Create SQLite database connection (uses SQLAlchemy if available, otherwise sqlite3)."""
    try:
        if SQLALCHEMY_AVAILABLE:
            engine = create_engine(f"sqlite:///{db_path}")
            logger.info(f"Connected to database (SQLAlchemy): {db_path}")
            return engine
        else:
            conn = sqlite3.connect(db_path)
            logger.info(f"Connected to database (sqlite3): {db_path}")
            return conn
    except Exception as e:
        logger.error(f"Database connection error: {e}")
        raise


def import_to_database(df, db_path, table_name="retail_sales", if_exists="replace"):
    """Import dataframe to SQLite database."""
    try:
        df_import = df.copy()
        df_import.columns = [col.lower().replace(" ", "_") for col in df_import.columns]

        conn = sqlite3.connect(db_path)
        df_import.to_sql(table_name, conn, if_exists=if_exists, index=False)

        # Verify
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        count = cursor.fetchone()[0]
        conn.close()

        logger.info(
            f"Imported {len(df_import)} rows to {table_name}, verified {count} rows"
        )
        return True
    except Exception as e:
        logger.error(f"Import error: {e}")
        raise


def execute_sql_script(db_path, script_path):
    """Execute SQL script file on database."""
    try:
        conn = sqlite3.connect(db_path)
        with open(script_path, "r") as f:
            conn.executescript(f.read())
        conn.commit()
        conn.close()
        logger.info(f"Executed SQL script: {script_path}")
        return True
    except Exception as e:
        logger.error(f"SQL script error: {e}")
        raise


def query_database(db_path, query):
    """Execute SQL query and return results as dataframe."""
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(query, conn)
        conn.close()
        logger.info(f"Query returned {len(df)} rows")
        return df
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise


def export_to_csv(df, file_path):
    """Export dataframe to CSV file."""
    try:
        df.to_csv(file_path, index=False)
        logger.info(f"Exported to: {file_path}")
        return True
    except Exception as e:
        logger.error(f"Export error: {e}")
        raise


def get_summary_statistics(df):
    """
    Generate summary statistics for the dataset.

    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe

    Returns:
    --------
    dict
        Dictionary containing summary statistics
    """
    summary = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.to_dict(),
        "numerical_summary": df.describe().to_dict(),
        "categorical_summary": {},
    }

    # Get categorical summaries
    categorical_cols = df.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        if col not in ["Transaction ID", "Customer ID"]:
            summary["categorical_summary"][col] = df[col].value_counts().to_dict()

    return summary


if __name__ == "__main__":
    # Example usage
    print("Data Processing Module Loaded")
    print("Available functions:")
    print("  - load_csv_data()")
    print("  - check_data_quality()")
    print("  - clean_data()")
    print("  - extract_date_features()")
    print("  - import_to_database()")
    print("  - query_database()")
