"""Configuration settings for the retail analytics project."""

import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARDS_DIR = BASE_DIR / "dashboards"

# Database
DB_PATH = DATA_DIR / "retail_sales.db"

# Data file
DATA_FILE = "retail_sales_dataset.csv"
RAW_DATA_PATH = RAW_DATA_DIR / DATA_FILE

# Processing settings
REQUIRED_COLUMNS = [
    "Transaction ID",
    "Date",
    "Customer ID",
    "Gender",
    "Age",
    "Product Category",
    "Quantity",
    "Price per Unit",
    "Total Amount",
]

# Analysis parameters
MIN_TRANSACTIONS_FOR_RFM = 2
RFM_QUANTILES = 5
N_CLUSTERS = 4  # for customer segmentation

# Visualization settings
FIGURE_SIZE = (12, 6)
DPI = 100
STYLE = "seaborn-v0_8-darkgrid"

# Random seed for reproducibility
RANDOM_STATE = 42
