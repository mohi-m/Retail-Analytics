# Retail Analytics Project

## Overview

A data analysis project focused on retail sales data to understand customer behavior and improve business decisions. Built using Python, SQL, and machine learning to segment customers, predict lifetime value, and generate insights.

### What's Inside

- **Database & SQL**: SQLite database with optimized queries for sales analysis
- **Customer Segmentation**: RFM analysis and K-means clustering
- **Predictive Models**: Customer lifetime value prediction using Random Forest
- **Visualizations**: Charts and graphs for sales trends, customer demographics, and product performance
- **Business Insights**: Data-driven recommendations based on analysis

---

## 📁 Project Structure

```
Retail-Analytics/
├── data/
│   ├── raw/                           # Original CSV dataset
│   │   └── retail_sales_dataset.csv
│   ├── processed/                     # Cleaned and processed data
│   └── retail_sales.db               # SQLite database
├── sql/
│   ├── create_tables.sql             # Database schema and indexes
│   ├── exploratory_queries.sql       # Business analysis queries
│   └── rfm_analysis.sql              # RFM customer segmentation queries
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Initial EDA and data quality checks
│   ├── 02_customer_segmentation.ipynb # K-means clustering and RFM analysis
│   ├── 03_predictive_modeling.ipynb  # CLV prediction and classification
│   └── 04_visualization_insights.ipynb # Comprehensive visualizations
├── src/
│   ├── data_processing.py            # Data loading, cleaning, database functions
│   ├── feature_engineering.py        # Feature creation for ML models
│   ├── clustering.py                 # K-means clustering utilities
│   ├── modeling.py                   # ML model training and evaluation
│   └── visualization.py              # Plotting and dashboard exports
├── dashboards/
│   └── tableau_exports/              # CSV files for Tableau
├── reports/
│   ├── figures/                      # Generated visualizations
│   └── insights_report.md            # Business recommendations
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab
- SQLite3

### Installation

1. **Clone the repository**

   ```bash
   cd "c:\Users\mohi2\OneDrive\Documents\GIT Projects\Retail-Analytics"
   ```

2. **Create virtual environment** (recommended)

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add your data**

   Place `retail_sales_dataset.csv` in the `data/raw/` folder

## Usage

### 1. Data Exploration

Start with `notebooks/01_data_exploration.ipynb` to:

- Load and clean the data
- Check for missing values and duplicates
- Create date-based features
- Generate initial visualizations
- Export processed data to `data/processed/`

### 2. Database Setup

Use `notebooks/01b_database_setup.ipynb` to:

- Create SQLite database from the cleaned data
- Add indexes for better query performance
- Run SQL queries for sales analysis
- Calculate RFM metrics

### 3. Customer Segmentation

Run `notebooks/02_customer_segmentation.ipynb` for:

- RFM feature calculation
- K-means clustering to find customer segments
- Visualizations with PCA and t-SNE
- Segment profiling (Champions, Loyal Customers, At Risk, etc.)

### 4. Predictive Modeling

Execute `notebooks/03_predictive_modeling.ipynb` to build:

- Customer Lifetime Value (CLV) prediction model
- High-value customer classification
- Feature importance analysis

### 5. Visualizations

Create charts and dashboards with `notebooks/04_visualization_insights.ipynb`:

- Sales trends and seasonality
- Category performance
- Customer demographics
- Cohort analysis

## Key Findings

The analysis reveals several customer segments:

- **Champions**: Top spenders, buy frequently
- **Loyal Customers**: Regular purchasers, good retention
- **At Risk**: Previously active, now declining
- **New Customers**: Recent first purchases

Other insights include product category performance, seasonal patterns, and demographic trends.

## Tech Stack

- Python (pandas, numpy, scikit-learn, matplotlib, seaborn)
- SQL (SQLite)
- Jupyter Notebooks
- Optional: Plotly for interactive charts
- Unique customers: 500+ individuals
- Product categories: 3-5 categories
- Time span: Full year of data

### Model Performance

## Notes

- SQLAlchemy is optional - the project uses sqlite3 (built-in to Python)
- Jupyter notebooks walk through each analysis step
- All visualizations save to `reports/figures/`
- SQL queries available in the `sql/` folder for reference

## Future Ideas

- Add time-series forecasting (ARIMA)
- Build a product recommendation system
- Create an interactive dashboard with Streamlit
- Implement market basket analysis

For questions or issues:

1. Check the notebooks for detailed documentation
2. Review the SQL scripts for query examples
3. Examine the source code in `src/` for reusable functions

---
