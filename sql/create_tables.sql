-- ============================================================================
-- Retail Analytics Database Schema
-- ============================================================================
-- Purpose: Create tables and indexes for retail sales analysis
-- Database: SQLite
-- ============================================================================

-- Drop existing tables if they exist
DROP TABLE IF EXISTS retail_sales;
DROP TABLE IF EXISTS customer_summary;
DROP TABLE IF EXISTS product_summary;

-- ============================================================================
-- Main Transaction Table
-- ============================================================================
CREATE TABLE retail_sales (
    transaction_id INTEGER PRIMARY KEY,
    date DATE NOT NULL,
    customer_id INTEGER NOT NULL,
    gender TEXT CHECK(gender IN ('Male', 'Female')),
    age INTEGER CHECK(age >= 0 AND age <= 120),
    product_category TEXT NOT NULL,
    quantity INTEGER CHECK(quantity > 0),
    price_per_unit REAL CHECK(price_per_unit > 0),
    total_amount REAL CHECK(total_amount > 0),
    
    -- Derived date columns
    year INTEGER,
    month INTEGER,
    month_name TEXT,
    day INTEGER,
    day_of_week INTEGER,
    day_of_week_name TEXT,
    quarter INTEGER,
    week INTEGER
);

-- ============================================================================
-- Indexes for Performance Optimization
-- ============================================================================

-- Index on customer_id for customer-level analysis
CREATE INDEX idx_customer_id ON retail_sales(customer_id);

-- Index on date for time-series queries
CREATE INDEX idx_date ON retail_sales(date);

-- Index on product_category for category analysis
CREATE INDEX idx_product_category ON retail_sales(product_category);

-- Composite index for customer-date queries (RFM analysis)
CREATE INDEX idx_customer_date ON retail_sales(customer_id, date);

-- Composite index for category-date queries (trend analysis)
CREATE INDEX idx_category_date ON retail_sales(product_category, date);

-- Index on gender for demographic analysis
CREATE INDEX idx_gender ON retail_sales(gender);

-- Index on age for age-based segmentation
CREATE INDEX idx_age ON retail_sales(age);

-- ============================================================================
-- Customer Summary Table (Materialized View Alternative)
-- ============================================================================
CREATE TABLE customer_summary AS
SELECT 
    customer_id,
    gender,
    age,
    COUNT(*) as total_transactions,
    SUM(total_amount) as total_spent,
    AVG(total_amount) as avg_transaction_value,
    MIN(date) as first_purchase_date,
    MAX(date) as last_purchase_date,
    COUNT(DISTINCT product_category) as categories_purchased,
    SUM(quantity) as total_items_purchased
FROM retail_sales
GROUP BY customer_id, gender, age;

CREATE INDEX idx_customer_summary_id ON customer_summary(customer_id);

-- ============================================================================
-- Product Category Summary Table
-- ============================================================================
CREATE TABLE product_summary AS
SELECT 
    product_category,
    COUNT(*) as transaction_count,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value,
    SUM(quantity) as total_units_sold,
    AVG(quantity) as avg_units_per_transaction,
    AVG(price_per_unit) as avg_price_per_unit,
    COUNT(DISTINCT customer_id) as unique_customers
FROM retail_sales
GROUP BY product_category;

CREATE INDEX idx_product_summary_category ON product_summary(product_category);

-- ============================================================================
-- Verification Queries
-- ============================================================================

-- Uncomment to verify table creation:
-- SELECT 'retail_sales' as table_name, COUNT(*) as record_count FROM retail_sales
-- UNION ALL
-- SELECT 'customer_summary', COUNT(*) FROM customer_summary
-- UNION ALL
-- SELECT 'product_summary', COUNT(*) FROM product_summary;
