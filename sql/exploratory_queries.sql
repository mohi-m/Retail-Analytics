-- ============================================================================
-- Retail Analytics - Exploratory SQL Queries
-- ============================================================================
-- Purpose: Extract key business insights and patterns from retail sales data
-- ============================================================================

-- ============================================================================
-- 1. SALES TRENDS ANALYSIS
-- ============================================================================

-- Daily sales trend
SELECT 
    date,
    COUNT(*) as transaction_count,
    SUM(total_amount) as daily_revenue,
    AVG(total_amount) as avg_transaction_value,
    SUM(quantity) as total_units_sold
FROM retail_sales
GROUP BY date
ORDER BY date;

-- Monthly sales trend
SELECT 
    year,
    month,
    month_name,
    COUNT(*) as transaction_count,
    SUM(total_amount) as monthly_revenue,
    AVG(total_amount) as avg_transaction_value,
    COUNT(DISTINCT customer_id) as unique_customers
FROM retail_sales
GROUP BY year, month, month_name
ORDER BY year, month;

-- Quarterly sales performance
SELECT 
    year,
    quarter,
    COUNT(*) as transaction_count,
    SUM(total_amount) as quarterly_revenue,
    AVG(total_amount) as avg_transaction_value,
    COUNT(DISTINCT customer_id) as unique_customers,
    COUNT(DISTINCT product_category) as categories_sold
FROM retail_sales
GROUP BY year, quarter
ORDER BY year, quarter;

-- Day of week analysis
SELECT 
    day_of_week_name,
    COUNT(*) as transaction_count,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value
FROM retail_sales
GROUP BY day_of_week, day_of_week_name
ORDER BY day_of_week;

-- ============================================================================
-- 2. PRODUCT CATEGORY ANALYSIS
-- ============================================================================

-- Top selling categories by revenue
SELECT 
    product_category,
    COUNT(*) as transaction_count,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value,
    SUM(quantity) as total_units_sold,
    ROUND(SUM(total_amount) * 100.0 / (SELECT SUM(total_amount) FROM retail_sales), 2) as revenue_percentage
FROM retail_sales
GROUP BY product_category
ORDER BY total_revenue DESC;

-- Category performance by gender
SELECT 
    product_category,
    gender,
    COUNT(*) as transaction_count,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value
FROM retail_sales
GROUP BY product_category, gender
ORDER BY product_category, total_revenue DESC;

-- Category performance over time (monthly)
SELECT 
    product_category,
    year,
    month,
    month_name,
    SUM(total_amount) as monthly_revenue,
    COUNT(*) as transaction_count
FROM retail_sales
GROUP BY product_category, year, month, month_name
ORDER BY product_category, year, month;

-- Average price per unit by category
SELECT 
    product_category,
    AVG(price_per_unit) as avg_price,
    MIN(price_per_unit) as min_price,
    MAX(price_per_unit) as max_price,
    AVG(quantity) as avg_quantity_per_transaction
FROM retail_sales
GROUP BY product_category
ORDER BY avg_price DESC;

-- ============================================================================
-- 3. CUSTOMER METRICS
-- ============================================================================

-- Customer purchase frequency distribution
SELECT 
    purchase_count,
    COUNT(*) as customer_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(DISTINCT customer_id) FROM retail_sales), 2) as percentage
FROM (
    SELECT 
        customer_id,
        COUNT(*) as purchase_count
    FROM retail_sales
    GROUP BY customer_id
)
GROUP BY purchase_count
ORDER BY purchase_count;

-- Top 20 customers by revenue
SELECT 
    customer_id,
    gender,
    age,
    COUNT(*) as total_purchases,
    SUM(total_amount) as total_spent,
    AVG(total_amount) as avg_transaction_value,
    MIN(date) as first_purchase,
    MAX(date) as last_purchase,
    COUNT(DISTINCT product_category) as categories_purchased
FROM retail_sales
GROUP BY customer_id, gender, age
ORDER BY total_spent DESC
LIMIT 20;

-- Customer lifetime value (CLV) summary
SELECT 
    CASE 
        WHEN total_spent >= 5000 THEN 'High Value (>=$5000)'
        WHEN total_spent >= 2000 THEN 'Medium Value ($2000-$4999)'
        ELSE 'Low Value (<$2000)'
    END as customer_segment,
    COUNT(*) as customer_count,
    AVG(total_spent) as avg_customer_value,
    AVG(total_purchases) as avg_purchase_frequency,
    SUM(total_spent) as segment_revenue
FROM (
    SELECT 
        customer_id,
        COUNT(*) as total_purchases,
        SUM(total_amount) as total_spent
    FROM retail_sales
    GROUP BY customer_id
)
GROUP BY customer_segment
ORDER BY avg_customer_value DESC;

-- Average order value by customer demographics
SELECT 
    CASE 
        WHEN age < 25 THEN '18-24'
        WHEN age < 35 THEN '25-34'
        WHEN age < 45 THEN '35-44'
        WHEN age < 55 THEN '45-54'
        ELSE '55+'
    END as age_group,
    gender,
    COUNT(DISTINCT customer_id) as customer_count,
    COUNT(*) as transaction_count,
    AVG(total_amount) as avg_transaction_value,
    SUM(total_amount) as total_revenue
FROM retail_sales
GROUP BY age_group, gender
ORDER BY age_group, gender;

-- ============================================================================
-- 4. DEMOGRAPHIC INSIGHTS
-- ============================================================================

-- Revenue by gender
SELECT 
    gender,
    COUNT(*) as transaction_count,
    COUNT(DISTINCT customer_id) as unique_customers,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value,
    ROUND(SUM(total_amount) * 100.0 / (SELECT SUM(total_amount) FROM retail_sales), 2) as revenue_percentage
FROM retail_sales
GROUP BY gender;

-- Age distribution and spending patterns
SELECT 
    CASE 
        WHEN age < 25 THEN '18-24'
        WHEN age < 35 THEN '25-34'
        WHEN age < 45 THEN '35-44'
        WHEN age < 55 THEN '45-54'
        ELSE '55+'
    END as age_group,
    COUNT(*) as transaction_count,
    COUNT(DISTINCT customer_id) as unique_customers,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value
FROM retail_sales
GROUP BY age_group
ORDER BY age_group;

-- Product preferences by demographics
SELECT 
    gender,
    CASE 
        WHEN age < 25 THEN '18-24'
        WHEN age < 35 THEN '25-34'
        WHEN age < 45 THEN '35-44'
        WHEN age < 55 THEN '45-54'
        ELSE '55+'
    END as age_group,
    product_category,
    COUNT(*) as purchase_count,
    SUM(total_amount) as total_spent
FROM retail_sales
GROUP BY gender, age_group, product_category
ORDER BY gender, age_group, total_spent DESC;

-- ============================================================================
-- 5. BUSINESS KPIs
-- ============================================================================

-- Overall business metrics
SELECT 
    COUNT(DISTINCT transaction_id) as total_transactions,
    COUNT(DISTINCT customer_id) as total_customers,
    SUM(total_amount) as total_revenue,
    AVG(total_amount) as avg_transaction_value,
    SUM(quantity) as total_units_sold,
    AVG(quantity) as avg_units_per_transaction,
    MIN(date) as first_transaction_date,
    MAX(date) as last_transaction_date
FROM retail_sales;

-- Customer metrics summary
SELECT 
    COUNT(DISTINCT customer_id) as total_customers,
    AVG(transactions_per_customer) as avg_transactions_per_customer,
    AVG(total_spent_per_customer) as avg_customer_lifetime_value,
    AVG(avg_transaction_value) as overall_avg_transaction_value
FROM (
    SELECT 
        customer_id,
        COUNT(*) as transactions_per_customer,
        SUM(total_amount) as total_spent_per_customer,
        AVG(total_amount) as avg_transaction_value
    FROM retail_sales
    GROUP BY customer_id
);

-- Product category contribution to revenue
SELECT 
    product_category,
    SUM(total_amount) as revenue,
    ROUND(SUM(total_amount) * 100.0 / (SELECT SUM(total_amount) FROM retail_sales), 2) as percentage_of_total,
    ROUND(SUM(SUM(total_amount)) OVER (ORDER BY SUM(total_amount) DESC) * 100.0 / 
          (SELECT SUM(total_amount) FROM retail_sales), 2) as cumulative_percentage
FROM retail_sales
GROUP BY product_category
ORDER BY revenue DESC;

-- ============================================================================
-- 6. COHORT ANALYSIS
-- ============================================================================

-- Customer cohorts by first purchase month
WITH customer_cohorts AS (
    SELECT 
        customer_id,
        DATE(MIN(date), 'start of month') as cohort_month
    FROM retail_sales
    GROUP BY customer_id
)
SELECT 
    c.cohort_month,
    COUNT(DISTINCT c.customer_id) as cohort_size,
    COUNT(DISTINCT r.transaction_id) as total_transactions,
    SUM(r.total_amount) as cohort_revenue,
    AVG(r.total_amount) as avg_transaction_value
FROM customer_cohorts c
LEFT JOIN retail_sales r ON c.customer_id = r.customer_id
GROUP BY c.cohort_month
ORDER BY c.cohort_month;

-- ============================================================================
-- 7. REPEAT CUSTOMER ANALYSIS
-- ============================================================================

-- Repeat vs one-time customers
SELECT 
    CASE 
        WHEN purchase_count = 1 THEN 'One-time Customer'
        WHEN purchase_count BETWEEN 2 AND 5 THEN 'Occasional Customer (2-5)'
        WHEN purchase_count BETWEEN 6 AND 10 THEN 'Regular Customer (6-10)'
        ELSE 'Loyal Customer (>10)'
    END as customer_type,
    COUNT(*) as customer_count,
    SUM(total_spent) as total_revenue,
    AVG(total_spent) as avg_customer_value,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(DISTINCT customer_id) FROM retail_sales), 2) as percentage_of_customers,
    ROUND(SUM(total_spent) * 100.0 / (SELECT SUM(total_amount) FROM retail_sales), 2) as percentage_of_revenue
FROM (
    SELECT 
        customer_id,
        COUNT(*) as purchase_count,
        SUM(total_amount) as total_spent
    FROM retail_sales
    GROUP BY customer_id
)
GROUP BY customer_type
ORDER BY avg_customer_value DESC;
