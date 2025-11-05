-- ============================================================================
-- RFM Analysis - Recency, Frequency, Monetary
-- ============================================================================
-- Purpose: Calculate RFM scores for customer segmentation
-- RFM Model helps identify:
--   - Best customers (high F, high M, low R)
--   - At-risk customers (high F, high M, high R)
--   - New customers (low F, low M, low R)
-- ============================================================================

-- ============================================================================
-- 1. Calculate RFM Metrics for Each Customer
-- ============================================================================

-- Get the reference date (latest transaction date in the dataset)
-- Note: In production, you might use CURRENT_DATE
CREATE TEMP VIEW reference_date AS
SELECT MAX(date) as ref_date FROM retail_sales;

-- Calculate raw RFM values
CREATE TEMP VIEW rfm_raw AS
SELECT 
    customer_id,
    gender,
    age,
    -- Recency: Days since last purchase (lower is better)
    CAST(JULIANDAY((SELECT ref_date FROM reference_date)) - JULIANDAY(MAX(date)) AS INTEGER) as recency_days,
    
    -- Frequency: Number of purchases (higher is better)
    COUNT(*) as frequency,
    
    -- Monetary: Total amount spent (higher is better)
    SUM(total_amount) as monetary,
    
    -- Additional metrics
    AVG(total_amount) as avg_transaction_value,
    MIN(date) as first_purchase_date,
    MAX(date) as last_purchase_date,
    COUNT(DISTINCT product_category) as categories_purchased,
    SUM(quantity) as total_items_purchased
FROM retail_sales
GROUP BY customer_id, gender, age;

-- ============================================================================
-- 2. Calculate RFM Scores (1-5 scale)
-- ============================================================================

-- Calculate quintiles and assign scores
CREATE TEMP VIEW rfm_scores AS
SELECT 
    *,
    -- Recency Score: Lower days = Higher score (5 is best)
    CASE 
        WHEN recency_days <= (SELECT CAST(recency_days AS INTEGER) FROM rfm_raw ORDER BY recency_days LIMIT 1 OFFSET (SELECT COUNT(*)/5 FROM rfm_raw)) THEN 5
        WHEN recency_days <= (SELECT CAST(recency_days AS INTEGER) FROM rfm_raw ORDER BY recency_days LIMIT 1 OFFSET (SELECT COUNT(*)*2/5 FROM rfm_raw)) THEN 4
        WHEN recency_days <= (SELECT CAST(recency_days AS INTEGER) FROM rfm_raw ORDER BY recency_days LIMIT 1 OFFSET (SELECT COUNT(*)*3/5 FROM rfm_raw)) THEN 3
        WHEN recency_days <= (SELECT CAST(recency_days AS INTEGER) FROM rfm_raw ORDER BY recency_days LIMIT 1 OFFSET (SELECT COUNT(*)*4/5 FROM rfm_raw)) THEN 2
        ELSE 1
    END as recency_score,
    
    -- Frequency Score: Higher frequency = Higher score (5 is best)
    CASE 
        WHEN frequency >= (SELECT frequency FROM rfm_raw ORDER BY frequency DESC LIMIT 1 OFFSET (SELECT COUNT(*)/5 FROM rfm_raw)) THEN 5
        WHEN frequency >= (SELECT frequency FROM rfm_raw ORDER BY frequency DESC LIMIT 1 OFFSET (SELECT COUNT(*)*2/5 FROM rfm_raw)) THEN 4
        WHEN frequency >= (SELECT frequency FROM rfm_raw ORDER BY frequency DESC LIMIT 1 OFFSET (SELECT COUNT(*)*3/5 FROM rfm_raw)) THEN 3
        WHEN frequency >= (SELECT frequency FROM rfm_raw ORDER BY frequency DESC LIMIT 1 OFFSET (SELECT COUNT(*)*4/5 FROM rfm_raw)) THEN 2
        ELSE 1
    END as frequency_score,
    
    -- Monetary Score: Higher monetary = Higher score (5 is best)
    CASE 
        WHEN monetary >= (SELECT monetary FROM rfm_raw ORDER BY monetary DESC LIMIT 1 OFFSET (SELECT COUNT(*)/5 FROM rfm_raw)) THEN 5
        WHEN monetary >= (SELECT monetary FROM rfm_raw ORDER BY monetary DESC LIMIT 1 OFFSET (SELECT COUNT(*)*2/5 FROM rfm_raw)) THEN 4
        WHEN monetary >= (SELECT monetary FROM rfm_raw ORDER BY monetary DESC LIMIT 1 OFFSET (SELECT COUNT(*)*3/5 FROM rfm_raw)) THEN 3
        WHEN monetary >= (SELECT monetary FROM rfm_raw ORDER BY monetary DESC LIMIT 1 OFFSET (SELECT COUNT(*)*4/5 FROM rfm_raw)) THEN 2
        ELSE 1
    END as monetary_score
FROM rfm_raw;

-- ============================================================================
-- 3. Create RFM Segments with Business Labels
-- ============================================================================

CREATE TEMP VIEW rfm_segments AS
SELECT 
    *,
    (recency_score || frequency_score || monetary_score) as rfm_code,
    (recency_score + frequency_score + monetary_score) as rfm_total_score,
    
    -- Segment classification based on RFM scores
    CASE
        -- Champions: Best customers, bought recently, buy often and spend the most
        WHEN recency_score >= 4 AND frequency_score >= 4 AND monetary_score >= 4 THEN 'Champions'
        
        -- Loyal Customers: Spend good money, frequently. Responsive to promotions
        WHEN recency_score >= 3 AND frequency_score >= 4 AND monetary_score >= 3 THEN 'Loyal Customers'
        
        -- Potential Loyalists: Recent customers with average frequency
        WHEN recency_score >= 4 AND frequency_score BETWEEN 2 AND 3 AND monetary_score >= 3 THEN 'Potential Loyalists'
        
        -- Recent Customers: Bought recently but not often
        WHEN recency_score >= 4 AND frequency_score <= 2 THEN 'Recent Customers'
        
        -- Promising: Recent shoppers, but haven't spent much
        WHEN recency_score >= 3 AND frequency_score <= 2 AND monetary_score <= 2 THEN 'Promising'
        
        -- Need Attention: Above average recency, frequency and monetary values
        WHEN recency_score >= 3 AND frequency_score >= 3 AND monetary_score >= 3 THEN 'Need Attention'
        
        -- About to Sleep: Below average recency. Need to bring them back
        WHEN recency_score BETWEEN 2 AND 3 AND frequency_score BETWEEN 2 AND 3 THEN 'About to Sleep'
        
        -- At Risk: Spent big money, purchased often but long time ago
        WHEN recency_score <= 2 AND frequency_score >= 3 AND monetary_score >= 3 THEN 'At Risk'
        
        -- Cannot Lose Them: Made big purchases and often, but haven't returned for a long time
        WHEN recency_score <= 1 AND frequency_score >= 4 AND monetary_score >= 4 THEN 'Cannot Lose Them'
        
        -- Hibernating: Last purchase was long ago, low spenders
        WHEN recency_score <= 2 AND frequency_score <= 2 AND monetary_score <= 2 THEN 'Hibernating'
        
        -- Lost: Lowest recency, frequency and monetary scores
        WHEN recency_score <= 1 AND frequency_score <= 2 THEN 'Lost'
        
        ELSE 'Other'
    END as customer_segment
FROM rfm_scores;

-- ============================================================================
-- 4. RFM Summary Statistics
-- ============================================================================

-- Overall RFM statistics
SELECT 
    'Recency (days)' as metric,
    ROUND(AVG(recency_days), 2) as average,
    MIN(recency_days) as minimum,
    MAX(recency_days) as maximum,
    ROUND(AVG(recency_score), 2) as avg_score
FROM rfm_segments
UNION ALL
SELECT 
    'Frequency (transactions)',
    ROUND(AVG(frequency), 2),
    MIN(frequency),
    MAX(frequency),
    ROUND(AVG(frequency_score), 2)
FROM rfm_segments
UNION ALL
SELECT 
    'Monetary (total spent)',
    ROUND(AVG(monetary), 2),
    ROUND(MIN(monetary), 2),
    ROUND(MAX(monetary), 2),
    ROUND(AVG(monetary_score), 2)
FROM rfm_segments;

-- ============================================================================
-- 5. Customer Segment Distribution
-- ============================================================================

SELECT 
    customer_segment,
    COUNT(*) as customer_count,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM rfm_segments), 2) as percentage_of_customers,
    ROUND(AVG(recency_days), 1) as avg_recency_days,
    ROUND(AVG(frequency), 1) as avg_frequency,
    ROUND(AVG(monetary), 2) as avg_monetary,
    ROUND(SUM(monetary), 2) as total_revenue,
    ROUND(SUM(monetary) * 100.0 / (SELECT SUM(monetary) FROM rfm_segments), 2) as percentage_of_revenue,
    ROUND(AVG(rfm_total_score), 2) as avg_rfm_score
FROM rfm_segments
GROUP BY customer_segment
ORDER BY total_revenue DESC;

-- ============================================================================
-- 6. Top Customers by Segment
-- ============================================================================

-- Top 10 Champions
SELECT 
    'Champions' as segment,
    customer_id,
    gender,
    age,
    recency_days,
    frequency,
    ROUND(monetary, 2) as monetary,
    rfm_code,
    rfm_total_score
FROM rfm_segments
WHERE customer_segment = 'Champions'
ORDER BY rfm_total_score DESC, monetary DESC
LIMIT 10;

-- At Risk customers who need immediate attention
SELECT 
    customer_segment,
    customer_id,
    gender,
    age,
    recency_days,
    frequency,
    ROUND(monetary, 2) as monetary,
    rfm_code,
    CAST(JULIANDAY((SELECT ref_date FROM reference_date)) - JULIANDAY(last_purchase_date) AS INTEGER) as days_since_last_purchase
FROM rfm_segments
WHERE customer_segment IN ('At Risk', 'Cannot Lose Them', 'About to Sleep')
ORDER BY monetary DESC, frequency DESC
LIMIT 20;

-- ============================================================================
-- 7. RFM Score Distribution
-- ============================================================================

-- Distribution of RFM scores
SELECT 
    recency_score,
    frequency_score,
    monetary_score,
    COUNT(*) as customer_count,
    ROUND(AVG(monetary), 2) as avg_revenue,
    ROUND(SUM(monetary), 2) as total_revenue
FROM rfm_segments
GROUP BY recency_score, frequency_score, monetary_score
ORDER BY recency_score DESC, frequency_score DESC, monetary_score DESC;

-- ============================================================================
-- 8. Demographic Insights by Segment
-- ============================================================================

-- Gender distribution by segment
SELECT 
    customer_segment,
    gender,
    COUNT(*) as customer_count,
    ROUND(AVG(monetary), 2) as avg_monetary,
    ROUND(AVG(frequency), 1) as avg_frequency
FROM rfm_segments
GROUP BY customer_segment, gender
ORDER BY customer_segment, customer_count DESC;

-- Age group distribution by segment
SELECT 
    customer_segment,
    CASE 
        WHEN age < 25 THEN '18-24'
        WHEN age < 35 THEN '25-34'
        WHEN age < 45 THEN '35-44'
        WHEN age < 55 THEN '45-54'
        ELSE '55+'
    END as age_group,
    COUNT(*) as customer_count,
    ROUND(AVG(monetary), 2) as avg_monetary,
    ROUND(AVG(frequency), 1) as avg_frequency
FROM rfm_segments
GROUP BY customer_segment, age_group
ORDER BY customer_segment, age_group;

-- ============================================================================
-- 9. Create Permanent RFM Table for Analysis
-- ============================================================================

-- Drop existing table if it exists
DROP TABLE IF EXISTS customer_rfm;

-- Create permanent RFM table
CREATE TABLE customer_rfm AS
SELECT * FROM rfm_segments;

-- Create indexes for performance
CREATE INDEX idx_rfm_customer ON customer_rfm(customer_id);
CREATE INDEX idx_rfm_segment ON customer_rfm(customer_segment);
CREATE INDEX idx_rfm_scores ON customer_rfm(recency_score, frequency_score, monetary_score);

-- ============================================================================
-- 10. Strategic Recommendations by Segment
-- ============================================================================

-- Segment recommendations
SELECT 
    customer_segment,
    COUNT(*) as customer_count,
    ROUND(SUM(monetary), 2) as total_value,
    CASE 
        WHEN customer_segment = 'Champions' THEN 'Reward them. They can be early adopters of new products. Suggest higher value products.'
        WHEN customer_segment = 'Loyal Customers' THEN 'Upsell higher value products. Ask for reviews. Engage them.'
        WHEN customer_segment = 'Potential Loyalists' THEN 'Offer membership/loyalty program. Recommend other products.'
        WHEN customer_segment = 'Recent Customers' THEN 'Provide on-boarding support. Start building relationship. Offer discounts on next purchase.'
        WHEN customer_segment = 'Promising' THEN 'Create brand awareness. Offer free trials.'
        WHEN customer_segment = 'Need Attention' THEN 'Make limited time offers. Recommend based on past purchases. Reactivate them.'
        WHEN customer_segment = 'About to Sleep' THEN 'Share valuable resources. Recommend popular products. Offer renewals at discount.'
        WHEN customer_segment = 'At Risk' THEN 'Send personalized emails. Offer renewals. Provide helpful resources.'
        WHEN customer_segment = 'Cannot Lose Them' THEN 'Win them back via renewals or newer products. Survey them. Offer high discounts.'
        WHEN customer_segment = 'Hibernating' THEN 'Offer other relevant products. Recreate brand value.'
        WHEN customer_segment = 'Lost' THEN 'Revive interest with reach out campaign. Ignore if not responsive.'
        ELSE 'Further analysis needed'
    END as recommended_strategy
FROM rfm_segments
GROUP BY customer_segment
ORDER BY total_value DESC;

-- ============================================================================
-- Verification Query
-- ============================================================================

SELECT 
    'Total Customers in RFM Analysis' as metric,
    COUNT(*) as count
FROM customer_rfm
UNION ALL
SELECT 
    'Total Segments Identified',
    COUNT(DISTINCT customer_segment)
FROM customer_rfm;
