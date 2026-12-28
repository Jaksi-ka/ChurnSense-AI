-- ChurnSense AI: Customer Business Analytics

-- 1. Overall customer churn rate
SELECT
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned_customers,
    ROUND(AVG(Churn) * 100, 2) AS churn_rate
FROM customers;

-- 2. Churn rate by contract type
SELECT
    Contract,
    COUNT(*) AS total_customers,
    SUM(Churn) AS churned_customers,
    ROUND(AVG(Churn) * 100, 2) AS churn_rate
FROM customers
GROUP BY Contract
ORDER BY churn_rate DESC;

-- 3. Monthly revenue associated with churned customers
SELECT
    ROUND(SUM(MonthlyCharges), 2) AS monthly_revenue_lost
FROM customers
WHERE Churn = 1;

-- 4. Churn rate by internet service
SELECT
    InternetService,
    COUNT(*) AS total_customers,
    ROUND(AVG(Churn) * 100, 2) AS churn_rate
FROM customers
GROUP BY InternetService
ORDER BY churn_rate DESC;

-- 5. Customer payment method analysis
SELECT
    PaymentMethod,
    COUNT(*) AS total_customers,
    ROUND(AVG(Churn) * 100, 2) AS churn_rate
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate DESC;