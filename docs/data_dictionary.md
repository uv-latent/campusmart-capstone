# Data Dictionary (selected fields)

## `customers`

| Field | Type | Meaning |
|---|---|---|
| customer_id | string | Unique customer key |
| age | int | Student age, imputed if missing/invalid |
| campus_zone | category | North, South, East, West |
| city | category | Campus city |
| plan_tier | ordinal | Basic < Standard < Premium |
| preferred_category | category | Favourite product category |
| signup_date | date | Enrollment date |
| email_domain | string | Derived from email |
| campus_region | string | Derived from campus_zone |

## `orders`

| Field | Type | Meaning |
|---|---|---|
| order_id | string | Unique order key |
| customer_id | string | Foreign key to customers |
| order_date | date | Transaction date |
| category | category | Product category |
| unit_price / quantity / discount_pct | numeric | Line pricing inputs |
| line_total / net_revenue | numeric | Derived value, return-adjusted revenue |
| rating | int | Customer rating 1–5 |
| review_text | text | Short synthetic review |
| returned_flag | int | 1 if the item was returned |
| *_iqr_outlier / *_is_outlier | int | Outlier flags from Session 8 |

## `daily_traffic`

| Field | Type | Meaning |
|---|---|---|
| date | date | Daily observation |
| visitors | int | Store visits |
| marketing_spend | float | Spend on the day |
| campaign_flag | int | 1 on campaign days |
| exam_period_flag / weekend_flag | int | Seasonality indicators |
| orders / revenue | numeric | Daily commercial outcome |
| revenue_capped | float | Winsorized revenue for robust charts |

## `customer_features`

One row per customer. Numeric features cover pre-cutoff order behaviour, spend transforms, recency, signup datetime parts, text counts and traffic lag/rolling context. Categorical features are handled by `ColumnTransformer`. The label is `is_high_value_next_30d`; `future_order_flag` is retained in the feature file only as a documented leakage audit example and is never passed to the model.
