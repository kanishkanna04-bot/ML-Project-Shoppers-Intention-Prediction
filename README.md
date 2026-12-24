# ML-Project-Shoppers-Intention-Prediction

# Online Shoppers Purchasing Intention Prediction

An end-to-end machine learning classification pipeline built in Python and Google Colab to predict whether an e-commerce browsing session will result in a purchase (`Revenue = 1`) using the **UCI Online Shoppers Purchasing Intention Dataset (ID: 468)**.

---

## Project Overview

E-commerce clickstream data is heavily imbalanced—only **15.6%** (`1,908` of `12,205` deduplicated sessions) end in a purchase—and exhibits severe right-skewness across page duration and page-value features. This project builds a leak-free `scikit-learn` pipeline combining domain feature engineering, log-scaling, hyperparameter tuning, and precision-recall threshold optimization to accurately identify high-intent buyers.

---

## Dataset Summary

* **Source:** [UCI Machine Learning Repository — Online Shoppers Purchasing Intention (ID: 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
* **Cleaned Shape:** `12,205` rows × `18` original features (`125` duplicate rows removed)
* **Target Variable:** `revenue` (`0` = No Purchase [84.4%], `1` = Purchase [15.6%])
* **Key Features:**
  * *Behavioral Metrics:* `administrative`, `informational`, `product_related` (page counts & durations), `bounce_rates`, `exit_rates`, `page_values`
  * *Session & Temporal Context:* `month`, `special_day`, `visitor_type`, `weekend`, `operating_systems`, `browser`, `region`, `traffic_type`

---

## Methodology & Workflow

1. **Data Processing:**
   * Removed exact duplicate records (`12,330` $\rightarrow$ `12,205` rows), standardized categorical labels (`June` $\rightarrow$ `Jun`), converted boolean flags to binary integers, and inspected IQR outliers.
   * Constructed a `ColumnTransformer` applying `np.log1p` + `StandardScaler` to right-skewed continuous features, `StandardScaler` to bounded rate features, and `OneHotEncoder` to categorical/nominal ID features.
2. **Exploratory Data Analysis (EDA):**
   * Identified `page_values` ($r = 0.49$) as the strongest positive predictor of conversion and `exit_rates` ($r = -0.20$) / `bounce_rates` ($r = -0.15$) as primary drop-off indicators.
   * Highlighted strong multicollinearity between `bounce_rates` and `exit_rates` ($r = 0.90$) as well as `product_related` and `product_related_duration` ($r = 0.86$), alongside seasonal conversion spikes in **November**.
3. **Feature Engineering:**
   * Added `total_pages`, `total_duration`, `avg_product_duration`, and `has_page_value
