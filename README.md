# Amazon Product Data Analysis (Python)

## 📌 Project Overview
This project performs data cleaning and exploratory data analysis (EDA) on a 1,465-record Amazon product dataset using Python (`Pandas` and `NumPy`). The goal is to transform raw e-commerce product listings into clean numeric fields and identify top-performing categories, customer rating patterns, and high-revenue segments.

## 🧹 Data Cleaning & Preprocessing
- **Duplicate & Schema Audit**: Checked dataset shape (`1,465` records), data types, and removed duplicate product IDs.
- **Numeric Type Conversion**: Stripped currency symbols (`₹`), commas, and percentage signs (`%`) from `discounted_price`, `actual_price`, `discount_percentage`, and `rating_count`, converting them into clean `float`/`int` types via `pd.to_numeric()`.
- **Median Imputation**: Handled missing values in numeric rating and review count columns using median imputation to avoid skew from extreme outliers.

## 📊 Key Analytical Findings
- **Top-Performing Categories**: Grouped products by main category to identify categories with the highest product volume and average customer ratings.
- **Highest-Rated & Most-Reviewed Products**: Filtered products with substantial review counts to rank top-rated items without small-sample bias, alongside the highest-reviewed products overall.
- **Top Revenue-Generating Segments**: Calculated estimated segment revenue (`discounted_price * rating_count`) and segmented products into price bands (`Budget`, `Mid-Range`, `Premium`) using NumPy to pinpoint primary revenue drivers.

## 🛠️ Tech Stack
- **Language**: Python
- **Libraries**: Pandas, NumPy
