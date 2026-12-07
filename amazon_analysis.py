import pandas as pd
import numpy as np

# 1. Load the 1,465-record Amazon Dataset
df = pd.read_csv("amazon_products.csv")
print("Initial Dataset Shape:", df.shape)  # Expected: (1465, columns)

# Remove duplicate product entries if present
df = df.drop_duplicates(subset=["product_id"])

# 2. Clean & Convert Price, Discount, Rating & Review Count to Numeric
price_cols = ["discounted_price", "actual_price"]
for col in price_cols:
    df[col] = df[col].astype(str).str.replace("₹", "").str.replace(",", "")
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["discount_percentage"] = (
    df["discount_percentage"].astype(str).str.replace("%", "")
)
df["discount_percentage"] = pd.to_numeric(df["discount_percentage"], errors="coerce")

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

df["rating_count"] = (
    df["rating_count"].astype(str).str.replace(",", "")
)
df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")

# 3. Handle Missing Values via Median Imputation
numeric_cols = ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Extract primary category from pipe-separated category string
df["main_category"] = df["category"].astype(str).str.split("|").str[0]

# 4. Feature Engineering: Revenue Proxy & Price Segments (NumPy)
df["estimated_revenue"] = df["discounted_price"] * df["rating_count"]

conditions = [
    df["discounted_price"] < 500,
    (df["discounted_price"] >= 500) & (df["discounted_price"] <= 2000),
    df["discounted_price"] > 2000
]
segments = ["Budget (<500)", "Mid-Range (500-2000)", "Premium (>2000)"]
df["price_segment"] = np.select(conditions, segments, default="Mid-Range (500-2000)")

# 5. Business Analysis & Insights
# A. Top-Performing Categories (by product count & average rating)
top_categories = (
    df.groupby("main_category")
    .agg(
        total_products=("product_id", "count"),
        avg_rating=("rating", "mean"),
        avg_discount=("discount_percentage", "mean")
    )
    .sort_values(by="total_products", ascending=False)
)
print("\nTop-Performing Categories:\n", top_categories.head(5))

# B. Highest-Rated Products (with at least 1,000 reviews to avoid bias)
highest_rated = (
    df[df["rating_count"] >= 1000]
    .sort_values(by=["rating", "rating_count"], ascending=False)
    [["product_name", "main_category", "rating", "rating_count", "discounted_price"]]
    .head(5)
)
print("\nHighest-Rated Products (1000+ reviews):\n", highest_rated)

# C. Most-Reviewed Products
most_reviewed = (
    df.sort_values(by="rating_count", ascending=False)
    [["product_name", "main_category", "rating_count", "rating"]]
    .head(5)
)
print("\nMost-Reviewed Products:\n", most_reviewed)

# D. Top Revenue-Generating Segments
revenue_by_segment = (
    df.groupby("price_segment")["estimated_revenue"]
    .sum()
    .sort_values(ascending=False)
)
print("\nRevenue by Price Segment:\n", revenue_by_segment)

revenue_by_category = (
    df.groupby("main_category")["estimated_revenue"]
    .sum()
    .sort_values(ascending=False)
)
print("\nTop Revenue-Generating Categories:\n", revenue_by_category.head(5))
