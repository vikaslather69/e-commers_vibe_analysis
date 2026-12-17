import pandas as pd
import numpy as np

# 1. Data Loading: CSV file ko 'df' naam ke DataFrame me load karna
df = pd.read_csv("products_raw.csv")

# 2. Whitespace Trim & Case Standardization
# 'category' column ke aage-piche ke extra spaces hatana aur Title Case me convert karna
df["category"] = df["category"].str.strip().str.title()

# 3. Category Re-mapping
# Har valid sub_category ke liye uski sahi parent category ki lookup dictionary banana
sub_to_cat_map = {
    "Mobiles": "Electronics",
    "Laptops": "Electronics",
    "Accessories": "Electronics",
    "Stationery": "Office Supplies",
    "Paper": "Office Supplies",
    "Printers": "Office Supplies",
    "Men": "Clothing",
    "Women": "Clothing",
    "Kids": "Clothing",
    "Tables": "Furniture",
    "Chairs": "Furniture",
    "Storage": "Furniture",
    "Appliances": "Home & Kitchen",
    "Cookware": "Home & Kitchen",
    "Decor": "Home & Kitchen",
}

# sub_category ke basis par sahi category map karna
# np.where ya .map() se sirf wahi values update hongi jo dictionary me match karti hain
df["category"] = df["sub_category"].map(sub_to_cat_map).fillna(df["category"])

# Verification: Cleaning ke baad unique categories aur mapping check karna
print("Unique Categories after cleaning:", df["category"].unique())
print("\nCategory vs Sub-Category Cross-Tab:")
print(pd.crosstab(df["category"], df["sub_category"]))





# --- Pichle code ke aage se continue (jahan 'df' clean aur verify ho chuka tha) ---

# 1. Profitability & Margin Metrics
# Unit profit calculate karna aur 2 decimal places tak round karna
df["profit"] = (df["selling_price"] - df["cost"]).round(2)

# Profit Margin % aur Markup % calculate karna
df["profit_margin_pct"] = ((df["profit"] / df["selling_price"]) * 100).round(2)
df["markup_pct"] = ((df["profit"] / df["cost"]) * 100).round(2)

# 2. Price Tier Segmentation (np.select ka use karke multiple conditions lagana)
price_conditions = [
    df["selling_price"] <= 200,
    (df["selling_price"] > 200) & (df["selling_price"] <= 500),
    (df["selling_price"] > 500) & (df["selling_price"] <= 1000),
    df["selling_price"] > 1000,
]
price_labels = ["Budget", "Mid-Range", "Premium", "Luxury"]
df["price_tier"] = np.select(price_conditions, price_labels, default="Unknown")

# 3. Margin Tier Segmentation
margin_conditions = [
    df["profit_margin_pct"] < 15,
    (df["profit_margin_pct"] >= 15) & (df["profit_margin_pct"] <= 35),
    df["profit_margin_pct"] > 35,
]
margin_labels = ["Low Margin", "Healthy Margin", "High Margin"]
df["margin_tier"] = np.select(margin_conditions, margin_labels, default="Unknown")

# 4. Category & Sub-Category Benchmarking
# Har category ka average selling price nikal kar har row ke samne map karna
df["category_avg_price"] = (
    df.groupby("category")["selling_price"].transform("mean").round(2)
)

# Product ka selling price uski category ke average price se kitna upar (+) ya niche (-) hai
df["price_vs_category_avg"] = (
    df["selling_price"] - df["category_avg_price"]
).round(2)

# Har sub_category ka average margin nikal kar product ke margin se difference nikalna
subcat_avg_margin = df.groupby("sub_category")["profit_margin_pct"].transform(
    "mean"
)
df["subcat_margin_diff"] = (df["profit_margin_pct"] - subcat_avg_margin).round(2)

# 5. Discount & Pricing Simulation
# Breakeven (no-loss) point tak maximum safe discount % (jo mathematically profit_margin_pct ke barabar hota hai)
df["max_safe_discount_pct"] = (
    ((df["selling_price"] - df["cost"]) / df["selling_price"]) * 100
).round(2)

# --- 6. Data Integrity & Verification Checks ---
print(f"Total Rows & Columns: {df.shape}")  # Output (100, 16) aana chahiye
print("\nMissing (NaN) values check:\n", df.isnull().sum())
print(
    "\nUnknown tier check:",
    (df["price_tier"] == "Unknown").sum(),
    (df["margin_tier"] == "Unknown").sum(),
)
print(
    "\nInfinite values check:",
    np.isinf(df.select_dtypes(include=np.number)).sum().sum(),
)
print("\nSample Data (First 5 rows):\n", df.head())






# --- Pichle code ke aage se continue (jahan verification checks complete hue the) ---

# 1. File Export: Cleaned DataFrame 'df' ko CSV file me save karna
# index=False rakhna zaroori hai taaki Pandas ka extra row index (0, 1, 2...) CSV me column bankar save na ho
# encoding='utf-8' se special characters aur text formatting safe rehti hai
output_filename = "products_cleaned.csv"
df.to_csv(output_filename, index=False, encoding="utf-8")


