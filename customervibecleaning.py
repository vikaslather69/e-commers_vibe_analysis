import pandas as pd
import numpy as np

# 1. File ko 'df' DataFrame me load karein
df = pd.read_csv('C:/Users/jatin/OneDrive/Documents/vibe analyse/Data/customers_raw.csv')

print(f"Initial Shape: {df.shape}")  # Expected: (2010, 6)

# 2. String columns se extra whitespace hatayein (safety step)
str_cols = ['customer_id', 'customer_name', 'gender', 'customer_segment']
for col in str_cols:
    df[col] = df[col].str.strip()

# 3. Exact duplicate rows remove karein (first record ko rakhte hue)
df = df.drop_duplicates(subset=['customer_id'], keep='first').reset_index(drop=True)

# 4. Data types ko sahi format me convert karein
df['signup_date'] = pd.to_datetime(df['signup_date'], format='%Y-%m-%d', errors='raise')
df['gender'] = df['gender'].astype('category')
df['customer_segment'] = df['customer_segment'].astype('category')
df['age'] = df['age'].astype('int64')

# 5. Final Validation Checks
assert df['customer_id'].is_unique, "Error: customer_id abhi bhi unique nahi hai!"
assert df.isnull().sum().sum() == 0, "Error: Dataset me missing values hain!"

print(f"Cleaned Shape: {df.shape}")  # Expected: (2000, 6)
print("\nUpdated Data Types:")
print(df.dtypes)
print("\nFirst 5 Rows:")
print(df.head())


# --- Feature Engineering: Adding New Calculated Columns to 'df' ---

# 1. Signup Year aur Month extract karein
df['signup_year'] = df['signup_date'].dt.year
df['signup_month'] = df['signup_date'].dt.month_name()  # Month ka naam (e.g., 'January', 'February')

# 2. Weekend Signup flag banayein (Monday=0 se Sunday=6 hota hai; 5 aur 6 Saturday/Sunday hain)
df['is_weekend_signup'] = df['signup_date'].dt.dayofweek.isin([5, 6])

# 3. Age ke basis par 'age_group' buckets banayein (18 se 65 tak)
age_bins = [17, 25, 35, 50, 65]
age_labels = ['18-25 (Young Adults)', '26-35 (Early Career)', '36-50 (Mid-Career)', '51-65 (Senior)']
df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels)

# 4. Age ke basis par 'generation' categorize karein (2025 reference ke hisaab se)
# Gen Z (<=28), Millennials (29-44), Gen X (45-60), Boomers (61+)
gen_conditions = [
    (df['age'] <= 28),
    (df['age'] >= 29) & (df['age'] <= 44),
    (df['age'] >= 45) & (df['age'] <= 60),
    (df['age'] >= 61)
]
gen_choices = ['Gen Z', 'Millennials', 'Gen X', 'Boomers']
df['generation'] = pd.Series(np.select(gen_conditions, gen_choices, default='Unknown'), index=df.index).astype('category')

# 5. B2B vs B2C flag banayein ('Corporate' aur 'Small Business' ko True mark karein)
df['is_b2b'] = df['customer_segment'].isin(['Corporate', 'Small Business'])

# 6. Naye columns aur updated DataFrame ko verify karein
print(f"Updated Shape with New Features: {df.shape}")  # Expected: (2000, 12)
print("\nNew Columns Data Types:")
print(df[['signup_year', 'signup_month', 'is_weekend_signup', 'age_group', 'generation', 'is_b2b']].dtypes)
print("\nSample Output (First 5 Rows):")
print(df.head())


# --- Exporting Cleaned & Enriched DataFrame to CSV ---

# 1. Output file ka naam define karein
output_filename = 'customers_cleaned.csv'

# 2. DataFrame ko CSV file me export karein
# index=False rakhna zaroori hai taaki Pandas ka default row index (0, 1, 2...) ek extra column bankar save na ho
# encoding='utf-8' se special characters bina kisi error ke properly save hote hain
df.to_csv(output_filename, index=False, encoding='utf-8')

# 3. Verification step: Save ki gayi file ko wapas padh kar check karein ki data sahi se export hua hai ya nahi
df_check = pd.read_csv(output_filename)

print(f"Success! File '{output_filename}' successfully save ho gayi hai.")
print(f"Saved File Shape: {df_check.shape}")  # Expected: (2000, 12)
print("\nSaved File ke Columns:")
print(df_check.columns.tolist())

