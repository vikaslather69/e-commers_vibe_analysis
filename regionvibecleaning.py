import pandas as pd
import numpy as np

# 1. CSV file ko 'df' naam ke DataFrame mein load karna
# (Apni file ke exact path/naam ke hisaab se file name check kar lein)
df = pd.read_csv('regions_raw.csv')

# 2. Data load hone ke baad initial data types aur structure check karna
print("--- Initial Data Types ---")
print(df.dtypes)

# 3. 'city' column ke data ko bina badle uska datatype 'category' mein convert karna
df['city'] = df['city'].astype('category')

# 4. 'region' column ka datatype 'category' mein convert karna
df['region'] = df['region'].astype('category')

# 5. 'state' column ka datatype 'category' mein convert karna
df['state'] = df['state'].astype('category')

# 6. Conversion ke baad updated data types aur memory usage verify karna
print("\n--- Updated Data Types ---")
print(df.dtypes)

# 7. DataFrame ke pehle 5 rows dekhna
print("\n--- Sample Data (Top 5 Rows) ---")
print(df.head())





# 8. Cleaned DataFrame ko 'regions_cleaned.csv' file mein store karna
# index=False rakhna zaroori hai taaki Pandas ka default row index (0, 1, 2...) extra column bankar save na ho
df.to_csv('regions_cleaned.csv', index=False)
print("\n[SUCCESS] Cleaned data ko 'regions_cleaned.csv' mein save kar diya gaya hai.")

# --- VERIFICATION STEP ---

# 9. Saved file ko ek naye verification DataFrame ('df_verify') mein wapas load karna
df_verify = pd.read_csv('regions_cleaned.csv')

# 10. Row aur column count (shape) verify karna (20 rows, 4 columns hone chahiye)
print("\n--- Verification: Shape (Rows, Columns) ---")
print(f"Original df shape: {df.shape} | Saved file shape: {df_verify.shape}")

# 11. Check karna ki koi missing value to generate nahi hui aur data exact match kar raha hai ya nahi
print("\n--- Verification: Missing Values & Data Match ---")
print("Missing values in saved file:\n", df_verify.isnull().sum())

# 12. Saved file ke pehle 5 rows print karke visually confirm karna
print("\n--- Verification: Saved File Top 5 Rows ---")
print(df_verify.head())
