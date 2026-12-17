import numpy as np
import pandas as pd

# 1. CSV ko df mein load karo. IDs ko text rakho taaki unka format preserve ho.
# keep_default_na=False se blank cells empty strings ke roop mein aate hain.
csv_path = "orders_raw.csv"
id_columns = ["order_id", "customer_id", "product_id", "region_id"]

df = pd.read_csv(
    csv_path,
    dtype={column: "string" for column in id_columns},
    keep_default_na=False,
)

# Verification ke liye original data ki copy memory mein rakho.
raw_df = df.copy()
removed = {}

# 2. Sabhi columns same hon to pehli row rakho aur extra copies hatao.
before = len(df)
df = df.drop_duplicates(keep="first")
removed["Exact duplicates"] = before - len(df)

# 3. Bachi hui rows mein order_id repeat ho to pehla record rakho.
before = len(df)
df = df.drop_duplicates(subset="order_id", keep="first")
removed["Repeated order_id"] = before - len(df)

# 4. Blank ya sirf spaces wale customer_id ki rows hatao.
before = len(df)
df = df.loc[df["customer_id"].str.strip().ne("")]
removed["Blank customer_id"] = before - len(df)

# 5. Blank ya sirf spaces wale product_id ki rows hatao.
before = len(df)
df = df.loc[df["product_id"].str.strip().ne("")].copy()
removed["Blank product_id"] = before - len(df)

# 6. Original negative quantity ki positive value integer return column mein rakho.
# Example: quantity -3 → return 3. Quantity 3 ya 0 → return 0.
df["return"] = np.where(df["quantity"].lt(0), -df["quantity"], 0).astype("int64")

# 7. Returned units record karne ke baad negative quantity ko zero karo.
df.loc[df["quantity"].lt(0), "quantity"] = 0

# 8. Fraction ko numeric percentage mein badlo. Example: 0.15 → 15.0.
# Agar converted value 100 se upar ho to original value change karne se pehle error do.
discount_pct = df["discount"] * 100
if not discount_pct.le(100).all():
    raise ValueError("Discount percentage exceeds 100 or could not be validated.")

df["discount"] = discount_pct

# 9. Sirf un rows ko hatao jahan order_date exactly "not_a_date" hai.
before = len(df)
df = df.loc[df["order_date"].ne("not_a_date")].copy()
removed["Invalid order_date"] = before - len(df)

# 10. Verification

# Row counts, column structure, primary key aur required fields check karo.
assert len(df) == len(raw_df) - sum(removed.values())
assert df.columns.tolist() == [*raw_df.columns, "return"]
assert df.index.is_unique
assert df["order_id"].is_unique
assert df["customer_id"].str.strip().ne("").all()
assert df["product_id"].str.strip().ne("").all()
assert df["order_date"].ne("not_a_date").all()

# Original CSV se independently verify karo ki sahi rows retain hui hain.
expected_rows = (
    ~raw_df["order_id"].duplicated(keep="first")
    & raw_df["customer_id"].str.strip().ne("")
    & raw_df["product_id"].str.strip().ne("")
    & raw_df["order_date"].ne("not_a_date")
)
pd.testing.assert_index_equal(df.index, raw_df.index[expected_rows])

# Quantity aur return verify karo. Dono nonnegative hone chahiye.
# Har row ki original quantity dobara milni chahiye: quantity - return.
source_rows = raw_df.loc[df.index]
assert pd.api.types.is_integer_dtype(df["return"])
assert df["return"].ge(0).all() and df["quantity"].ge(0).all()
assert (df["quantity"].eq(0) | df["return"].eq(0)).all()
np.testing.assert_array_equal(
    df["quantity"] - df["return"],
    source_rows["quantity"],
)

# Verify karo ki percentage ko 100 se divide karne par original fraction milta hai.
np.testing.assert_allclose(
    df["discount"] / 100,
    source_rows["discount"],
    rtol=0,
    atol=1e-12,
)
assert df["discount"].le(100).all()

# Retained rows ke baaki original columns ko source se exact compare karo.
unchanged_columns = raw_df.columns.drop(["quantity", "discount"])
pd.testing.assert_frame_equal(df[unchanged_columns], source_rows[unchanged_columns])

print("Verification passed.")
for reason, count in removed.items():
    print(f"{reason}: {count:,} rows removed")

print(f"Final shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Orders with returns: {df['return'].gt(0).sum():,}")
print(f"Total returned units: {df['return'].sum():,}")
print(f"Maximum discount: {df['discount'].max():g}%")


print(df.shape)






# Verification ke liye existing 11 columns aur original row index ki copy rakhein.
# Ye copy memory mein rahegi.
before_add = df.copy(deep=True)

new_columns = [
    "order_month", "order_weekday", "transaction_type", "net_units",
    "return_amount", "unit_selling_price", "unit_cost",
    "pre_discount_sales_amount", "discount_amount", "profit_margin_pct",
    "is_loss_making_sale", "customer_cohort_month",
    "months_since_first_purchase", "days_since_previous_purchase"
]

# Agar cell dobara run ho, to existing calculated columns overwrite na hon.
already_present = df.columns.intersection(new_columns)
if len(already_present) > 0:
    raise ValueError(f"Ye columns df mein pehle se hain: {already_present.tolist()}")

# Date calculations ke liye temporary Series banaayein.
# Isse original order_date column ka data type aur values preserve rahenge.
order_day = pd.to_datetime(df["order_date"], errors="raise").dt.normalize()

# Cleaned data mein sale ki quantity positive aur return ki return units positive hain.
is_sale = df["quantity"].gt(0)
is_return = df["return"].gt(0)

# Har row exactly ek category mein honi chahiye.
if not (is_sale ^ is_return).all():
    raise ValueError("Kuch rows mein quantity aur return se transaction type clear nahi hai.")

# 1–2. Year-month aur weekday nikalein.
df["order_month"] = order_day.dt.to_period("M")
df["order_weekday"] = order_day.dt.day_name()

# 3–5. Transaction type, signed units aur positive return amount.
df["transaction_type"] = np.where(is_return, "Return", "Sale")
df["net_units"] = df["quantity"] - df["return"]
df["return_amount"] = df["sales_amount"].abs().where(is_return, 0.0)

# 6–7. Per-unit calculations sirf sale rows ke liye hain.
# Return par denominator blank rahega, isliye zero se division nahi hoga.
sale_quantity = df["quantity"].where(is_sale)
df["unit_selling_price"] = df["sales_amount"] / sale_quantity
df["unit_cost"] = df["cost_amount"] / sale_quantity

# 8. Cleaned discount mein 5 ka matlab 5% hai.
# 5% discount par remaining fraction 0.95 hoga.
# Return ya 100% discount par pre-discount amount blank rakhein.
remaining_fraction = 1 - df["discount"] / 100
valid_pre_discount = is_sale & remaining_fraction.ne(0)

df["pre_discount_sales_amount"] = (
    df["sales_amount"] / remaining_fraction.where(valid_pre_discount)
)

# 9. Pre-discount amount blank ho to discount_amount bhi blank rahega.
df["discount_amount"] = df["pre_discount_sales_amount"] - df["sales_amount"]

# 10. Margin sirf un sale rows par nikaalein jinki sales_amount positive hai.
positive_sale_amount = df["sales_amount"].where(is_sale & df["sales_amount"].gt(0))
df["profit_margin_pct"] = 100 * df["profit"] / positive_sale_amount

# 11. Loss-making sale = 1. Baaki sales aur saare returns = 0.
df["is_loss_making_sale"] = (is_sale & df["profit"].lt(0)).astype("int64")

# 12. Har customer ki pehli observed SALE date nikalein.
# transform("min") us customer ki sabhi rows ko uski pehli sale date deta hai.
first_sale_day = order_day.where(is_sale).groupby(df["customer_id"]).transform("min")
df["customer_cohort_month"] = first_sale_day.dt.to_period("M")

# 13. Calendar months ka difference nikalein. December se January ka gap 1 hoga.
# Return rows blank rahengi. Nullable Int64 se baaki values integers rahengi.
month_gap = (
    (order_day.dt.year - first_sale_day.dt.year) * 12
    + order_day.dt.month - first_sale_day.dt.month
)
df["months_since_first_purchase"] = month_gap.where(is_sale).astype("Int64")

# 14. Har customer ke distinct purchase days ki temporary table banaayein.
# Ek hi din ke multiple orders ko ek purchase day maana gaya hai.
purchase_days = (
    pd.DataFrame({
        "customer_id": df.loc[is_sale, "customer_id"],
        "purchase_day": order_day.loc[is_sale]
    })
    .drop_duplicates()
    .sort_values(["customer_id", "purchase_day"])
)

# Sorted dates ka difference pichhli ALAG purchase date se gap deta hai.
purchase_days["gap_days"] = (
    purchase_days.groupby("customer_id")["purchase_day"].diff().dt.days
)

# Customer aur date ke pair se gap ko original sale rows par waapas lagaayein.
# Is tareeke se df ka row order aur index preserve rehta hai.
gap_lookup = purchase_days.set_index(["customer_id", "purchase_day"])["gap_days"]
sale_keys = pd.MultiIndex.from_arrays(
    [df.loc[is_sale, "customer_id"], order_day.loc[is_sale]],
    names=["customer_id", "purchase_day"]
)

days_since = pd.Series(pd.NA, index=df.index, dtype="Int64")
days_since.loc[is_sale] = pd.array(
    gap_lookup.reindex(sale_keys).to_numpy(), dtype="Int64"
)
df["days_since_previous_purchase"] = days_since







# A. Original rows, index, values, column order aur data types compare karein.
pd.testing.assert_frame_equal(df[before_add.columns], before_add)
assert df.columns.tolist() == before_add.columns.tolist() + new_columns
assert df.shape == (24895, 25), f"Unexpected shape: {df.shape}"

# B. Date, transaction type, net units aur return amount verify karein.
assert df["order_month"].astype(str).eq(order_day.dt.strftime("%Y-%m")).all()
assert df["order_weekday"].eq(order_day.dt.day_name()).all()
assert df["transaction_type"].eq("Sale").equals(is_sale)
assert df["transaction_type"].eq("Return").equals(is_return)
assert df["net_units"].eq(before_add["quantity"] - before_add["return"]).all()
assert df.loc[is_sale, "return_amount"].eq(0).all()
assert df.loc[is_return, "return_amount"].eq(
    before_add.loc[is_return, "sales_amount"].abs()
).all()

# C. Per-unit figures ko quantity se multiply karne par original amount milna chahiye.
for unit_col, total_col in [
    ("unit_selling_price", "sales_amount"),
    ("unit_cost", "cost_amount")
]:
    assert df[unit_col].notna().equals(is_sale)
    np.testing.assert_allclose(
        df.loc[is_sale, unit_col] * df.loc[is_sale, "quantity"],
        before_add.loc[is_sale, total_col]
    )

# D. Discount aur margin ki values aur unki blank rows verify karein.
eligible = is_sale & before_add["discount"].ne(100)
assert df["pre_discount_sales_amount"].notna().equals(eligible)
assert df["discount_amount"].notna().equals(eligible)

pre_discount = df.loc[eligible, "pre_discount_sales_amount"]
discount_pct = before_add.loc[eligible, "discount"] / 100
np.testing.assert_allclose(
    pre_discount * (1 - discount_pct),
    before_add.loc[eligible, "sales_amount"]
)
np.testing.assert_allclose(
    df.loc[eligible, "discount_amount"],
    pre_discount * discount_pct,
    atol=1e-8
)

margin_rows = is_sale & before_add["sales_amount"].gt(0)
assert df["profit_margin_pct"].notna().equals(margin_rows)
np.testing.assert_allclose(
    df.loc[margin_rows, "profit_margin_pct"]
    * before_add.loc[margin_rows, "sales_amount"] / 100,
    before_add.loc[margin_rows, "profit"]
)
expected_loss = (is_sale & before_add["profit"].lt(0)).astype("int64")
assert df["is_loss_making_sale"].equals(expected_loss)

# E. Customer cohort ko original sale rows ki earliest date se verify karein.
sale_days = order_day.loc[is_sale]
sale_customers = before_add.loc[is_sale, "customer_id"]
first_by_customer = sale_days.groupby(sale_customers).min()
expected_first = before_add["customer_id"].map(first_by_customer)
assert df["customer_cohort_month"].equals(expected_first.dt.to_period("M"))

# Monthly periods ke integer numbers ka difference exact calendar-month gap deta hai.
expected_month_gap = (
    sale_days.dt.to_period("M").astype("int64")
    - expected_first.loc[is_sale].dt.to_period("M").astype("int64")
)
assert df.loc[is_sale, "months_since_first_purchase"].astype("int64").eq(
    expected_month_gap
).all()
assert df.loc[is_return, "months_since_first_purchase"].isna().all()

# F. Har customer ke distinct sale days se independently expected gap check karein.
# Pehle purchase day ki sabhi rows blank honi chahiye. Baaki days par gap positive hoga.
assert df.loc[is_return, "days_since_previous_purchase"].isna().all()

for customer_id, customer_days in sale_days.groupby(sale_customers):
    unique_days = pd.DatetimeIndex(customer_days.unique()).sort_values()
    gap_by_day = unique_days.to_series().diff().dt.days
    expected_days = customer_days.map(gap_by_day).astype("Int64")
    actual_days = df.loc[customer_days.index, "days_since_previous_purchase"]
    pd.testing.assert_series_equal(actual_days, expected_days, check_names=False)

print("Verification passed.")
print(f"Rows: {len(df):,}")
print(f"Original columns: {before_add.shape[1]}")
print(f"Calculated columns added: {len(new_columns)}")
print(f"Total columns: {df.shape[1]}")







# Pichhle verification block ke baad ye code run karein.
# Ye cleaned df ki sabhi rows aur 25 columns ko current folder mein save karega.
# index=False se pandas ka row index CSV mein extra column ke roop mein nahi aayega.
df.to_csv("orders_cleaned.csv", index=False, encoding="utf-8")

# Save hone ke baad file ka naam aur export hui rows aur columns ki sankhya dikhayein.
print(f"orders_cleaned.csv save ho gayi. Rows: {len(df):,} | Columns: {df.shape[1]}")

