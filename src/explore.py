import pandas as pd

df = pd.read_csv("data/application_train.csv")
print(f"Rows: {len(df):,}  Columns: {df.shape[1]}")
print(f"Share with repayment difficulties: {df['TARGET'].mean():.1%}")
print("\nColumns with the most missing values:")
print(df.isna().mean().sort_values(ascending=False).head(10).round(2))
