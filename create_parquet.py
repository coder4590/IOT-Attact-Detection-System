import pandas as pd
from src.Data_cleaning import data_cleaning, feature_engineering

df = pd.read_csv("RT_IOT2022")
df = data_cleaning(df)
df = feature_engineering(df)

df["flow_id"] = df.index.astype(str)
df["event_timestamp"] = pd.Timestamp.now()

# Save to Feast data folder
df.to_parquet("feast_store/feature_repo/data/RT_IOT2022.parquet", index=False)
print(f"✅ Parquet saved: {len(df)} rows, {len(df.columns)} columns")