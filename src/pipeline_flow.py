from prefect import flow, task
import subprocess
import os
@task
def detect_features():
    """Auto-detect new features and update all configs"""
    import pandas as pd
    import os
    
    df = pd.read_csv("RT_IOT2022")
    current_features = set(df.columns)
    
    features_file = "config/features.txt"
    os.makedirs("config", exist_ok=True)
    
    if os.path.exists(features_file):
        with open(features_file) as f:
            old_features = set(f.read().splitlines())
        
        new_features = current_features - old_features
        
        if new_features:
            print(f"🆕 New features detected: {new_features}")
            
            # Auto-update Feast schema
            print("📝 Update feast_store/feature_repo/feature_definitions.py with new features")
            
            # Auto-update Triton config
            print("📝 Update models/random_forest/config.pbtxt with new input dims")
            
            # Auto-update FastAPI Pydantic model
            print("📝 Update fastapi/api.py with new input fields")
    
    # Save current features for next comparison
    with open(features_file, "w") as f:
        f.write("\n".join(current_features))
    
    print("✅ Feature detection complete")
@task
def create_parquet():
    """Clean data + engineer features + save to Parquet"""
    import pandas as pd
    from Data_cleaning import data_cleaning, feature_engineering
    
    df = pd.read_csv("RT_IOT2022")
    df = data_cleaning(df)
    df = feature_engineering(df)
    df["flow_id"] = df.index.astype(str)
    df["event_timestamp"] = pd.Timestamp.now()
    df.to_parquet("feast_store/feature_repo/data/RT_IOT2022.parquet", index=False)
    print("✅ Parquet created")

@task
def update_feast():
    """Apply and materialize Feast"""
    os.chdir("feast_store/feature_repo")
    subprocess.run(["feast", "apply"], check=True)
    subprocess.run(["feast", "materialize", "2020-01-01T00:00:00", "2026-12-31T23:59:59"], check=True)
    os.chdir("../../")
    print("✅ Feast updated")
@task
def train_model():
    """Train Random Forest and save to Triton"""
    from random_forest import split_preprocess
    
    f1 = split_preprocess()
    print(f"✅ Model trained. F1 Score: {f1:.4f}")
    return f1
@flow
def ml_pipeline():
    create_parquet()      # Step 1: Data
    update_feast()        # Step 2: Feast
    train_model()         # Step 3: Train + Save ONNX
    print("✅ Pipeline complete")

    
if __name__ == "__main__":
    ml_pipeline()