import pandas as pd
import numpy as np
import csv
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix,classification_report
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, RandomTreesEmbedding
from sklearn.preprocessing import StandardScaler , LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split,KFold, cross_val_score, RandomizedSearchCV,TimeSeriesSplit
from scipy.stats import randint, uniform 
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
import ssl
import os

df=pd.read_csv('RT_IOT2022')

def data_cleaning(df):
    """
    Check missing values - show all columns
    """
    print("Missing value check ===========================================")
    missing = df.isnull().sum()
    pd.set_option('display.max_rows', 100)
    print(missing)

    """
    checking Duplicate Value 
    """
    print("Duplicate Value check ==========================================")
    print("to check the duplicate values")
    Duplicate=df.duplicated().sum()
    pd.set_option('display.max_rows', 100)
    print(Duplicate)

    features_to_drop = [
        'Unnamed: 0',
        'id.orig_p',
        'id.resp_p',
        'proto',
        'service',
        'bwd_pkts_per_sec',
        'flow_ACK_flag_count',
        'fwd_PSH_flag_count',
        'bwd_PSH_flag_count',
        'bwd_URG_flag_count',
        'flow_CWR_flag_count',
        'flow_ECE_flag_count',
        'fwd_pkts_payload.tot',
        'fwd_pkts_payload.max',
        'bwd_pkts_payload.tot',
        'bwd_pkts_payload.max',
        'bwd_pkts_payload.std',
        'bwd_pkts_payload.min',
        'flow_pkts_payload.min',
        'flow_pkts_payload.max',
        'flow_pkts_payload.tot',
        'flow_pkts_payload.avg',
        'flow_pkts_payload.std',
        'fwd_iat.max',
        'fwd_iat.tot',
        'bwd_iat.min',
        'bwd_iat.tot',
        'flow_iat.min',
        'flow_iat.max',
        'flow_iat.tot',
        'flow_iat.avg',
        'flow_iat.std',
        'fwd_header_size_min',
        'fwd_header_size_tot',
        'bwd_header_size_min',
        'bwd_header_size_tot',
        'bwd_subflow_bytes',
        'fwd_subflow_pkts',
        'bwd_subflow_pkts',
        'bwd_bulk_bytes',
        'fwd_bulk_packets',
        'bwd_bulk_packets',
        'fwd_bulk_rate',
        'bwd_bulk_rate',
        'active.max',
        'active.min',
        'active.tot',
        'idle.max',
        'idle.min',
        'idle.tot',
        'fwd_pkts_tot',
        'bwd_pkts_tot',
        'fwd_data_pkts_tot',
        'bwd_data_pkts_tot',
        'down_up_ratio',
        'fwd_bulk_bytes',
    ]
    
    df = df.drop(columns=features_to_drop, errors='ignore')
    print(f"Dropped {len(features_to_drop)} features. Remaining: {df.shape[1]} columns.")

    """
    Complete data quality check - impossible values, zero variance, outliers, zero proportion
    """
    print("Data Quality Check ===========================================")
    issues = {}
    
    for col in df.columns:
        if col == 'Attack_type':
            continue
        
        col_data = df[col]
        
        # === 1. Negative values (impossible for all features) ===
        neg_count = (col_data < 0).sum()
        if neg_count > 0:
            issues[col] = f"{neg_count} negative values"
        
        # === 2. Zero variance (constant column - useless) ===
        if col_data.nunique() <= 1:
            issues[col] = f"Constant value: {col_data.iloc[0]}"
        
        # === 3. Zero proportion (>95% zeros = near-dead feature) ===
        zero_pct = (col_data == 0).mean() * 100
        if zero_pct > 95:
            issues[col] = f"{zero_pct:.1f}% zeros - near dead feature"
        
        # === 4. Extreme outliers (IQR method) ===
        if col_data.nunique() > 2 and zero_pct < 95:
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            if IQR > 0:
                lower = Q1 - 3 * IQR
                upper = Q3 + 3 * IQR
                outlier_count = ((col_data < lower) | (col_data > upper)).sum()
                if outlier_count > 0:
                    outlier_pct = (outlier_count / len(col_data)) * 100
                    if outlier_pct > 5:
                        issues[col] = f"{outlier_pct:.1f}% extreme outliers"
    
    # === Summary ===
    if len(issues) == 0:
        print("No data quality issues found. All features are clean.")
    else:
        print(f"Found {len(issues)} issues:")
        for col, issue in issues.items():
            print(f"  - {col}: {issue}")
    
    print(f"\nTotal features checked: {len(df.columns) - 1}")
    print(f"Features with issues: {len(issues)}")
    
    return df


def feature_engineering(df):
    print("Feature Engineering ===========================================")
    df['Log_Flow_Duration'] = np.log1p(df['flow_duration'])
    df['packet_rate_ratio'] = df['fwd_pkts_per_sec'] / (df['flow_pkts_per_sec'] + 1)
    df['estimated_total_packets'] = df['flow_duration'] * df['flow_pkts_per_sec']
    print(f"Created 3 features. New shape: {df.shape}")
    return df





if __name__=="__main__":
    data_cleaning(df)
    feature_engineering(df)

