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
os.makedirs('photos_model_1', exist_ok=True)

df=pd.read_csv('RT_IOT2022')

def analysis_data(df):
    
    print("Little detail of the like of hte data which are we working on")
    print(f"Columns name and type : {df.columns.tolist()}")
    print(f"column name of the target columns : {df.columns.tolist()}")
    print(f"Data types of the columns : {df.dtypes}")
    print(f"Other type of detail : {df.describe()}")
    print(f"Length of the total data: {len(df)}")

    """
    Plot 1: Box plot of flow_duration per Attack_type with log scale
    """
    plt.figure(figsize=(14, 6))
    sns.boxplot(x='Attack_type', y='flow_duration', data=df, showfliers=False)
    plt.yscale('log')
    plt.title('Flow Duration by Attack Type (Log Scale)', fontsize=14, fontweight='bold')
    plt.xlabel('Attack Type')
    plt.ylabel('Flow Duration - Log Scale (seconds)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_flow_duration.png', dpi=150)
    plt.close()
    print("Plot 1 saved: photos_model_1/plot_flow_duration.png")

    """
    Plot 2: Box plots of packet rates (fwd, bwd, flow) per Attack_type with log scale
    """
    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    
    rate_cols = ['fwd_pkts_per_sec', 'bwd_pkts_per_sec', 'flow_pkts_per_sec']
    titles = ['Forward Packets/sec', 'Backward Packets/sec', 'Total Packets/sec']
    
    for i, (col, title) in enumerate(zip(rate_cols, titles)):
        sns.boxplot(x='Attack_type', y=col, data=df, showfliers=False, ax=axes[i])
        axes[i].set_yscale('log')
        axes[i].set_title(f'{title} by Attack Type', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Attack Type')
        axes[i].set_ylabel(f'{title} - Log Scale')
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_packet_rates.png', dpi=150)
    plt.close()
    print("Plot 2 saved: photos_model_1/plot_packet_rates.png")

    """
    Plot 3: Correlation heatmap of all 10 TCP flags + Attack_type
    """
    # Select all TCP flag columns + Attack_type
    flag_cols = [
        'flow_FIN_flag_count', 'flow_SYN_flag_count', 'flow_RST_flag_count',
        'fwd_PSH_flag_count', 'bwd_PSH_flag_count', 'flow_ACK_flag_count',
        'fwd_URG_flag_count', 'bwd_URG_flag_count', 'flow_CWR_flag_count',
        'flow_ECE_flag_count'
    ]
    
    # Create a copy with encoded target
    df_heat = df[flag_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    # Compute correlation
    corr_matrix = df_heat.corr()
    
    # Plot
    plt.figure(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('TCP Flags Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_tcp_flags_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 3 saved: photos_model_1/plot_tcp_flags_heatmap.png")

    """
    Plot 4: Payload Group Analysis
    4A: Forward Payload avg & std box plots
    4B: Backward Payload avg & std box plots
    4C: Payload Correlation Heatmap (all 15 features + Attack_type)
    """
    
    # ========== 4A: Forward Payload Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='fwd_pkts_payload.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Forward Payload Avg by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Forward Payload - Log Scale (bytes)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='fwd_pkts_payload.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Forward Payload Std by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Forward Payload - Log Scale (bytes)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_payload_forward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 4A saved: photos_model_1/plot_payload_forward.png")
    
    # ========== 4B: Backward Payload Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='bwd_pkts_payload.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Backward Payload Avg by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Backward Payload - Log Scale (bytes)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='bwd_pkts_payload.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Backward Payload Std by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Backward Payload - Log Scale (bytes)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_payload_backward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 4B saved: photos_model_1/plot_payload_backward.png")
    
    # ========== 4C: Payload Correlation Heatmap ==========
    payload_cols = [
        'fwd_pkts_payload.min', 'fwd_pkts_payload.max', 'fwd_pkts_payload.tot',
        'fwd_pkts_payload.avg', 'fwd_pkts_payload.std',
        'bwd_pkts_payload.min', 'bwd_pkts_payload.max', 'bwd_pkts_payload.tot',
        'bwd_pkts_payload.avg', 'bwd_pkts_payload.std',
        'flow_pkts_payload.min', 'flow_pkts_payload.max', 'flow_pkts_payload.tot',
        'flow_pkts_payload.avg', 'flow_pkts_payload.std'
    ]
    
    df_heat = df[payload_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(18, 15))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('Payload Features Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_payload_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 4C saved: photos_model_1/plot_payload_heatmap.png")


    """
    Plot 5: IAT Group Analysis
    5A: Forward IAT avg & std box plots
    5B: Backward IAT avg & std box plots
    5C: IAT Correlation Heatmap (all 15 features + Attack_type)
    """
    
    # ========== 5A: Forward IAT Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='fwd_iat.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Forward IAT Avg by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Forward IAT - Log Scale (seconds)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='fwd_iat.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Forward IAT Std by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Forward IAT - Log Scale (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_iat_forward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 5A saved: photos_model_1/plot_iat_forward.png")
    
    # ========== 5B: Backward IAT Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='bwd_iat.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Backward IAT Avg by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Backward IAT - Log Scale (seconds)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='bwd_iat.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Backward IAT Std by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Backward IAT - Log Scale (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_iat_backward.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 5B saved: photos_model_1/plot_iat_backward.png")
    
    # ========== 5C: IAT Correlation Heatmap ==========
    iat_cols = [
        'fwd_iat.min', 'fwd_iat.max', 'fwd_iat.tot', 'fwd_iat.avg', 'fwd_iat.std',
        'bwd_iat.min', 'bwd_iat.max', 'bwd_iat.tot', 'bwd_iat.avg', 'bwd_iat.std',
        'flow_iat.min', 'flow_iat.max', 'flow_iat.tot', 'flow_iat.avg', 'flow_iat.std'
    ]
    
    df_heat = df[iat_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(18, 15))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('IAT Features Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_iat_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 5C saved: photos_model_1/plot_iat_heatmap.png")

    """
    Plot 6: Header Size Group Analysis
    6A: Header Size tot box plots (forward & backward)
    6B: Header Size Correlation Heatmap (all 6 features + Attack_type)
    """
    
    # ========== 6A: Header Size Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='fwd_header_size_tot', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Forward Header Size Total by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Total Forward Header Size - Log Scale (bytes)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='bwd_header_size_tot', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Backward Header Size Total by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Total Backward Header Size - Log Scale (bytes)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_header_size_box.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 6A saved: photos_model_1/plot_header_size_box.png")
    
    # ========== 6B: Header Size Correlation Heatmap ==========
    header_cols = [
        'fwd_header_size_tot', 'fwd_header_size_min', 'fwd_header_size_max',
        'bwd_header_size_tot', 'bwd_header_size_min', 'bwd_header_size_max'
    ]
    
    df_heat = df[header_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('Header Size Features Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_header_size_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 6B saved: photos_model_1/plot_header_size_heatmap.png")


    """
    Plot 7: Subflow + Bulk Transfer Group Analysis
    7A: Bulk Rate box plots (forward & backward) with log1p transform
    7B: Subflow Bytes box plots (forward & backward)
    7C: Subflow + Bulk Correlation Heatmap (all 10 features + Attack_type)
    """
    
    # ========== 7A: Bulk Rate Box Plots (log1p transformed) ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y=np.log1p(df['fwd_bulk_rate']), data=df, showfliers=False, ax=axes[0])
    axes[0].set_title('Forward Bulk Rate by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Forward Bulk Rate - Log Scale (log1p)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y=np.log1p(df['bwd_bulk_rate']), data=df, showfliers=False, ax=axes[1])
    axes[1].set_title('Backward Bulk Rate by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Backward Bulk Rate - Log Scale (log1p)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_bulk_rate.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 7A saved: photos_model_1/plot_bulk_rate.png")
    
    # ========== 7B: Subflow Bytes Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='fwd_subflow_bytes', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Forward Subflow Bytes by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Forward Subflow Bytes - Log Scale (bytes)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='bwd_subflow_bytes', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Backward Subflow Bytes by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Backward Subflow Bytes - Log Scale (bytes)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_subflow_bytes.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 7B saved: photos_model_1/plot_subflow_bytes.png")
    
    # ========== 7C: Subflow + Bulk Correlation Heatmap ==========
    subflow_bulk_cols = [
        'fwd_subflow_pkts', 'bwd_subflow_pkts', 'fwd_subflow_bytes', 'bwd_subflow_bytes',
        'fwd_bulk_bytes', 'bwd_bulk_bytes', 'fwd_bulk_packets', 'bwd_bulk_packets',
        'fwd_bulk_rate', 'bwd_bulk_rate'
    ]
    
    df_heat = df[subflow_bulk_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('Subflow + Bulk Features Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_subflow_bulk_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 7C saved: photos_model_1/plot_subflow_bulk_heatmap.png")

    """
    Plot 8: Active + Idle Time Group Analysis
    8A: Active Time avg & std box plots
    8B: Idle Time avg & std box plots
    8C: Active + Idle Correlation Heatmap (all 10 features + Attack_type)
    """
    
    # ========== 8A: Active Time Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='active.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Active Avg Time by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Active Time - Log Scale (seconds)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='active.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Active Std Time by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Active Time - Log Scale (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_active_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 8A saved: photos_model_1/plot_active_time.png")
    
    # ========== 8B: Idle Time Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='idle.avg', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Idle Avg Time by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Avg Idle Time - Log Scale (seconds)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='idle.std', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Idle Std Time by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Std Idle Time - Log Scale (seconds)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_idle_time.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 8B saved: photos_model_1/plot_idle_time.png")
    
    # ========== 8C: Active + Idle Correlation Heatmap ==========
    active_idle_cols = [
        'active.min', 'active.max', 'active.tot', 'active.avg', 'active.std',
        'idle.min', 'idle.max', 'idle.tot', 'idle.avg', 'idle.std'
    ]
    
    df_heat = df[active_idle_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(16, 13))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('Active + Idle Time Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_active_idle_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 8C saved: photos_model_1/plot_active_idle_heatmap.png")

    """
    Plot 9: Window Size + Throughput Group Analysis (FINAL)
    9A: Window Size box plots (fwd_init + bwd_init)
    9B: Throughput box plot (payload_bytes_per_second)
    9C: Window + Throughput Correlation Heatmap (all 4 features + Attack_type)
    """
    
    # ========== 9A: Window Size Box Plots ==========
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    
    sns.boxplot(x='Attack_type', y='fwd_init_window_size', data=df, showfliers=False, ax=axes[0])
    axes[0].set_yscale('log')
    axes[0].set_title('Forward Initial Window Size by Attack Type', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Attack Type')
    axes[0].set_ylabel('Forward Init Window Size - Log Scale (bytes)')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(x='Attack_type', y='bwd_init_window_size', data=df, showfliers=False, ax=axes[1])
    axes[1].set_yscale('log')
    axes[1].set_title('Backward Initial Window Size by Attack Type', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Attack Type')
    axes[1].set_ylabel('Backward Init Window Size - Log Scale (bytes)')
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_window_size.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 9A saved: photos_model_1/plot_window_size.png")
    
    # ========== 9B: Throughput Box Plot ==========
    plt.figure(figsize=(14, 6))
    
    sns.boxplot(x='Attack_type', y='payload_bytes_per_second', data=df, showfliers=False)
    plt.yscale('log')
    plt.title('Payload Bytes Per Second by Attack Type', fontsize=14, fontweight='bold')
    plt.xlabel('Attack Type')
    plt.ylabel('Payload Bytes/sec - Log Scale')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_throughput.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 9B saved: photos_model_1/plot_throughput.png")
    
    # ========== 9C: Window + Throughput Correlation Heatmap ==========
    final_cols = [
        'fwd_init_window_size', 'bwd_init_window_size', 'fwd_last_window_size',
        'payload_bytes_per_second'
    ]
    
    df_heat = df[final_cols].copy()
    df_heat['Attack_type'] = LabelEncoder().fit_transform(df['Attack_type'])
    
    corr_matrix = df_heat.corr()
    
    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'},
        square=True
    )
    
    plt.title('Window Size + Throughput Correlation Heatmap (with Attack_type)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('photos_model_1/plot_window_throughput_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Plot 9C saved: photos_model_1/plot_window_throughput_heatmap.png")


analysis_data(df)
