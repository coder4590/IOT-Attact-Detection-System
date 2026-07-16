import pandas as pd
import numpy as np
import csv
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from Data_cleaning import data_cleaning, feature_engineering
import mlflow
import mlflow.sklearn
import os
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from onnxconverter_common import FloatType
import joblib


def split_preprocess():
    # Load dataset locally from your workspace folder layout
    df = pd.read_csv('RT_IOT2022')
    df = data_cleaning(df)
    df = feature_engineering(df)

    target = 'Attack_type'

    removed_feature = [target]
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()

    final_numerical_col = [col for col in numerical_features if col not in removed_feature]
    final_categorical_col = [col for col in categorical_features if col not in removed_feature]

    x = df[final_numerical_col + final_categorical_col]
    y = df[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        [
            ('num', StandardScaler(), final_numerical_col),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), final_categorical_col)
        ]
    )

    # SPEED OPTIMIZATION: n_jobs=1 here avoids CPU thrashing during search grid loops
    pipelines = Pipeline(
        [
            ('pre', preprocessor),
            ('model', RandomForestClassifier(random_state=42, n_jobs=1))
        ]
    )

    # SPEED OPTIMIZATION: Scaled down estimators and capped depth constraints
    param_dist = {
        'model__n_estimators': randint(50, 150),
        'model__max_depth': randint(10, 20),
        'model__min_samples_split': randint(2, 10),
        'model__min_samples_leaf': randint(1, 5),
        'model__max_features': ['sqrt', 'log2'],
        'model__bootstrap': [True, False],
        'model__class_weight': ['balanced']
    }

    search = RandomizedSearchCV(
        estimator=pipelines,
        param_distributions=param_dist,
        n_iter=30,               # SPEED OPTIMIZATION: Reduced from 30 to 15 iterations
        cv=5, 
        scoring='f1_macro', 
        n_jobs=-1,               # Utilizes all M1 Max cores across your parallel folds
        random_state=42,
        verbose=1
    )
    
    print("🚀 Initiating optimized search matrix splits...")
    search.fit(x_train, y_train)

    print("\nBest Parameters:", search.best_params_)
    print("Best CV F1 Macro Score:", search.best_score_)

    y_pred = search.best_estimator_.predict(x_test)

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro')
    rec_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')

    print("\nACCURACY SCORE:", acc)
    print("PRECISION (macro):", prec_macro)
    print("RECALL (macro):", rec_macro)
    print("F1 SCORE (macro):", f1_macro)
    print("F1 SCORE (weighted):", f1_weighted)

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    print("\nCONFUSION MATRIX:")
    print(cm)

    pipeline = search.best_estimator_
    
    # Fix categorical types BEFORE conversion
    for col in x_train.select_dtypes(include=['object']).columns:
        x_train[col] = x_train[col].astype(str)
        x_test[col] = x_test[col].astype(str)
    
    x_train.columns = x_train.columns.astype(str)
    x_test.columns = x_test.columns.astype(str)

    # Step 1: Save preprocessor separately
    preprocessor = pipeline.named_steps['pre']
    joblib.dump(preprocessor, "models/preprocessor.pkl")
    print("✅ Preprocessor saved")
    
    # Step 2: Get only the RF model
    rf_model = pipeline.named_steps['model']
    
    # Step 3: Transform data to know output shape
    X_processed = preprocessor.transform(x_train)
    num_features = X_processed.shape[1]
    
    # Step 4: Convert only RF model to ONNX
    initial_type = [('float_input', FloatTensorType([None, num_features]))]
    
    options = {
        id(rf_model): {
            'zipmap': False,
        }
    }
    onnx_model = convert_sklearn(rf_model, initial_types=initial_type, 
                                target_opset=14, options=options)
    
    os.makedirs("models/random_forest/1", exist_ok=True)
    with open("models/random_forest/1/model.onnx", "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"✅ ONNX model saved with {num_features} features")
    return f1_macro


if __name__ == "__main__":
    # Ensure local path references remain intact during execution loop calls
    os.environ['DYLD_LIBRARY_PATH'] = f"/Users/apple/git-portable:{os.environ.get('DYLD_LIBRARY_PATH', '')}"
    split_preprocess()
