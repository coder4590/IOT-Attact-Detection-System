import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from typing import Optional
from datetime import datetime
import json
import subprocess
from datetime import datetime, timedelta

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from feast import FeatureStore

from api_server.config import TRITON_URL, VALID_API_KEYS, FEAST_REPO_PATH, MODEL_NAME
from api_server.middleware import log_requests, auth_middleware, rate_limit_middleware
from api_server import *
import onnxruntime as ort
import joblib


app = FastAPI(
    title="IoT Attack Detection API",
    description="Production AI System for Network Attack Detection",
    version="1.0.0"
)
preprocessor = joblib.load("models/preprocessor.pkl")
ort_session = ort.InferenceSession("models/random_forest/1/model.onnx")
store = FeatureStore(repo_path=FEAST_REPO_PATH)

# ============ CORS ============
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============ CUSTOM MIDDLEWARE ============
app.middleware("http")(log_requests)
app.middleware("http")(auth_middleware)
app.middleware("http")(rate_limit_middleware)

# ============ ERROR HANDLERS ============
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )

# ============ INPUT MODELS ============
class ModelRefiner:
    def __init__(self):
        self.drift_log = []
        self.last_retrain = None
        self.retrain_cooldown = timedelta(hours=1)  # Don't retrain more than once per hour
    
    def log_prediction(self, flow_id, prediction, confidence):
        self.drift_log.append({
            "timestamp": datetime.now().isoformat(),
            "flow_id": flow_id,
            "prediction": prediction,
            "confidence": confidence
        })
        
        # Keep only last 1000 predictions
        if len(self.drift_log) > 1000:
            self.drift_log = self.drift_log[-1000:]
    
    def check_and_retrain(self):
        if len(self.drift_log) < 50:
            return "Not enough data"
        
        recent = self.drift_log[-100:]
        
        # Check 1: Low confidence rate
        low_conf = [r for r in recent if r["confidence"] < 0.85]
        low_conf_rate = len(low_conf) / len(recent)
        
        # Check 2: Prediction distribution change
        predictions = [r["prediction"] for r in recent]
        unique_preds = len(set(predictions))
        
        # Check 3: Average confidence drop
        avg_conf = sum(r["confidence"] for r in recent) / len(recent)
        
        should_retrain = False
        reasons = []
        
        if low_conf_rate > 0.20:
            should_retrain = True
            reasons.append(f"Low confidence rate: {low_conf_rate:.1%}")
        
        if avg_conf < 0.90:
            should_retrain = True
            reasons.append(f"Average confidence dropped to {avg_conf:.2f}")
        
        if should_retrain and self._can_retrain():
            self._trigger_retraining(reasons)
            return f"Retraining triggered: {', '.join(reasons)}"
        
        return f"No retraining needed. Avg confidence: {avg_conf:.2f}"
    
    def _can_retrain(self):
        if self.last_retrain is None:
            return True
        return datetime.now() - self.last_retrain > self.retrain_cooldown
    
    def _trigger_retraining(self, reasons):
        print(f"⚠️ DRIFT DETECTED: {reasons}")
        subprocess.Popen(["python", "src/pipeline_flow.py"])
        self.last_retrain = datetime.now()
        print("🔄 Retraining pipeline started")

# Initialize
refiner = ModelRefiner()
class PredictRequest(BaseModel):
    flow_id: str = Field(
        ..., 
        min_length=1, 
        max_length=20,
        description="Flow identifier from dataset"
    )

# ============ OUTPUT MODELS ============

class PredictResponse(BaseModel):
    flow_id: str
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str

class HealthResponse(BaseModel):
    status: str
    model: str
    version: str

class ModelInfoResponse(BaseModel):
    model_name: str
    f1_score: float = Field(ge=0.0, le=1.0)
    num_features: int
    training_date: str

class PredictionHistoryItem(BaseModel):
    id: int
    flow_id: str
    prediction: str
    confidence: float
    timestamp: str

class PredictionListResponse(BaseModel):
    total: int
    results: list[PredictionHistoryItem]

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi import HTTPException

from models import *
from config import *
from middleware import log_requests, auth_middleware, rate_limit_middleware


# ============ ENDPOINTS ============

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "version": "1.0.0"
    }

@app.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    return {
        "model_name": MODEL_NAME,
        "f1_score": 0.936,
        "num_features": 31,
        "training_date": "2026-07-16"
    }

prediction_history = []

# ============ PREDICT ENDPOINT ============

prediction_history = []
drift_log = []

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    try:
        features = store.get_online_features(
            entity_rows=[{"flow_id": request.flow_id}],
            features=[
                "iot_attack_features:flow_duration",
                "iot_attack_features:fwd_pkts_per_sec",
                "iot_attack_features:flow_pkts_per_sec",
                "iot_attack_features:fwd_header_size_max",
                "iot_attack_features:bwd_header_size_max",
                "iot_attack_features:flow_FIN_flag_count",
                "iot_attack_features:flow_SYN_flag_count",
                "iot_attack_features:flow_RST_flag_count",
                "iot_attack_features:fwd_URG_flag_count",
                "iot_attack_features:fwd_pkts_payload.min",
                "iot_attack_features:fwd_pkts_payload.avg",
                "iot_attack_features:fwd_pkts_payload.std",
                "iot_attack_features:bwd_pkts_payload.avg",
                "iot_attack_features:fwd_iat.min",
                "iot_attack_features:fwd_iat.avg",
                "iot_attack_features:fwd_iat.std",
                "iot_attack_features:bwd_iat.max",
                "iot_attack_features:bwd_iat.avg",
                "iot_attack_features:bwd_iat.std",
                "iot_attack_features:payload_bytes_per_second",
                "iot_attack_features:fwd_subflow_bytes",
                "iot_attack_features:active.avg",
                "iot_attack_features:active.std",
                "iot_attack_features:idle.avg",
                "iot_attack_features:idle.std",
                "iot_attack_features:fwd_init_window_size",
                "iot_attack_features:bwd_init_window_size",
                "iot_attack_features:fwd_last_window_size",
                "iot_attack_features:Log_Flow_Duration",
                "iot_attack_features:packet_rate_ratio",
                "iot_attack_features:estimated_total_packets",
            ]
        )
        
        features_dict = {k: v[0] if isinstance(v, list) else v for k, v in features.to_dict().items()}
        df = pd.DataFrame([features_dict])
        X_processed = preprocessor.transform(df)
        outputs = ort_session.run(None, {'float_input': X_processed.astype(np.float32)})
        prediction = outputs[0][0]
        proba = outputs[1].max()
        
        result = {
            "flow_id": request.flow_id,
            "prediction": str(prediction),
            "confidence": float(proba),
            "model_version": "1.0.0"
        }
        
        prediction_history.append({**result, "timestamp": datetime.now().isoformat()})
        
               # Model Refining
        refiner.log_prediction(request.flow_id, str(prediction), float(proba))
        
        if len(refiner.drift_log) % 50 == 0:
            status = refiner.check_and_retrain()
            print(f"📊 Drift Check: {status}")
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/predictions", response_model=PredictionListResponse)
async def get_predictions(limit: int = 10):
    return {
        "total": len(prediction_history),
        "results": prediction_history[-limit:]
    }