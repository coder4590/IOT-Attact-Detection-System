from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from typing import Optional
from config import TRITON_URL, VALID_API_KEYS
import numpy as np
import pandas as pd
import tritonclient.http as httpclient
from feast import FeatureStore
from config import TRITON_URL, VALID_API_KEYS, FEAST_REPO_PATH
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi import HTTPException
from middleware import log_requests, auth_middleware, rate_limit_middleware
from models import *
from config import *
from middleware import log_requests, auth_middleware, rate_limit_middleware
app = FastAPI(
    title="IoT Attack Detection API",
    description="Production AI System for Network Attack Detection",
    version="1.0.0"
)
triton_client = httpclient.InferenceServerClient(url=TRITON_URL)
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

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    try:
        # Pull features from Feast Online Store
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
        
        # Convert to DataFrame
        features_dict = {k: v[0] if isinstance(v, list) else v for k, v in features.to_dict().items()}
        df = pd.DataFrame([features_dict])
        
        # Send to Triton
        triton_input = httpclient.InferInput("float_input", df.shape, "FP32")
        triton_input.set_data_from_numpy(df.values.astype(np.float32))
        response = triton_client.infer(model_name=MODEL_NAME, inputs=[triton_input])
        
        prediction = response.as_numpy("output_label")[0]
        proba = response.as_numpy("output_probability").max()
        
        result = {
            "flow_id": request.flow_id,
            "prediction": str(prediction),
            "confidence": float(proba),
            "model_version": "1.0.0"
        }
        
        prediction_history.append({**result, "timestamp": "2026-07-16"})
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# ============ HISTORY ENDPOINTS ============

@app.get("/predictions", response_model=PredictionListResponse)
async def get_predictions(limit: int = 10):
    return {
        "total": len(prediction_history),
        "results": prediction_history[-limit:]
    }