import time
from fastapi import Request
from fastapi.responses import JSONResponse
from config import VALID_API_KEYS

# ============ LOGGING MIDDLEWARE ============

async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start
    print(f"📡 {request.method} {request.url.path} → {response.status_code} ({duration:.3f}s)")
    return response


# ============ AUTH MIDDLEWARE ============

async def auth_middleware(request: Request, call_next):
    public_paths = ["/health", "/docs", "/openapi.json", "/model-info"]
    
    if request.url.path in public_paths:
        return await call_next(request)
    
    api_key = request.headers.get("X-API-Key")
    if api_key not in VALID_API_KEYS:
        return JSONResponse(
            status_code=401,
            content={"error": "Invalid or missing API key"}
        )
    
    return await call_next(request)


# ============ RATE LIMIT MIDDLEWARE ============

from collections import defaultdict
from datetime import datetime

request_counts = defaultdict(list)
RATE_LIMIT = 60

async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host
    now = datetime.now()
    
    # Remove old requests
    request_counts[client_ip] = [
        t for t in request_counts[client_ip]
        if (now - t).seconds < 60
    ]
    
    if len(request_counts[client_ip]) >= RATE_LIMIT:
        return JSONResponse(
            status_code=429,
            content={"error": "Too many requests. Try again later."}
        )
    
    request_counts[client_ip].append(now)
    return await call_next(request)