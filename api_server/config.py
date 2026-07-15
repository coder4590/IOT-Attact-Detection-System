import os

# API Keys (move to K8s Secret later)
VALID_API_KEYS = ["iot-secret-key-2026", "farhan-api-key"]

# Triton Server
TRITON_URL = os.getenv("TRITON_URL", "localhost:8000")
MODEL_NAME = "random_forest"

# Feast
# config.py
FEAST_REPO_PATH = os.getenv("FEAST_REPO_PATH", "../feast_store/feature_repo")

# Rate Limiting
RATE_LIMIT = 60  # requests per minute