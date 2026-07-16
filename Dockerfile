FROM python:3.12.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api_server/ ./api_server/
COPY models/ ./models/
COPY feast_store/ ./feast_store/

EXPOSE 8000

CMD ["uvicorn", "api_server.api:app", "--host", "0.0.0.0", "--port", "8000"]