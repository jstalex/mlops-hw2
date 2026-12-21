FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY features.py monitoring.py service.py ./
COPY models/model.joblib models/model.joblib
COPY outputs/reference.json outputs/reference.json

USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
