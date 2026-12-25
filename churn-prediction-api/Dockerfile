FROM python:3.13-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY churn ./churn
# The model is trained at build time (needs internet to download the sample data).
RUN python -m churn.train --no-mlflow && useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
