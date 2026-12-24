\# Customer Churn ML API



FastAPI service for predicting customer churn using a trained scikit-learn/joblib model.



\## Endpoints

\- `GET /health` - Service health check

\- `POST /predict` - Predict churn for a single customer



\## Run Locally

```bash

python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt

uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

