FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY model_server/ ./model_server/
COPY static/ ./static/

ENV DATABASE_URL=sqlite:////data/inferhub.db
ENV INFERHUB_MODEL_STORAGE=/data/model_storage
RUN mkdir -p /data

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
