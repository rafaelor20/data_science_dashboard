FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TAIPY_HOST=0.0.0.0 \
    TAIPY_PORT=5000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py fetch_data.py ./
COPY images ./images
RUN mkdir -p /app/data

EXPOSE 5000

CMD ["python", "main.py"]
