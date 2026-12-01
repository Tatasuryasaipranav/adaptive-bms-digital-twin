FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bms_twin ./bms_twin
COPY first_implementation ./first_implementation
COPY second_implementation ./second_implementation

EXPOSE 8000

CMD ["sh", "-c", "uvicorn second_implementation.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
