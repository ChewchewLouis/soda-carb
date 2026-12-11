FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY tests ./tests
COPY docs ./docs

EXPOSE 8000

CMD ["python3", "-m", "soda_carb.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
