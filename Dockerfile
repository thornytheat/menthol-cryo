FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY tests ./tests
COPY docs ./docs

EXPOSE 18605

CMD ["python3", "-m", "menthol_cryo.cli", "serve", "--host", "0.0.0.0", "--port", "18605"]
