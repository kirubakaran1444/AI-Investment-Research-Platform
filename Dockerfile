FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY frontend ./frontend
COPY data/sample ./data/sample
COPY scripts ./scripts

RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e .

EXPOSE 8000 8501

CMD ["uvicorn", "investment_research.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
