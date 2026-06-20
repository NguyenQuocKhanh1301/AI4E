FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md main.py ./
COPY ai_builder app r2ai_retriever rag training ./
COPY configs ./configs
COPY prompts ./prompts
RUN pip install --no-cache-dir .

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
