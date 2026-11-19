FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.9 && useradd --create-home --uid 10001 app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
USER app
EXPOSE 8000
ENV APP_ENV=production
CMD ["/app/.venv/bin/uvicorn", "dewaloker_ai.main:app", "--host", "0.0.0.0", "--port", "8000"]
