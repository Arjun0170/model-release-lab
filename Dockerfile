FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY release_lab ./release_lab
RUN uv sync --locked --no-dev && useradd --create-home appuser && mkdir artifacts && chown appuser:appuser artifacts
USER appuser
RUN .venv/bin/python -m release_lab.train
EXPOSE 8000
CMD [".venv/bin/uvicorn", "release_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]
