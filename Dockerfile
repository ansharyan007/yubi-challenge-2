FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd8dd8dbcade98e669c
WORKDIR /app
COPY requirements.lock .
RUN python -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: --no-deps -r requirements.lock \
    && python -m pip check
COPY src/ ./src/
COPY tests/ ./tests/
ENV PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
CMD ["python", "-m", "src.cli", "demo"]
