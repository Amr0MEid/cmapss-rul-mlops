FROM python:3.12-slim

WORKDIR /workspace

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    CMAPSS_ARTIFACTS_DIR=/workspace/artifacts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "numpy>=1.26.0" \
        "pandas>=2.1.0,<3.0" \
        "scikit-learn>=1.4.0" \
        "pandera>=0.18.0" \
        "pyyaml>=6.0.1" \
        "onnxruntime>=1.18.0" \
        "matplotlib>=3.8.0" \
        "gradio>=5.0.0"

COPY pyproject.toml ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY app/ ./app/
COPY artifacts/ ./artifacts/

RUN pip install --no-cache-dir --no-deps . && \
    useradd -m -u 1000 appuser && \
    mkdir -p /workspace/artifacts && \
    chown -R appuser:appuser /workspace

USER appuser

EXPOSE 7860

CMD ["python", "-m", "app.app"]
