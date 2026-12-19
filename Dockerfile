# Container for Render / Koyeb / Fly / any Docker host. Serves the INT8 ONNX model on CPU, no PyTorch.
# Needs models/onnx/{model.int8.onnx,tokenizer.json,tokenizer_config.json,meta.json} in the repo.
FROM python:3.11-slim
ENV MODEL_KIND=onnx \
    ONNX_VARIANT=int8 \
    EXPLAIN_MAX_WORDS=25 \
    ONNX_BATCH=8 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY deploy/requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY app ./app
COPY src ./src
COPY models/onnx ./models/onnx
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
