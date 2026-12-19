# Hugging Face Space (Docker SDK) or any container host. Serves the INT8 ONNX model on CPU, no PyTorch.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    MODEL_KIND=onnx \
    ONNX_VARIANT=int8 \
    EXPLAIN_MAX_WORDS=40 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /home/user/app

COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY --chown=user app ./app
COPY --chown=user src ./src
COPY --chown=user models/onnx ./models/onnx

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
