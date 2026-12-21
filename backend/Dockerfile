FROM python:3.12-slim

ARG INSTALL_INFERENCE_DEPS=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt requirements-inference.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Install CPU-only PyTorch + ML/SHAP inference libraries so Docker serves all
# three real trained artifacts without pulling multi-GB CUDA wheels.
RUN if [ "$INSTALL_INFERENCE_DEPS" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3,<3.0" && \
      pip install -r requirements-inference.txt; \
    fi

COPY app ./app
COPY tests ./tests
COPY pytest.ini ./pytest.ini

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
