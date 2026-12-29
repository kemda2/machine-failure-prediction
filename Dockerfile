FROM python:3.14-slim

# LightGBM needs the OpenMP runtime, which the slim image does not include
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Small cloud instances have a limited CPU share, so use a single thread
ENV LOKY_MAX_CPU_COUNT=1

# Installed before the code, so this layer is cached when only the code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/

# The model is not stored in Git, so it is trained while the image is built
RUN python src/train.py

# Do not run the service as root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api:app --app-dir src --host 0.0.0.0 --port ${PORT:-8000}"]