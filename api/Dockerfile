FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir --default-timeout=300 --retries 10 -r api/requirements.txt
COPY api/ api/
# La API solo necesita el modelo TFLite y su configuración
COPY modelos/config.json modelos/modelo.tflite modelos/
ENV MODELOS_DIR=/app/modelos DB_PATH=/app/api/datos/historial.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/salud', timeout=3)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
