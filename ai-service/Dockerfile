FROM python:3.11-slim

WORKDIR /app

# Thư viện hệ thống tối thiểu để OpenCV và PaddleOCR chạy trên Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py ocr_reader.py pipeline.py schemas.py service.py ./
COPY weights/*.onnx ./weights/

ENV SAVE_DEBUG_CROPS=0
EXPOSE 8000

CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]