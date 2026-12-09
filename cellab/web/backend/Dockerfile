FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app/cellab

# CPU-only torch first, in its own layer: the PyPI wheel bundles the multi-GB
# CUDA libraries that the CPU-only web backend never uses, and a huge download
# is what made builds slow and fragile. Kept in a separate cached layer so
# source or requirements edits never re-download it.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY cellab/domain/ ./domain/
COPY cellab/web/backend/ ./web/backend/

EXPOSE 8000

CMD ["uvicorn", "web.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
