FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp \
    HOME=/tmp

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py database.py models.py create_api_key.py cleanup_volumetric_storage.py analysis_lifecycle.py medical_io.py segmentation_service.py volumetric_router.py mesh_reconstruction.py anatomical_segmentation.py infer_anatomical.py tumor_segmentation_3d.py ./
COPY brain_envelope.py instance_ct_segmentation.py prepare_instance_2022.py prepare_anatomical_pairs.py model_readiness.py tumor_postprocessing.json ./
COPY best_unet_brats.pt ./
COPY alembic.ini ./
COPY alembic ./alembic

RUN mkdir -p /var/lib/neurotwin/analyses /var/lib/neurotwin/models \
    && chown -R 10001:10001 /app /var/lib/neurotwin
USER 10001:10001

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-1} --timeout-keep-alive 75 --limit-concurrency ${MAX_CONCURRENCY:-4}"]
