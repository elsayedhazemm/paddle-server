import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from app.config import settings
from app.models.schemas import HealthResponse, OCRResponse
from app.services.ocr_service import ocr_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["ocr"])

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}
MAX_BYTES = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024


def _save_upload(content: bytes, ext: str) -> str:
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        os.write(fd, content)
    finally:
        os.close(fd)
    return path


@router.post("/ocr/process", response_model=OCRResponse)
async def process_file(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}")

    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(413, f"File exceeds {settings.MAX_UPLOAD_SIZE_MB}MB limit")

    tmp_path = _save_upload(content, ext)
    try:
        result = await ocr_service.process_file(tmp_path)
    except Exception as e:
        logger.exception("OCR processing failed")
        raise HTTPException(500, f"OCR processing failed: {e}")
    finally:
        os.unlink(tmp_path)

    return result


@router.post("/ocr/process-batch", response_model=list[OCRResponse])
async def process_batch(files: list[UploadFile]):
    if not files:
        raise HTTPException(400, "No files provided")

    results = []
    for file in files:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type for {file.filename}: {ext}")

        content = await file.read()
        if len(content) > MAX_BYTES:
            raise HTTPException(413, f"{file.filename} exceeds {settings.MAX_UPLOAD_SIZE_MB}MB limit")

        tmp_path = _save_upload(content, ext)
        try:
            result = await ocr_service.process_file(tmp_path)
        except Exception as e:
            logger.exception("OCR processing failed for %s", file.filename)
            raise HTTPException(500, f"OCR processing failed for {file.filename}: {e}")
        finally:
            os.unlink(tmp_path)
        results.append(result)

    return results


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="ok" if ocr_service.is_ready else "not_ready",
        device=settings.DEVICE,
        models={
            "layout": settings.LAYOUT_MODEL,
            "text_det": settings.TEXT_DET_MODEL,
            "text_rec": settings.TEXT_REC_MODEL,
        },
        pipeline_ready=ocr_service.is_ready,
    )
