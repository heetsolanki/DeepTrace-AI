
from contextlib import asynccontextmanager
from io import BytesIO

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.services.inference import DeepfakeDetector


detector = None

MAX_FILE_SIZE = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = DeepfakeDetector()
    yield
    detector = None


app = FastAPI(
    title="DeepTrace AI API",
    lifespan=lifespan
)


@app.get("/")
def read_root():
    return {
        "message": "DeepTrace AI Backend is running!"
    }


@app.get("/status")
def get_status():
    return {
        "status": "operational",
        "model_loaded": detector is not None,
        "gpu_enabled": torch.cuda.is_available()
    }


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in (
        "image/jpeg",
        "image/png",
        "image/webp"
    ):
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format"
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit"
        )

    try:
        with Image.open(BytesIO(contents)) as image:
            if image.width * image.height > 20_000_000:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions too large"
                )

            image.load()
            image = image.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image"
        )

    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    result = detector.predict(image)

    return {
        "filename": file.filename,
        **result
    }
