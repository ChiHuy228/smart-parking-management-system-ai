"""
Chạy:
  uvicorn service:app --host 0.0.0.0 --port 8000
Thử:
  curl -F request_id=test1 -F image=@anh.jpg http://localhost:8000/recognize
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

import config as C
from pipeline import get_pipeline
from schemas import RecognizeResponse
from fastapi.responses import FileResponse # đoạn này để vào để test demo 


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipe = get_pipeline()        # nạp model 1 lần khi khởi động
    pipe.warmup()                # chạy thử để request đầu không bị chậm
    app.state.pipe = pipe
    yield


app = FastAPI(title="BOT AI Service", version="1.0", lifespan=lifespan)

#================================================================
#Đoạn này là đoạn demo 
@app.get("/", include_in_schema=False)
def demo_page():
    p = C.BASE_DIR / "demo.html"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Chưa có file demo.html")
    return FileResponse(p)
#================================================================


@app.get("/health")
def health():
    pipe = getattr(app.state, "pipe", None)
    return {
        "status": "up" if pipe is not None else "starting",
        "ocr_model": getattr(getattr(pipe, "ocr", None), "model_name", None),
        "vehicle_model": C.VEHICLE_MODEL_PATH.name,
        "plate_model": C.PLATE_MODEL_PATH.name,
    }


@app.post("/recognize", response_model=RecognizeResponse)
def recognize(request_id: str = Form(...), image: UploadFile = File(...)):
    data = image.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Ảnh rỗng")
    if len(data) > C.MAX_IMAGE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Ảnh vượt {C.MAX_IMAGE_MB} MB")

    result = app.state.pipe.run(data, request_id=request_id)
    return RecognizeResponse(request_id=request_id, **result)