import asyncio
import base64
import concurrent.futures
import datetime
import json
import logging
import re
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.attendance import log_attendance, read_attendance
from core.embedding_store import EmbeddingStore
from core.face_engine import FaceEngine

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PERSONS_DIR = Path("database/persons")
EMBEDDINGS_DIR = Path("database/embeddings")
ATTENDANCE_DIR = Path("database/attendance")

executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
face_engine: FaceEngine = None
store: EmbeddingStore = None


class AttendanceCooldown:
    """Tracks who was already logged today. Resets automatically at midnight."""
    def __init__(self):
        self._date = ""
        self._logged: set[str] = set()
        self._lock = threading.Lock()

    def should_log(self, name: str) -> bool:
        today = datetime.date.today().isoformat()
        with self._lock:
            if self._date != today:
                self._date = today
                self._logged.clear()
            if name in self._logged:
                return False
            self._logged.add(name)
            return True

    def reset(self) -> None:
        with self._lock:
            self._logged.clear()


cooldown = AttendanceCooldown()


def _decode_image(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _run_recognition(bgr: np.ndarray, apply_cooldown: bool = False) -> list[dict]:
    faces = face_engine.get_faces(bgr)
    results = []
    for face in faces:
        name = store.match(face.normed_embedding)
        if name:
            if not apply_cooldown or cooldown.should_log(name):
                log_attendance(name)
        bbox = face.bbox.astype(int).tolist()
        results.append({"name": name or "Unknown", "bbox": bbox})
    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    global face_engine, store

    for d in (PERSONS_DIR, EMBEDDINGS_DIR, ATTENDANCE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    Path("static").mkdir(exist_ok=True)

    face_engine = FaceEngine()
    face_engine.load()

    store = EmbeddingStore()
    store.load_all()

    new_persons = []
    for person_dir in sorted(PERSONS_DIR.iterdir()):
        if not person_dir.is_dir():
            continue
        name = person_dir.name
        if store.has_embedding(name):
            continue
        images = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in person_dir.glob(ext):
                bgr = cv2.imread(str(img_path))
                if bgr is not None:
                    images.append(bgr)
        if not images:
            logger.warning(f"No readable images found for '{name}', skipping.")
            continue
        logger.info(f"Generating embedding for '{name}' ({len(images)} image(s))...")
        embedding = face_engine.average_embedding(images)
        if embedding is None:
            logger.warning(f"No faces detected in images for '{name}', skipping.")
        else:
            store.save(name, embedding)
            new_persons.append(name)

    if new_persons:
        logger.info(f"Generated embeddings for: {', '.join(new_persons)}")
    logger.info(f"Ready. {len(store.known_names())} person(s) in store.")
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


# ── Recognition ──────────────────────────────────────────────────────────────

@app.post("/api/recognize")
async def recognize(file: UploadFile = File(...)):
    data = await file.read()
    loop = asyncio.get_event_loop()
    bgr = await loop.run_in_executor(executor, _decode_image, data)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")
    detections = await loop.run_in_executor(executor, _run_recognition, bgr)
    return {"detections": detections}


# ── Person management ─────────────────────────────────────────────────────────

@app.post("/api/register/{name}")
async def register(name: str, files: list[UploadFile] = File(...)):
    name = re.sub(r"[^\w\-]", "_", name).strip("_")
    if not name:
        raise HTTPException(status_code=400, detail="Invalid name.")

    person_dir = PERSONS_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    # Count existing images to avoid overwriting
    existing = len(list(person_dir.glob("*.jpg")))
    images = []
    for i, upload in enumerate(files):
        data = await upload.read()
        bgr = _decode_image(data)
        if bgr is None:
            continue
        cv2.imwrite(str(person_dir / f"{existing + i:04d}.jpg"), bgr)
        images.append(bgr)

    if not images:
        raise HTTPException(status_code=400, detail="No readable images provided.")

    loop = asyncio.get_event_loop()
    embedding = await loop.run_in_executor(executor, face_engine.average_embedding, images)
    if embedding is None:
        raise HTTPException(status_code=400, detail="No faces detected in any uploaded image.")

    store.save(name, embedding)
    return {"status": "ok", "name": name, "images_processed": len(images)}


@app.get("/api/persons")
async def list_persons():
    return {"persons": store.known_names()}


@app.get("/api/persons/{name}/thumbnail")
async def person_thumbnail(name: str):
    name = re.sub(r"[^\w\-]", "_", name)
    person_dir = PERSONS_DIR / name
    if not person_dir.exists():
        raise HTTPException(status_code=404, detail="Person not found.")
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        matches = sorted(person_dir.glob(ext))
        if matches:
            return FileResponse(str(matches[0]), media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="No images found for this person.")


@app.delete("/api/persons/{name}")
async def delete_person(name: str):
    name = re.sub(r"[^\w\-]", "_", name)
    if not store.has_embedding(name):
        raise HTTPException(status_code=404, detail="Person not found.")
    emb_path = EMBEDDINGS_DIR / f"{name}.npy"
    emb_path.unlink(missing_ok=True)
    store.remove(name)
    return {"status": "ok", "name": name}


# ── Attendance ────────────────────────────────────────────────────────────────

@app.get("/api/attendance/{date_str}")
async def get_attendance(date_str: str):
    try:
        datetime.date.fromisoformat(date_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")
    return {"date": date_str, "records": read_attendance(date_str)}


@app.delete("/api/attendance/{date_str}")
async def clear_attendance(date_str: str):
    try:
        datetime.date.fromisoformat(date_str)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")
    filepath = ATTENDANCE_DIR / f"{date_str}.csv"
    if filepath.exists():
        filepath.unlink()
    if date_str == datetime.date.today().isoformat():
        cooldown.reset()
    return {"status": "ok", "date": date_str}


# ── WebSocket stream ──────────────────────────────────────────────────────────

@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_event_loop()
    try:
        while True:
            raw = await websocket.receive_text()
            payload = json.loads(raw)
            b64 = payload.get("frame", "")
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            try:
                img_bytes = base64.b64decode(b64)
            except Exception:
                await websocket.send_text(json.dumps({"error": "invalid_base64"}))
                continue
            bgr = await loop.run_in_executor(executor, _decode_image, img_bytes)
            if bgr is None:
                await websocket.send_text(json.dumps({"error": "decode_failed"}))
                continue
            detections = await loop.run_in_executor(
                executor, lambda: _run_recognition(bgr, apply_cooldown=True)
            )
            await websocket.send_text(json.dumps({"detections": detections}))
    except WebSocketDisconnect:
        pass
