# AttendSys

Automatic attendance system using real-time face detection and recognition. Persons are registered with photos, face embeddings are stored as numpy files, and attendance is logged to daily CSV files. The entire interface is served from a single FastAPI process with a browser-based UI.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
  - [Face Detection & Recognition Pipeline](#face-detection--recognition-pipeline)
  - [Embedding Generation](#embedding-generation)
  - [Cosine Similarity Matching](#cosine-similarity-matching)
  - [Attendance Cooldown](#attendance-cooldown)
- [Setup](#setup)
- [Running the Application](#running-the-application)
- [Web UI Tabs](#web-ui-tabs)
- [API Reference](#api-reference)
- [Database Layout](#database-layout)
- [Configuration & Tuning](#configuration--tuning)
- [Adding Persons Manually](#adding-persons-manually)
- [Technical Notes & Limitations](#technical-notes--limitations)

---

## Architecture Overview

```
Browser
  │
  ├── WebSocket  /ws/stream        frames (base64 JPEG) ↔ detections (JSON)
  ├── POST       /api/recognize    photo upload → detections
  ├── POST       /api/register/:name  photos → embedding saved
  ├── GET/DELETE /api/persons      list / delete by name
  ├── GET        /api/persons/:name/thumbnail  first photo of person
  ├── GET/DELETE /api/attendance/:date  read / clear daily CSV
  └── GET        /                index.html

FastAPI  (main.py)
  │
  ├── Lifespan startup
  │     └── Scan persons/ → generate missing embeddings
  │
  ├── FaceEngine          (core/face_engine.py)
  │     └── InsightFace FaceAnalysis  buffalo_l model
  │           ├── RetinaFace detector
  │           └── ArcFace recognizer  → 512-d normed_embedding
  │
  ├── EmbeddingStore      (core/embedding_store.py)
  │     └── In-memory dict  name → np.ndarray(512,)
  │           └── Backed by  database/embeddings/*.npy
  │
  ├── AttendanceCooldown  (main.py)
  │     └── In-memory set  — resets at midnight or on Clear Day
  │
  └── Attendance logger   (core/attendance.py)
        └── database/attendance/YYYY-MM-DD.csv

File system
  database/
    persons/     PersonName/0000.jpg  0001.jpg ...
    embeddings/  PersonName.npy
    attendance/  2026-05-07.csv  2026-05-08.csv ...
```

---

## Tech Stack

| Component | Library | Version |
|-----------|---------|---------|
| Web framework | FastAPI | ≥ 0.111 |
| ASGI server | Uvicorn | ≥ 0.29 |
| Face analysis | InsightFace | ≥ 0.7.3 |
| DNN runtime | ONNX Runtime | ≥ 1.17 |
| Image I/O | OpenCV (cv2) | ≥ 4.9 |
| Numerical | NumPy | ≥ 1.24 |
| File uploads | python-multipart | ≥ 0.0.9 |
| WebSocket | websockets | ≥ 12.0 |
| Frontend | Vanilla HTML/CSS/JS | — |

No external database, no frontend framework, no Docker required.

---

## Project Structure

```
AttendSys/
├── main.py                  # FastAPI app, routes, startup scan, WebSocket handler
├── requirements.txt
│
├── core/
│   ├── __init__.py
│   ├── face_engine.py       # InsightFace wrapper
│   ├── embedding_store.py   # .npy load/save, cosine matching
│   └── attendance.py        # CSV read/write
│
├── database/                # Created automatically on first run
│   ├── persons/             # One subfolder per person, contains JPEG photos
│   ├── embeddings/          # One .npy file per person (512-d float32 vector)
│   └── attendance/          # One CSV file per calendar day
│
└── static/
    └── index.html           # Single-page UI (no build step)
```

---

## How It Works

### Face Detection & Recognition Pipeline

All face processing uses the **InsightFace** `buffalo_l` model pack, which bundles two sub-models:

1. **RetinaFace** — detects all faces in an image and returns bounding boxes.
2. **ArcFace** (ResNet-50 backbone) — extracts a 512-dimensional embedding vector for each detected face.

Key implementation details:

- OpenCV (`cv2.imdecode`) decodes images as **BGR**. InsightFace expects **RGB**. The conversion `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` is applied inside `FaceEngine.get_faces()` before every inference call.
- The model is initialized once at startup with `det_size=(640, 640)`. This parameter is mandatory — omitting it causes the detector to silently fail.
- `FaceAnalysis` is **not thread-safe**. A `threading.Lock` wraps every call to `app.get()`. Combined with a single-worker `ThreadPoolExecutor`, all inference calls are serialized.
- CPU-only inference via `providers=["CPUExecutionProvider"]`.

### Embedding Generation

When registering a person, `FaceEngine.average_embedding()` is called with all uploaded images:

```
for each image:
    detect all faces
    pick the largest face by bounding box area   ← most prominent face
    collect face.normed_embedding (shape: 512,)

avg = mean of all collected embeddings (axis=0)
avg = avg / ||avg||₂                             ← re-normalize to unit length
```

The resulting vector is saved as `database/embeddings/{name}.npy`. A single centroid embedding is used rather than storing one per photo, which keeps matching O(n) in the number of registered persons and keeps memory predictable.

### Cosine Similarity Matching

`EmbeddingStore.match()` computes:

```
score(query, stored) = query · stored      # dot product of two unit vectors
                                           # = cosine similarity when both are L2-normalized
```

InsightFace already returns `normed_embedding` (L2-normalized), so no normalization step is needed at match time.

The best-scoring person is returned if their score meets the threshold:

```
MATCH_THRESHOLD = 0.4   # defined in core/embedding_store.py
```

Typical cosine similarity values with `buffalo_l`:
- Same person, different lighting: **0.6 – 0.9**
- Different people: **0.0 – 0.35**
- 0.4 is a conservative floor — raise it to reduce false positives

### Attendance Cooldown

The `AttendanceCooldown` class in `main.py` prevents a person from being written to the CSV more than once per day when using the **live camera** stream.

```python
class AttendanceCooldown:
    should_log(name) -> bool   # returns True the first time, False for the rest of the day
    reset()                    # called when "Clear Day" is used — flushes the set
```

The set resets automatically when the calendar date changes (checked on every call). Photo upload (`POST /api/recognize`) intentionally bypasses the cooldown — every manual upload logs a new entry.

---

## Setup

**Requirements: Python 3.10+**

```bash
pip install -r requirements.txt
```

On first run, InsightFace will download the `buffalo_l` model pack (~300 MB) to `~/.insightface/models/buffalo_l/`. This happens synchronously during startup and only occurs once.

---

## Running the Application

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in a browser.

Startup console output:
```
INFO: Loading InsightFace model 'buffalo_l'...
INFO: InsightFace model loaded.
INFO: Loaded 3 embeddings from store.
INFO: Generating embedding for 'Alice' (4 image(s))...
INFO: Generated embeddings for: Alice
INFO: Ready. 4 person(s) in store.
```

> **LAN access:** `getUserMedia` (browser camera API) requires a secure context. On `localhost` this works without HTTPS. Accessing from another machine on the network requires HTTPS — use a reverse proxy or `uvicorn --ssl-keyfile key.pem --ssl-certfile cert.pem`.

---

## Web UI Tabs

### Live Camera
Opens the device camera via `getUserMedia`. Frames are captured at **5 fps** (200 ms interval), encoded as JPEG (quality 0.7), and sent over a WebSocket to `/ws/stream`. The server returns bounding boxes and names; the UI draws them on a `<canvas>` overlay. An **in-flight flag** prevents the next frame from being sent until the current response arrives, avoiding backlog buildup on slow hardware.

### Photo Upload
Single image upload via `POST /api/recognize`. Detected names are displayed as large styled cards (green for known, gray for unknown). Does not apply the daily cooldown — every submission logs an entry.

### Register Person
Upload one or more photos for a new person. The server detects the largest face in each photo, averages all embeddings, and saves the result. Name characters are sanitized (`re.sub(r"[^\w\-]", "_", name)`) to prevent path traversal.

### Dashboard
Displays all registered persons as a grid of cards. Each card shows the person's first photo as a circular thumbnail and their name. Persons can be deleted (embedding only — photos are kept on disk).

### Attendance Log
Pick any date to view that day's CSV as a table. The **Clear Day** button deletes the CSV file and also resets the in-memory cooldown (if clearing today).

---

## API Reference

### Recognition

| Method | Path | Body | Response |
|--------|------|------|----------|
| `POST` | `/api/recognize` | `multipart/form-data`, field `file` | `{"detections": [{"name": str, "bbox": [x1,y1,x2,y2]}]}` |

### Person Management

| Method | Path | Body | Response |
|--------|------|------|----------|
| `POST` | `/api/register/{name}` | `multipart/form-data`, field `files` (multiple) | `{"status":"ok","name":str,"images_processed":int}` |
| `GET` | `/api/persons` | — | `{"persons": [str]}` |
| `GET` | `/api/persons/{name}/thumbnail` | — | JPEG image (first photo in person's folder) |
| `DELETE` | `/api/persons/{name}` | — | `{"status":"ok","name":str}` |

### Attendance

| Method | Path | Body | Response |
|--------|------|------|----------|
| `GET` | `/api/attendance/{date_str}` | — | `{"date":str,"records":[{"name":str,"timestamp":str}]}` |
| `DELETE` | `/api/attendance/{date_str}` | — | `{"status":"ok","date":str}` |

`date_str` must be ISO format: `YYYY-MM-DD`. Clearing today's date also resets the attendance cooldown.

### WebSocket

| Path | Client → Server | Server → Client |
|------|----------------|----------------|
| `/ws/stream` | `{"frame": "data:image/jpeg;base64,<...>"}` | `{"detections": [{"name": str, "bbox": [x1,y1,x2,y2]}]}` |

On error: `{"error": "decode_failed" \| "invalid_base64"}`

---

## Database Layout

```
database/
├── persons/
│   ├── Alice/
│   │   ├── 0000.jpg     ← saved by /api/register
│   │   ├── 0001.jpg
│   │   └── 0002.jpg
│   └── Bob/
│       └── 0000.jpg
│
├── embeddings/
│   ├── Alice.npy        ← float32 array, shape (512,), L2-normalized
│   └── Bob.npy
│
└── attendance/
    ├── 2026-05-07.csv
    └── 2026-05-08.csv
```

**CSV format** (`database/attendance/YYYY-MM-DD.csv`):
```
name,timestamp
Alice,2026-05-07T08:45:12.304821
Bob,2026-05-07T08:47:03.119204
Alice,2026-05-07T09:02:55.887432   ← photo upload bypasses cooldown
```

---

## Configuration & Tuning

All tunables are constants at the top of their respective modules:

| Constant | File | Default | Effect |
|----------|------|---------|--------|
| `MATCH_THRESHOLD` | `core/embedding_store.py` | `0.4` | Minimum cosine similarity to accept a match. Raise to reduce false positives; lower to accept less certain matches. |
| `model_name` | `core/face_engine.py` | `"buffalo_l"` | Change to `"buffalo_sc"` for a lighter, faster model (~100 MB, slightly less accurate). |
| `det_size` | `core/face_engine.py` | `(640, 640)` | Detector input resolution. Lowering (e.g. `(320, 320)`) speeds up inference at the cost of small-face detection. |
| Frame interval | `static/index.html` | `200ms` | `setInterval(sendFrame, 200)` — increase for slower CPUs. |
| JPEG quality | `static/index.html` | `0.7` | `canvas.toDataURL("image/jpeg", 0.7)` — lower saves bandwidth; higher improves recognition on faces at distance. |

---

## Adding Persons Manually

You can seed the database without using the UI:

1. Create a folder: `database/persons/FullName/`
2. Copy JPEG or PNG photos into it (any filenames)
3. Restart the server — embeddings are generated automatically for any person folder that lacks a corresponding `.npy` file

The startup scan runs `FaceEngine.average_embedding()` over all images in the folder and saves the result to `database/embeddings/FullName.npy`.

---

## Technical Notes & Limitations

**Thread safety**
`FaceAnalysis.get()` is not thread-safe. The `threading.Lock` in `FaceEngine` and the single-worker `ThreadPoolExecutor` in `main.py` together ensure all inference calls are serialized. Do not increase `max_workers` without also removing the lock and verifying model safety under concurrent use.

**CPU performance**
`buffalo_l` on CPU takes 200–800 ms per frame depending on hardware. The in-flight flag in the WebSocket client prevents queuing — at most one frame is in flight at any time. On slow machines, effective frame rate will be lower than 5 fps.

**Embedding update on re-registration**
If a person is re-registered via the UI, the new embedding is computed from the newly uploaded images only (not the full photo history). The new photos are appended to the person's folder but the embedding is regenerated from the new batch alone. To regenerate from all photos, delete the `.npy` file and restart the server.

**Delete scope**
Deleting a person via the Dashboard removes only `database/embeddings/{name}.npy` and the in-memory store entry. The photo folder `database/persons/{name}/` is preserved. To fully remove someone, also delete their photo folder manually.

**Name sanitization**
Person names are sanitized with `re.sub(r"[^\w\-]", "_", name)` before use as a filesystem path, preventing path traversal. Spaces become underscores. The display layer reverses underscores back to spaces (`name.replace(/_/g, ' ')`).

**No persistence across model changes**
If you switch from `buffalo_l` to `buffalo_sc` (or vice versa), the embedding dimensions are the same (512) but the model weights differ, so existing `.npy` files will produce incorrect matches. Delete all embeddings and re-register after changing models.

**Secure context for camera**
The browser's `getUserMedia` API requires either `localhost` or an HTTPS origin. Accessing the app from a LAN IP over plain HTTP will block camera access. Use a reverse proxy with a TLS certificate for LAN deployments.
