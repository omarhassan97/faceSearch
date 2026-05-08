import threading
import logging
import numpy as np
import cv2
import insightface
from insightface.app import FaceAnalysis

logger = logging.getLogger(__name__)


class FaceEngine:
    def __init__(self, model_name: str = "buffalo_l", det_size: tuple = (640, 640)):
        self._model_name = model_name
        self._det_size = det_size
        self._lock = threading.Lock()
        self._app: FaceAnalysis | None = None

    def load(self) -> None:
        logger.info(f"Loading InsightFace model '{self._model_name}'... (first run downloads ~300 MB)")
        app = FaceAnalysis(name=self._model_name, providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=self._det_size)
        self._app = app
        logger.info("InsightFace model loaded.")

    def get_faces(self, bgr_image: np.ndarray) -> list:
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        with self._lock:
            return self._app.get(rgb)

    def largest_face(self, faces: list):
        if not faces:
            return None
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def average_embedding(self, bgr_images: list[np.ndarray]) -> np.ndarray | None:
        embeddings = []
        for img in bgr_images:
            faces = self.get_faces(img)
            face = self.largest_face(faces)
            if face is not None:
                embeddings.append(face.normed_embedding)
            else:
                logger.warning("No face detected in one image, skipping.")
        if not embeddings:
            return None
        avg = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(avg)
        if norm == 0:
            return None
        return avg / norm
