import logging
import os

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from config.config import CTX_ID, FACE_SIMILARITY_THRESHOLD, MODEL_NAME, PERSON_DIR
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self, model_name=MODEL_NAME, ctx_id=CTX_ID):
        self.app = FaceAnalysis(name=model_name)
        self.app.prepare(ctx_id=ctx_id)
        self.known_faces = []
        self.threshold = FACE_SIMILARITY_THRESHOLD

    def load_known_faces(self, person_dir=None):
        """Загружает все изображения из person_dir (или из конфига по умолчанию)."""
        if person_dir is None:
            person_dir = get_data_path(PERSON_DIR)

        self.known_faces.clear()

        _LOGGER.info(f"Загрузка эталонов из {person_dir}")

        for filename in os.listdir(person_dir):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                filepath = os.path.join(person_dir, filename)
                img = cv2.imread(filepath)
                if img is None:
                    _LOGGER.warning(f"[{filename}] Не удалось прочитать {filepath}")
                    continue
                faces = self.app.get(img)
                if not faces:
                    _LOGGER.warning(f"В {filename} не найдено лиц")
                    continue
                emb = faces[0].normed_embedding
                name = os.path.splitext(filename)[0]
                self.known_faces.append({"name": name, "embedding": emb})
                _LOGGER.info(f"Загружено эталонное лицо: {name}")
        if not self.known_faces:
            _LOGGER.error(f"Не загружено ни одного лица из {person_dir}")
            raise ValueError(f"Не загружено ни одного лица из {person_dir}")

    def recognize(self, face_embedding):
        """Проверяет, соответствует ли вложение какому-либо известному лицу.
        Возвращает (bool, name_or_None, max_similarity)."""
        best_name = None
        best_score = -1.0
        for known in self.known_faces:
            sim = np.dot(face_embedding, known["embedding"])
            if sim > best_score:
                best_score = sim
                best_name = known["name"]
        if best_score > self.threshold:
            return True, best_name, best_score
        return False, None, best_score
